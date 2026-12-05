"""Siamese fingerprint model: a 1-D ResNet encoder trained with triplet loss.

Encoder: (B, 6500) complex burst -> (B, 128) unit-length embedding.
Two bursts from the same radio should land close together (cosine distance), bursts
from different radios far apart. A burst is identified by its nearest radio centroid.

Pipeline, and why each step is there:
  1. phase alignment (fixed, not learned): rotate each burst so its preamble lines up
     with a reference preamble, as a receiver's phase lock would. The carrier phase is
     random from burst to burst; without this the network must first learn rotation
     invariance, and it learned almost nothing (10% vs 81% on held-out synthetic runs
     after 1000 steps, 2026-10-04). After it, a radio's frequency offset is the same
     steady rotation in every burst.
  2. 1-D ResNet on I and Q as two channels.
  3. time-average, linear map, BatchNorm "neck", unit length.

Interpretability: everything after the ResNet is a time-average followed by affine maps,
so a burst's score along any embedding direction is exactly the mean of one term per
time step. time_profile() returns those terms: where in the burst the evidence comes from.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PREAMBLE = 500          # samples: the 100-symbol preamble, identical in every burst


def reference_preamble(x, passes=2):
    """Average preamble of complex bursts x (N, L), each rotated onto the running average."""
    pre = x[:, :PREAMBLE]
    ref = pre[0].clone()
    for _ in range(passes):
        ph = torch.angle((pre * ref.conj()).sum(1, keepdim=True))
        ref = (pre * torch.exp(-1j * ph)).mean(0)
    return ref / ref.abs().pow(2).mean().sqrt()


class ResBlock1D(nn.Module):
    """Two convolutions plus a skip connection; optionally halves time and doubles channels
    (stride=1 with downsample: channels double, time is kept)."""

    def __init__(self, channels, kernel_size=7, downsample=False, stride=2):
        super().__init__()
        s = stride if downsample else 1
        out, pad = channels * (2 if downsample else 1), kernel_size // 2
        self.conv1 = nn.Conv1d(channels, out, kernel_size, stride=s, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out)
        self.conv2 = nn.Conv1d(out, out, kernel_size, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out)
        self.skip = nn.Sequential(nn.Conv1d(channels, out, 1, stride=s, bias=False),
                                  nn.BatchNorm1d(out)) if downsample else nn.Identity()

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(y)) + self.skip(x))


class Encoder(nn.Module):
    """ResNet-18-style 1-D encoder.

    align  rotate onto the reference preamble   (B, 6500) complex -> (B, 2, 6500)
    stem   conv k=11 + maxpool /2      2 -> 32 channels, 6500 -> 3250 steps
    layer1 2 blocks                    32 ch,  3250
    layer2 2 blocks, first halves      64 ch,  1625
    layer3 2 blocks, first halves     128 ch,   813
    layer4 2 blocks, first halves     256 ch,   407 steps, each seeing ~650 samples
    time-average -> linear -> BatchNorm ("neck") -> unit length

    The neck centres the embeddings. Without it the pooled ReLU features share one large
    positive component, every burst starts at cosine ~0.99 to every other, and the triplet
    loss collapses them onto one point. In eval mode the neck is a fixed affine map.

    `ref` is the reference preamble (reference_preamble() of synthetic training bursts).
    It is a buffer, so it is saved with the weights and applied identically to real data.
    """

    def __init__(self, ref=None, embed_dim=128, width=32, in_ch=2, align=True, upsample=1, fine=0):
        """in_ch / align: other inputs (train.py --input). align=False takes either complex
        bursts already in a fixed phase frame (I and Q become the channels) or real features
        (B, in_ch, L) or (B, L) as they are. upsample: band-limited interpolation by this factor
        after alignment, before the stem; kernel sizes stay, so each filter spans less time.
        fine: finer time resolution at the native rate, no interpolation: 1 drops the stem's
        maxpool (/8 in all), 2 also keeps time in layer2 (/4 in all: as many output steps as
        upsample=4, but every kernel still spans the same number of native samples)."""
        super().__init__()
        self.upsample = upsample
        if upsample > 1:    # polyphase interpolation filter, as scipy.signal.resample_poly(x, U, 1)
            from scipy.signal import firwin
            h = firwin(20 * upsample + 1, 1 / upsample, window=("kaiser", 5.0)) * upsample
            self.register_buffer("interp", torch.tensor(h, dtype=torch.float32)[None, None, :])
        self.register_buffer("ref", torch.zeros(PREAMBLE, dtype=torch.complex64)
                             if ref is None else ref.to(torch.complex64))
        self.align_input = align
        w = width
        self.stem = nn.Sequential(nn.Conv1d(in_ch, w, 11, padding=5, bias=False), nn.BatchNorm1d(w),
                                  nn.ReLU(inplace=True),
                                  nn.Identity() if fine >= 1 else nn.MaxPool1d(3, stride=2, padding=1))
        self.layers = nn.Sequential(
            ResBlock1D(w), ResBlock1D(w),
            ResBlock1D(w, downsample=True, stride=1 if fine >= 2 else 2), ResBlock1D(2 * w),
            ResBlock1D(2 * w, downsample=True), ResBlock1D(4 * w),
            ResBlock1D(4 * w, downsample=True), ResBlock1D(8 * w))
        self.head = nn.Linear(8 * w, embed_dim)
        self.neck = nn.BatchNorm1d(embed_dim)

    def align(self, xc):
        """Complex (B, L) -> real (B, 2, L), rotated so the preamble matches `ref`."""
        ph = torch.angle((xc[:, :PREAMBLE] * self.ref.conj()).sum(1, keepdim=True))
        return torch.view_as_real(xc * torch.exp(-1j * ph)).permute(0, 2, 1).contiguous()

    def interpolate(self, x):
        """Real (B, C, L) -> (B, C, U L): zeros inserted, then the low-pass filter, per channel."""
        B, C, L = x.shape
        U = self.upsample
        with torch.autocast(x.device.type, enabled=False):      # float32: the slow CFO phase ramp is the cue
            z = x.new_zeros(B * C, 1, L * U, dtype=torch.float32)
            z[:, 0, ::U] = x.reshape(B * C, L).float()
            y = F.conv1d(z, self.interp, padding=self.interp.shape[-1] // 2)
        return y.reshape(B, C, L * U)

    def prepare(self, x):
        if self.upsample > 1:
            return self.interpolate(self._prepare(x))
        return self._prepare(x)

    def _prepare(self, x):
        if self.align_input:
            return self.align(x)
        if torch.is_complex(x):
            return torch.view_as_real(x).permute(0, 2, 1).contiguous()
        return x if x.dim() == 3 else x[:, None, :]

    def features(self, xc):
        """Input -> (B, 256, ~L/16): the feature sequence before time-averaging."""
        return self.layers(self.stem(self.prepare(xc)))

    def forward(self, xc):
        return F.normalize(self.neck(self.head(self.features(xc).mean(-1))), dim=-1)

    def time_profile(self, xc, direction):
        """Per-time-step score along `direction` (B, T'), one direction per burst (B, E).

        Its mean over time equals direction . (embedding before normalisation) exactly,
        because averaging commutes with the linear head and, in eval mode, with the neck.
        """
        assert not self.training, "the neck is affine only in eval mode"
        s = self.neck.weight / torch.sqrt(self.neck.running_var + self.neck.eps)
        W = self.head.weight * s[:, None]
        b = (self.head.bias - self.neck.running_mean) * s + self.neck.bias
        return torch.einsum("bct,ec,be->bt", self.features(xc), W, direction) \
            + (direction @ b)[:, None]


def batch_all_triplet_loss(emb, labels, margin=0.3):
    """Triplet loss over every (anchor, same-radio, other-radio) triple in the batch.

    Cosine distance d = 1 - cos (embeddings are unit length). Each triple contributes
    max(0, d(anchor, positive) - d(anchor, negative) + margin); the loss is the mean over
    triples still violating the margin. Returns (loss, fraction of triples violating it).

    No hard mining: picking only each anchor's hardest pair collapsed every embedding onto
    one point (loss stuck at the margin), here and in earlier runs.
    """
    d = 1 - emb @ emb.T
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    valid = (same & ~eye)[:, :, None] & ~same[:, None, :]          # (anchor, positive, negative)
    t = F.relu(d[:, :, None] - d[:, None, :] + margin) * valid
    n_active = (t > 0).sum()
    return t.sum() / n_active.clamp(min=1), n_active / valid.sum()


# ── speaker-recognition components (2026-10-28): ECAPA-TDNN and AAM-softmax ─────────────
class SEBlock(nn.Module):
    """Squeeze-excitation: rescale channels by a gate computed from their time average."""

    def __init__(self, channels, bottleneck=128):
        super().__init__()
        self.fc1 = nn.Conv1d(channels, bottleneck, 1)
        self.fc2 = nn.Conv1d(bottleneck, channels, 1)

    def forward(self, x):
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(x.mean(-1, keepdim=True)))))


class Res2Conv1d(nn.Module):
    """Res2Net convolution: channels split into `scale` groups, each group convolved after
    adding the previous group's output (a hierarchy of receptive fields in one layer)."""

    def __init__(self, channels, kernel_size, dilation, scale=8):
        super().__init__()
        assert channels % scale == 0
        w = channels // scale
        self.scale = scale
        self.convs = nn.ModuleList(nn.Conv1d(w, w, kernel_size, dilation=dilation,
                                             padding=dilation * (kernel_size // 2)) for _ in range(scale - 1))
        self.bns = nn.ModuleList(nn.BatchNorm1d(w) for _ in range(scale - 1))

    def forward(self, x):
        xs = torch.chunk(x, self.scale, 1)
        out, y = [xs[0]], None
        for i in range(1, self.scale):
            y = xs[i] if i == 1 else xs[i] + y
            y = self.bns[i - 1](F.relu(self.convs[i - 1](y)))
            out.append(y)
        return torch.cat(out, 1)


class SERes2Block(nn.Module):
    def __init__(self, channels, kernel_size, dilation, scale=8):
        super().__init__()
        self.c1 = nn.Sequential(nn.Conv1d(channels, channels, 1), nn.ReLU(), nn.BatchNorm1d(channels))
        self.res2 = Res2Conv1d(channels, kernel_size, dilation, scale)
        self.c2 = nn.Sequential(nn.Conv1d(channels, channels, 1), nn.ReLU(), nn.BatchNorm1d(channels))
        self.se = SEBlock(channels)

    def forward(self, x):
        return x + self.se(self.c2(self.res2(self.c1(x))))


class AttentiveStatsPool(nn.Module):
    """Attention-weighted mean and standard deviation over time, the attention computed from
    each step's features together with the global mean and sd (ECAPA's context-aware pooling)."""

    def __init__(self, channels, attention=128):
        super().__init__()
        self.att = nn.Sequential(nn.Conv1d(3 * channels, attention, 1), nn.ReLU(), nn.BatchNorm1d(attention),
                                 nn.Tanh(), nn.Conv1d(attention, channels, 1))

    def forward(self, x):
        T = x.shape[-1]
        mu = x.mean(-1, keepdim=True).expand(-1, -1, T)
        sd = x.var(-1, keepdim=True, unbiased=False).clamp(min=1e-5).sqrt().expand(-1, -1, T)
        w = torch.softmax(self.att(torch.cat([x, mu, sd], 1)), dim=-1)
        m = (x * w).sum(-1)
        s = ((x * x * w).sum(-1) - m * m).clamp(min=1e-5).sqrt()
        return torch.cat([m, s], 1)


SPEECH = ("mfcc", "mfcc_cmvn", "logmel", "lfcc", "mfcc_delta")      # the STFT-based frontends with a filterbank


class ECAPA(Encoder):
    """ECAPA-TDNN (Desplanques et al. 2020, speaker verification) on bursts.

    frontend 'iq'    phase-aligned I and Q as two channels (as Encoder), optional upsampling
    frontend 'spec'  log power spectrogram, nfft bins as channels, frames as time; magnitude
                     only, so blind to the carrier phase and, at this resolution (19.5 kHz
                     bins), to the CFO: it sees spectral shape (regrowth, leakage at DC, noise)
    frontend 'mfcc'  (2026-11-30) the same STFT through a mel filterbank per side of DC, log,
                     DCT: 2 x 13 cepstral coefficients per frame (mfcc.py)
    (2026-12-02, speech frontends, tests/test_speech_frontends.py)
    frontend 'mfcc_cmvn'   mfcc, then per burst and coefficient (C - mu) / (sd + 1e-6) over the active frames
                           (wholly inside samples 0..ACTIVE_END - 1: the preamble and data, not the null tail)
    frontend 'logmel'      the 2 x 20 log mel energies before the DCT
    frontend 'lfcc'        mfcc with the triangles equally spaced in Hz (mfcc.side_filterbank scale="linear")
    frontend 'mfcc_delta'  [C; delta; delta-delta], HTK regression over +-2 frames, edge frames replicated
    stem conv (k=5, stride) -> 3 SE-Res2 blocks (dilation 2, 3, 4) -> concatenated block
    outputs (multi-layer aggregation) -> attentive statistics pooling -> linear -> BatchNorm
    neck -> unit length. Same interface as Encoder (forward, features, prepare)."""

    def __init__(self, ref=None, embed_dim=128, in_ch=2, align=True, upsample=1, frontend="iq",
                 channels=512, stem_stride=1, nfft=256, hop=64, n_mel=20, n_mfcc=13):
        nn.Module.__init__(self)
        self.upsample = upsample
        if upsample > 1:
            from scipy.signal import firwin
            h = firwin(20 * upsample + 1, 1 / upsample, window=("kaiser", 5.0)) * upsample
            self.register_buffer("interp", torch.tensor(h, dtype=torch.float32)[None, None, :])
        self.register_buffer("ref", torch.zeros(PREAMBLE, dtype=torch.complex64)
                             if ref is None else ref.to(torch.complex64))
        self.align_input = align
        self.frontend, self.nfft, self.hop = frontend, nfft, hop
        if frontend == "spec":
            in_ch = nfft
            self.register_buffer("win", torch.hann_window(nfft))
        if frontend in SPEECH:          # 2026-11-30: MFCCs of each side of DC (mfcc.py), 2 n_mfcc channels
            import mfcc
            in_ch = {"mfcc": 2 * n_mfcc, "mfcc_cmvn": 2 * n_mfcc, "logmel": 2 * n_mel, "lfcc": 2 * n_mfcc,
                     "mfcc_delta": 6 * n_mfcc}[frontend]
            self.register_buffer("win", torch.hann_window(nfft))
            self.register_buffer("fb", torch.tensor(mfcc.filterbank(n_mel, nfft, scale="linear" if frontend == "lfcc"
                                                                    else "mel"), dtype=torch.float32))
            self.register_buffer("dct", torch.tensor(mfcc.dct_matrix(n_mfcc, n_mel), dtype=torch.float32))
        C = channels
        self.stem = nn.Sequential(nn.Conv1d(in_ch, C, 5, stride=stem_stride, padding=2), nn.ReLU(), nn.BatchNorm1d(C))
        self.blocks = nn.ModuleList(SERes2Block(C, 3, d) for d in (2, 3, 4))
        self.mfa = nn.Sequential(nn.Conv1d(3 * C, 3 * C, 1), nn.ReLU())
        self.pool = AttentiveStatsPool(3 * C)
        self.pool_bn = nn.BatchNorm1d(6 * C)
        self.head = nn.Linear(6 * C, embed_dim)
        self.neck = nn.BatchNorm1d(embed_dim)

    def spectrogram(self, xc):
        """Complex (B, L) -> (B, nfft, frames) log power in dB, DC in the middle row."""
        with torch.autocast(xc.device.type, enabled=False):
            X = torch.stft(xc.to(torch.complex64), self.nfft, self.hop, window=self.win, center=False,
                           return_complex=True, onesided=False)
            return torch.fft.fftshift(10 * torch.log10(X.real ** 2 + X.imag ** 2 + 1e-10), dim=1)

    def mfcc(self, xc):
        """Complex (B, L) -> (B, 2 n_mfcc, frames): the spectrogram's STFT, power (linear) through the two-sided mel
        filterbank, 10 log10 (power, floor 1e-10), orthonormal DCT-II per side; side + coefficients first."""
        with torch.autocast(xc.device.type, enabled=False):
            X = torch.stft(xc.to(torch.complex64), self.nfft, self.hop, window=self.win, center=False,
                           return_complex=True, onesided=False)
            P = torch.fft.fftshift(X.real ** 2 + X.imag ** 2, dim=1)
            L = 10 * torch.log10(self.fb @ P + 1e-10)
            m = self.fb.shape[0] // 2
            return torch.cat([self.dct @ L[:, :m], self.dct @ L[:, m:]], 1)

    def logmel(self, xc):
        """Complex (B, L) -> (B, 2 n_mel, frames): 10 log10 (mel filterbank power + 1e-10), side + first (the mfcc
        frontend's L before the DCT)."""
        with torch.autocast(xc.device.type, enabled=False):
            X = torch.stft(xc.to(torch.complex64), self.nfft, self.hop, window=self.win, center=False,
                           return_complex=True, onesided=False)
            P = torch.fft.fftshift(X.real ** 2 + X.imag ** 2, dim=1)
            return 10 * torch.log10(self.fb @ P + 1e-10)

    ACTIVE_END = 5500       # the data end (synth_dataset: 100 preamble + 1000 data symbols at 5 sps)

    def n_active(self, L):
        """Frames lying wholly inside samples 0..min(L, ACTIVE_END) - 1 (82 for a 6500-sample burst)."""
        return (min(L, self.ACTIVE_END) - self.nfft) // self.hop + 1

    @staticmethod
    def cmvn(C, n):
        """C (B, K, T) -> (C - mu) / (sd + 1e-6), mu and sd (ddof 0) per burst and row over frames 0..n-1."""
        a = C[..., :n]
        mu = a.mean(-1, keepdim=True)
        sd = ((a - mu) ** 2).mean(-1, keepdim=True).sqrt()
        return (C - mu) / (sd + 1e-6)

    @staticmethod
    def deltas(C):
        """C (B, K, T) -> HTK deltas sum_{n=1,2} n (C[t+n] - C[t-n]) / 10, two edge frames replicated each side."""
        T = C.shape[-1]
        P = torch.cat([C[..., :1], C[..., :1], C, C[..., -1:], C[..., -1:]], -1)
        return (P[..., 3:3 + T] - P[..., 1:1 + T] + 2 * (P[..., 4:4 + T] - P[..., 0:T])) / 10

    def prepare(self, x):
        if self.frontend == "spec":
            return self.spectrogram(x)
        if self.frontend in ("mfcc", "lfcc"):
            return self.mfcc(x)
        if self.frontend == "mfcc_cmvn":
            with torch.autocast(x.device.type, enabled=False):
                return self.cmvn(self.mfcc(x), self.n_active(x.shape[-1]))
        if self.frontend == "logmel":
            return self.logmel(x)
        if self.frontend == "mfcc_delta":
            with torch.autocast(x.device.type, enabled=False):
                C = self.mfcc(x)
                d = self.deltas(C)
                return torch.cat([C, d, self.deltas(d)], 1)
        return super().prepare(x)

    def features(self, xc):
        x, outs = self.stem(self.prepare(xc)), []
        for b in self.blocks:
            x = b(x)
            outs.append(x)
        return self.mfa(torch.cat(outs, 1))

    def forward(self, xc):
        h = self.features(xc)
        with torch.autocast(h.device.type, enabled=False):      # statistics in float32
            p = self.pool_bn(self.pool(h.float()))
        return F.normalize(self.neck(self.head(p)), dim=-1)

    def time_profile(self, xc, direction):
        raise NotImplementedError("ECAPA pools mean and sd with attention: no exact per-time decomposition")


class AAMSoftmax(nn.Module):
    """Additive angular margin softmax (ArcFace; the standard speaker-verification loss).

    One learned unit vector per training radio; the logit of the true radio is
    s cos(theta + m), the others s cos(theta). Returns (loss, training accuracy)."""

    def __init__(self, embed_dim, n_classes, margin=0.2, scale=30.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_classes, embed_dim) * 0.01)
        self.m, self.s = margin, scale
        self.cos_m, self.sin_m = math.cos(margin), math.sin(margin)
        self.th, self.mm = math.cos(math.pi - margin), math.sin(math.pi - margin) * margin

    def forward(self, emb, labels):
        cos = F.linear(F.normalize(emb), F.normalize(self.W)).clamp(-1 + 1e-7, 1 - 1e-7)
        sin = (1 - cos * cos).sqrt()
        phi = cos * self.cos_m - sin * self.sin_m                  # cos(theta + m)
        phi = torch.where(cos > self.th, phi, cos - self.mm)       # keep it decreasing past pi - m
        onehot = F.one_hot(labels, cos.shape[1]).bool()
        loss = F.cross_entropy(self.s * torch.where(onehot, phi, cos), labels)
        return loss, (cos.argmax(1) == labels).float().mean()
