"""Alternative inputs for the encoder, computed once per set on the GPU (train.py --input).

cdp(x)       cycle domain profile: non-conjugate spectral correlation by the FFT accumulation
             method (FAM), CDP(alpha) = max over f of |S_x^alpha(f)|, in dB, 1016 bins over
             alpha = -fs..fs. A frequency offset only moves the non-conjugate SCD along f, so
             the max over f makes it CFO-blind (the user's aim: a drift-proof representation).
residual(rx, tx)  rx with its CFO removed, minus the run's transmitted burst fitted to it
             (integer + sub-sample delay and a complex gain, least squares).
align_ls(x, ref) rx moved onto its tx as measure_pa_mod_depth.align (the deviation plots), batched.
represent(kind, x, t)  per-batch time-series pictures of an aligned burst x against its tx t
             (2026-11-05): devts, devspec, amphist, const; see there.
ssca(x, Np), scd_image(x, kind, Np)  2-D spectral correlation of a burst (2026-11-06): SSCA with a flattop
             channelizer, regridded to an (f, alpha) picture, of the data portion (scd) or the preamble (scdpre).
"""
import math

import torch

FS = 5e6
NP, HOP, P2 = 64, 16, 512        # channels, channelizer hop, second-FFT length
KEEP = P2 * HOP // NP // 2       # second-FFT bins kept either side of each strip centre (64)
POOL = 16                        # 127 strips x 128 bins = 16256 -> max-pooled to 1016


def cdp(x, bs=32):
    """Complex bursts (N, L) -> (N, 1016) float32, CDP in dB."""
    out = []
    for i in range(0, len(x), bs):
        out.append(_cdp(x[i:i + bs].to(torch.complex64)))
    return torch.cat(out)


def _cdp(x):
    B, N = x.shape
    dev = x.device
    P = (N - NP) // HOP + 1
    n = torch.arange(P, device=dev)
    k = torch.arange(NP, device=dev)
    win = torch.hamming_window(NP, periodic=False, device=dev)
    frames = x[:, n[:, None] * HOP + k[None, :]] * win                    # (B, P, NP)
    X = torch.fft.fft(frames, dim=-1)
    X = X * torch.exp(-2j * math.pi * (n[:, None] * HOP * k[None, :] / NP))   # FAM phase correction
    X = torch.fft.fftshift(X, dim=-1).transpose(1, 2)                    # (B, NP, P), k = -32..31
    Z = X[:, :, None, :] * X[:, None, :, :].conj()                        # (B, NP, NP, P) pairs
    S = torch.fft.fftshift(torch.fft.fft(Z, n=P2, dim=-1), dim=-1)        # alpha offset within strip
    S = S[..., P2 // 2 - KEEP:P2 // 2 + KEEP].abs()                       # (B, NP, NP, 2*KEEP)
    # strip of the pair (k1, k2): alpha = (k1 - k2) fs/NP + offset; max over pairs with the
    # same k1 - k2 is the max over f
    d = (k[:, None] - k[None, :] + NP - 1).reshape(-1)                    # 0 .. 2NP-2
    S = S.reshape(B, NP * NP, 2 * KEEP)
    prof = torch.full((B, 2 * NP - 1, 2 * KEEP), 0.0, device=dev)
    prof = prof.scatter_reduce(1, d[None, :, None].expand(B, -1, 2 * KEEP), S, reduce="amax",
                               include_self=False)
    prof = prof.reshape(B, -1)                                            # alpha ascending
    prof = prof[:, :prof.shape[1] // POOL * POOL].reshape(B, -1, POOL).amax(-1)
    return 20 * torch.log10(prof + 1e-12)


def x4_cfo(x, zero_pad=16):
    """Per-burst CFO (Hz) from the 4th-power spectral line, as rx_spur._x4_cfo, batched."""
    s = x.to(torch.complex128) ** 4
    nfft = 2 ** math.ceil(math.log2(x.shape[1])) * zero_pad
    mag = torch.fft.fft(s, n=nfft).abs()
    kk = mag.argmax(1)
    a, b, c = (torch.log(mag.gather(1, ((kk + j) % nfft)[:, None])[:, 0] + 1e-300) for j in (-1, 0, 1))
    den = a - 2 * b + c
    dd = torch.where(den != 0, (0.5 * (a - c) / den).clamp(-0.5, 0.5), torch.zeros_like(den))
    f = torch.where(kk < nfft // 2, kk, kk - nfft).to(torch.float64) * FS / nfft
    return (f + dd * FS / nfft) / 4


def residual(rx, tx, data=slice(500, 5500), bs=256):
    """rx (N, L) and each burst's transmitted burst tx (N, L) -> rx(CFO removed) - g tx(t - tau)."""
    out = []
    for i in range(0, len(rx), bs):
        out.append(_residual(rx[i:i + bs].to(torch.complex128), tx[i:i + bs].to(torch.complex128), data))
    return torch.cat(out).to(torch.complex64)


FIR_LAGS = (-6, 20)     # fixed span for every channel level (signal-generation-5e, 2026-11-14: covers TDL-A 300 ns)


def fir_residual(rx, tx, data=slice(500, 5500), lags=FIR_LAGS, bs=64):
    """residual() with step d replaced by a tx-aided LS FIR: rx (CFO removed) - sum_k h_k tx(t - tau0 - k),
    k in lags, tau0 the integer part of the cross-correlation delay, h fitted on the whole burst (as residual()'s
    gain). Takes out the linear response (the radio's own and a channel's) and leaves h * (the non-linear terms)."""
    out = []
    k = torch.arange(lags[0], lags[1] + 1, device=rx.device)
    for i in range(0, len(rx), bs):
        r = remove_cfo(rx[i:i + bs].to(torch.complex128), data)
        t = tx[i:i + bs].to(torch.complex128)
        t = shift(t, torch.round(_delay(r, t)))
        N, pad = t.shape[1], int(max(-lags[0], lags[1]))
        tp = torch.nn.functional.pad(t, (pad, pad))
        Y = tp[:, torch.arange(N, device=rx.device)[:, None] - k[None, :] + pad]        # (b, N, K): tx(n - k)
        G = Y.mH @ Y
        G = G + 1e-9 * G.diagonal(dim1=1, dim2=2).real.mean(1)[:, None, None] * torch.eye(len(k), device=rx.device)
        h = torch.linalg.solve(G, Y.mH @ r[..., None])
        out.append((r - (Y @ h)[..., 0]).to(torch.complex64))
    return torch.cat(out)


EQ_LAGS = (-30, 30)     # 61 taps centred: inverts a 28-tap channel (signal-generation-5e, 2026-11-14), every level


def eq_residual(rx, tx, data=slice(500, 5500), lags=EQ_LAGS, bs=32, ridge=1e-6):
    """Arm iii input: equalise the received burst onto its tx and keep what is left, w * rx - tx. rx with CFO
    removed, tx moved by the integer part of the cross-correlation delay, w an LS FIR (lags) fitted on the whole
    burst so that sum_k w_k rx(n - k) ~ tx(n). Takes the channel off the PA term too (fir_residual leaves h * PA),
    and the radio's own linear response with it; costs noise gain in channel notches (ridge relative to the mean
    diagonal of R^H R)."""
    out = []
    k = torch.arange(lags[0], lags[1] + 1, device=rx.device)
    for i in range(0, len(rx), bs):
        r = remove_cfo(rx[i:i + bs].to(torch.complex128), data)
        t = tx[i:i + bs].to(torch.complex128)
        t = shift(t, torch.round(_delay(r, t)))
        N, pad = r.shape[1], int(max(-lags[0], lags[1]))
        rp = torch.nn.functional.pad(r, (pad, pad))
        R = rp[:, torch.arange(N, device=rx.device)[:, None] - k[None, :] + pad]        # (b, N, K): rx(n - k)
        G = R.mH @ R
        G = G + ridge * G.diagonal(dim1=1, dim2=2).real.mean(1)[:, None, None] * torch.eye(len(k), device=rx.device)
        w = torch.linalg.solve(G, R.mH @ t[..., None])
        out.append(((R @ w)[..., 0] - t).to(torch.complex64))
    return torch.cat(out)

REM_FIT = slice(0, 5520)     # rem_residual: LS fit over the burst
REM_TAIL = slice(5620, 6480)  # and the null tail, whose mean is removed


def rem_residual(rx, tx, data=slice(500, 5500), lags=FIR_LAGS, bs=32):
    """The "remainder" input (signal-generation-5e, 2026-11-14): every impairment we measure taken out before the net
    sees the burst. Front end as fir_residual (CFO removed, tx moved by the integer delay); one complex LS fit over
    REM_FIT of rx on
      tx(n - k), k in lags                       channel + the radio's linear response (the firres FIR)
      tx|tx|^2 at lags -5, 0, +5; tx|tx|^4      PA cubic with short memory, quintic
      conj(tx)                                   IQ image
      1                                          in-burst leak / DC
      |tx|^2 - mean, tx^2                        the leak seen through the compressed PA
    The fit is subtracted over samples 0 .. REM_TAIL.start; from there to the end the tail mean (over REM_TAIL) is
    subtracted, so the leak level and angle are gone there too. Full length, no rescaling."""
    out = []
    k = torch.arange(lags[0], lags[1] + 1, device=rx.device)
    for i in range(0, len(rx), bs):
        r = remove_cfo(rx[i:i + bs].to(torch.complex128), data)
        t = tx[i:i + bs].to(torch.complex128)
        t = shift(t, torch.round(_delay(r, t)))
        N, pad = t.shape[1], int(max(-lags[0], lags[1]))
        n = torch.arange(N, device=rx.device)
        tp = torch.nn.functional.pad(t, (pad, pad))
        lag = lambda z, kk: z[:, n[:, None] - kk[None, :] + pad]                       # (b, N, K): z(n - k)
        c3 = tp * tp.abs() ** 2
        p2 = t.abs() ** 2
        cols = [lag(tp, k), lag(c3, torch.tensor([-5, 0, 5], device=rx.device)),
                (t * p2 ** 2)[..., None], t.conj()[..., None], torch.ones_like(t)[..., None],
                (p2 - p2[:, REM_FIT].mean(1, keepdim=True)).to(t.dtype)[..., None], (t * t)[..., None]]
        Y = torch.cat(cols, 2)
        Yf = Y[:, REM_FIT]
        G = Yf.mH @ Yf
        G = G + 1e-9 * G.diagonal(dim1=1, dim2=2).real.mean(1)[:, None, None] * torch.eye(Y.shape[2], device=rx.device)
        h = torch.linalg.solve(G, Yf.mH @ r[:, REM_FIT, None])
        e = r - (Y @ h)[..., 0]
        e[:, REM_TAIL.start:] = r[:, REM_TAIL.start:] - r[:, REM_TAIL].mean(1, keepdim=True)
        out.append(e.to(torch.complex64))
    return torch.cat(out)


def remove_cfo(x, data=slice(500, 5500)):
    t = torch.arange(x.shape[1], device=x.device, dtype=torch.float64)
    return x * torch.exp(-2j * math.pi * x4_cfo(x[:, data])[:, None] * t / FS)


def _delay(a, b):
    """Per-row tau (samples, sub-sample) such that a(t) ~ g b(t - tau): cross-correlation peak."""
    nfft = 2 ** math.ceil(math.log2(2 * a.shape[1]))
    c = torch.fft.ifft(torch.fft.fft(a, n=nfft) * torch.fft.fft(b, n=nfft).conj()).abs()
    k0 = c.argmax(1)
    p, q, r = (c.gather(1, ((k0 + j) % nfft)[:, None])[:, 0] for j in (-1, 0, 1))
    den = p - 2 * q + r
    frac = torch.where(den != 0, (0.5 * (p - r) / den).clamp(-0.5, 0.5), torch.zeros_like(den))
    return torch.where(k0 < nfft // 2, k0, k0 - nfft).to(torch.float64) + frac


def shift(x, tau):
    """x(t - tau) per row, sub-sample, by an FFT phase ramp (zero-padded, so no wrap-around)."""
    N = x.shape[1]
    nfft = 2 ** math.ceil(math.log2(2 * N))
    f = torch.fft.fftfreq(nfft, device=x.device, dtype=torch.float64)
    return torch.fft.ifft(torch.fft.fft(x, n=nfft) * torch.exp(-2j * math.pi * f[None, :] * tau[:, None]))[:, :N]


def align_to(x, ref):
    """x moved onto ref: delayed and scaled (complex gain) so that it best matches ref (LS)."""
    xs = shift(x, -_delay(x, ref))
    g = (ref.conj() * xs).sum(1) / (ref.abs() ** 2).sum(1)
    return xs / g[:, None]


def _residual(rx, tx, data):
    rx = remove_cfo(rx, data)
    txs = shift(tx, _delay(rx, tx))
    g = (txs.conj() * rx).sum(1) / (txs.abs() ** 2).sum(1)
    return rx - g[:, None] * txs


NMF_NFFT, NMF_HOP, NMF_PAD = 256, 64, (192, 220)      # 6500 + 412 = 256 + 64 x 104: every sample in 4 frames


def stft_full(r):
    """(N, L) complex -> (N, 256, frames) complex, two-sided, raw FFT bin order, periodic Hann, hop 64, zero padding
    192 in front and 220 behind (2026-11-30, the NMF input): every original sample lies in exactly 4 frames."""
    z = lambda n: torch.zeros(r.shape[0], n, dtype=r.dtype, device=r.device)
    rp = torch.cat([z(NMF_PAD[0]), r, z(NMF_PAD[1])], 1)
    w = torch.hann_window(NMF_NFFT, dtype=r.real.dtype, device=r.device)
    return torch.stft(rp, NMF_NFFT, NMF_HOP, window=w, center=False, return_complex=True, onesided=False)


def istft_full(X, n):
    """Inverse of stft_full: (N, 256, frames) -> (N, n) by weighted overlap-add divided by sum_m w^2 = 1.5."""
    w = torch.hann_window(NMF_NFFT, dtype=X.real.dtype, device=X.device)
    f = torch.fft.ifft(X, dim=1) * w[None, :, None]
    out = torch.zeros(X.shape[0], NMF_NFFT + NMF_HOP * (X.shape[2] - 1), dtype=f.dtype, device=X.device)
    for t in range(X.shape[2]):
        out[:, t * NMF_HOP:t * NMF_HOP + NMF_NFFT] += f[:, :, t]
    return out[:, NMF_PAD[0]:NMF_PAD[0] + n] / 1.5


def nmf_activations(V, W, iters=100):
    """V (N, F, T) >= 0, fixed W (F, K) >= 0 -> H (N, K, T): H_0 = W^T V, then `iters` Lee-Seung multiplicative updates
    H <- H (W^T V) / (W^T W H + 1e-12) (Frobenius cost)."""
    W = W.to(V.dtype)
    WtV = torch.einsum("fk,nft->nkt", W, V)
    WtW = W.T @ W
    H = WtV.clone()
    for _ in range(iters):
        H = H * WtV / (torch.einsum("kj,njt->nkt", WtW, H) + 1e-12)
    return H


def nmf_project(r, W, iters=100):
    """r (N, L) complex, W (256, K) -> r^ (N, L) complex64: |STFT| replaced by W H (nmf_activations), phase kept,
    back to the time domain (istft_full)."""
    X = stft_full(r.to(torch.complex128))
    V = X.abs()
    phi = torch.where(V > 0, X / torch.where(V > 0, V, torch.ones_like(V)), torch.ones_like(X))
    Vh = torch.einsum("fk,nkt->nft", W.to(V.dtype), nmf_activations(V, W, iters))
    return istft_full(Vh * phi, r.shape[1]).to(torch.complex64)


def residual_nmf(rx, tx, W, data=slice(500, 5500), bs=256, iters=100):
    """residual() through nmf_project with the stored dictionary W (256, K) (2026-11-30, user via signal-generation-5e):
    rx, tx (N, L) -> (N, L) complex64."""
    return torch.cat([nmf_project(residual(rx[i:i + bs], tx[i:i + bs], data, bs), W, iters)
                      for i in range(0, len(rx), bs)])


def residual_tx(rx, tx, data=slice(500, 5500), bs=256):
    """residual() rotated into the tx frame (2026-11-30, user via signal-generation-5e): rx (N, L) and each burst's
    transmitted burst tx (N, L) -> (rx(CFO removed) - g tx(t - tau)) conj(g) / |g|, complex64 (N, L). The same fit as
    residual(); |residual_tx| = |residual| sample by sample, and a carrier phase on rx cancels."""
    out = []
    for i in range(0, len(rx), bs):
        r = remove_cfo(rx[i:i + bs].to(torch.complex128), data)
        txs = shift(tx[i:i + bs].to(torch.complex128), _delay(r, tx[i:i + bs].to(torch.complex128)))
        g = (txs.conj() * r).sum(1) / (txs.abs() ** 2).sum(1)
        out.append((r - g[:, None] * txs) * (g.conj() / g.abs())[:, None])
    return torch.cat(out).to(torch.complex64)


def average(xg, tx, data=slice(500, 5500), passes=2, residual=False):
    """AVG input. xg (G, K, N): K bursts of one run per row; tx (G, N): that run's transmitted
    burst. Each burst: CFO removed, then delay and complex gain aligned to the group mean
    (iterated). The average is then put into the tx frame (delay, phase, gain), so there is no
    random phase. Returns (G, 4, N) float32: average I, Q and tx I, Q; or with residual=True
    (G, 2, N): average - tx.

    The 4-channel form hands the network each run's payload noise-free, and every (radio, run)
    has its own payload: on W6s it memorised payload -> radio (training loss ~0, held-out
    synthetic at chance, 2026-10-05). The residual form does not carry the payload as a key."""
    G, K, N = xg.shape
    x = remove_cfo(xg.reshape(G * K, N).to(torch.complex128), data)
    ref = x.reshape(G, K, N)[:, 0]
    for _ in range(passes):
        ref = align_to(x, ref.repeat_interleave(K, 0)).reshape(G, K, N).mean(1)
    tx = tx.to(torch.complex128)
    tx = tx / tx[:, data].abs().pow(2).mean(1, keepdim=True).sqrt()
    avg = align_to(ref, tx)
    if residual == "iq":            # AVGIQ: the average alone (CFO-blind), in the tx frame
        return torch.stack([avg.real, avg.imag], 1).float()
    if residual:
        res = avg - tx
        return torch.stack([res.real, res.imag], 1).float()
    return torch.stack([avg.real, avg.imag, tx.real, tx.imag], 1).float()


def average_keep_cfo(xg, tx, pre=slice(0, 500), wander=None):
    """AVGIQ-CFO input: K bursts of a run averaged WITHOUT removing the CFO. Each burst is moved
    onto the run's tx by delay (sub-sample) and one constant phase, measured over the preamble,
    so every burst's CFO phase ramp starts from the same point and survives the average (its
    slope is then measured ~sqrt(K) better). Returns (G, 2, N) float32: average I, Q.

    wander (G, K) Hz, optional (AVGIQ-CFO-DW): each burst's CFO minus its run's mean CFO, removed
    first, so every burst carries the run-mean ramp and burst-to-burst LO wander does not smear
    the average (it did at 89_2400: +-16 Hz between bursts)."""
    G, K, N = xg.shape
    x = xg.reshape(G * K, N).to(torch.complex128)
    if wander is not None:
        t_s = torch.arange(N, device=x.device, dtype=torch.float64) / FS
        x = x * torch.exp(-2j * math.pi * wander.reshape(-1, 1).to(torch.float64) * t_s)
    t = tx.to(torch.complex128).repeat_interleave(K, 0)
    xs = shift(x, -_delay(x, t))
    ph = torch.angle((xs[:, pre] * t[:, pre].conj()).sum(1, keepdim=True))
    xs = xs * torch.exp(-1j * ph)
    avg = xs.reshape(G, K, N).mean(1)
    avg = avg / avg.abs().pow(2).mean(1, keepdim=True).sqrt()
    return torch.stack([avg.real, avg.imag], 1).float()


MAX_LAG = 32                     # integer search of align_ls (measure_pa_mod_depth.MAX_LAG)
_GRID = torch.arange(-1.5, 1.5001, 0.05, dtype=torch.float64)


def align_ls(x, ref):
    """x (B, N) moved onto ref (B, N), as measure_pa_mod_depth.align (dev_hist/amp_hist figures):
    integer lag within +-MAX_LAG from |circular cross-correlation|, then the sub-sample delay that
    maximises |<x shifted, ref>| on a 0.05-sample grid over +-1.5 (parabolic refinement), then the
    complex gain <x, ref> / <x, x>. complex128 in and out."""
    N = x.shape[1]
    X, R = torch.fft.fft(x), torch.fft.fft(ref)
    c = torch.fft.ifft(X * R.conj()).abs()
    lags = torch.arange(-MAX_LAG, MAX_LAG + 1, device=x.device)
    k = lags[c[:, lags % N].argmax(1)]
    f = torch.fft.fftfreq(N, device=x.device, dtype=torch.float64)
    Xk = X * torch.exp(2j * math.pi * f[None, :] * k[:, None])            # fft of roll(x, -k)
    g = _GRID.to(x.device)
    a = ((Xk * R.conj()) @ torch.exp(-2j * math.pi * g[:, None] * f[None, :]).T).abs()
    j = a.argmax(1).clamp(1, len(g) - 2)
    p, q, r = (a.gather(1, (j + d)[:, None])[:, 0] for d in (-1, 0, 1))
    den = p - 2 * q + r
    tau = g[j] + 0.05 * torch.where(den != 0, 0.5 * (p - r) / den, torch.zeros_like(den))
    xs = torch.fft.ifft(Xk * torch.exp(-2j * math.pi * f[None, :] * tau[:, None]))
    return xs * ((xs.conj() * ref).sum(1) / (xs.abs() ** 2).sum(1))[:, None]


def _splat(u, v, w, nu, nv):
    """Bilinear soft histogram. u, v (B, M) continuous bin coordinates (clamped to [0, nu-1], [0, nv-1]),
    w (B, M) weights -> (B, nv, nu)."""
    u, v = u.clamp(0, nu - 1), v.clamp(0, nv - 1)
    u0, v0 = u.floor().clamp(max=nu - 2), v.floor().clamp(max=nv - 2)
    fu, fv = u - u0, v - v0
    u0, v0 = u0.long(), v0.long()
    out = w.new_zeros(w.shape[0], nv * nu)
    for du, wu in ((0, 1 - fu), (1, fu)):
        for dv, wv in ((0, 1 - fv), (1, fv)):
            out.scatter_add_(1, (v0 + dv) * nu + u0 + du, w * wu * wv)
    return out.view(-1, nv, nu)


TB, NB, NA, NC = 50, 32, 32, 48     # devspec column (samples), deviation bins, amplitude bins, constellation bins
DATA = slice(500, 5500)


def represent(kind, x, t, mag=(-6.0, 3.0), ph=(-12.0, 12.0)):
    """Time-series pictures of bursts x (B, L), CFO removed and moved onto their tx t (B, L) by align_ls
    (both unit data rms). Deviation z = x / t where |t| > 0.3 (data rms 1): magnitude 20 log10|z| (dB),
    phase angle z (deg); mag / ph = the plotted ranges (dB, deg), edges absorb the outliers.

    devts    (B, 3, L)        magnitude dB, phase deg (0 where |t| <= 0.3) and |t|: the deviation as a time series
    devspec  (B, 2 NB, L/TB)  deviation spectrogram: per 10 us column (TB samples) the density of the
                              magnitude (first NB rows) and phase (next NB) deviation, each column a
                              density (mean 1 per bin), dev_hist.py per burst
    amphist  (B, 2 NB, NA)    the same against |t| (0.1-1.6, data portion): per amplitude bin the density of
                              magnitude and phase deviation (AM/AM, AM/PM pictures, amp_hist.py per burst)
    const    (B, NC, NC)      constellation heat map of x (data portion, I and Q over +-1.8; rows Q, columns I),
                              in the tx phase frame, normalised to mean 1 per cell"""
    x, t = x.to(torch.complex64), t.to(torch.complex64)
    B, L = x.shape
    if kind == "const":
        xd = x[:, DATA]
        u, v = (xd.real + 1.8) / 3.6 * (NC - 1), (xd.imag + 1.8) / 3.6 * (NC - 1)
        w = ((u >= 0) & (u <= NC - 1) & (v >= 0) & (v <= NC - 1)).float()
        H = _splat(u, v, w, NC, NC)
        return H / w.sum(1).clamp_min(1)[:, None, None] * NC * NC
    thr = 0.1 if kind == "amphist" else 0.3
    ok = t.abs() > thr
    z = x / torch.where(ok, t, torch.ones_like(t))
    m = 20 * torch.log10(z.abs().clamp_min(1e-3))
    p = torch.rad2deg(torch.angle(z))
    okf = ok.float()
    if kind == "devts":
        return torch.stack([m.clamp(-20, 20) * okf, p * okf, t.abs()], 1)
    vm = (m - mag[0]) / (mag[1] - mag[0]) * (NB - 1)
    vp = (p - ph[0]) / (ph[1] - ph[0]) * (NB - 1)
    if kind == "devspec":
        nt = -(-L // TB)
        u = (torch.arange(L, device=x.device) // TB).float().expand(B, L)
    elif kind == "amphist":
        nt = NA
        vm, vp, okf = vm[:, DATA], vp[:, DATA], okf[:, DATA]
        a_ = t[:, DATA].abs()
        okf = okf * (a_ < 1.6).float()
        u = (a_ - 0.1) / 1.5 * (NA - 1)
    else:
        raise ValueError(kind)
    Hm, Hp = _splat(u, vm, okf, nt, NB), _splat(u, vp, okf, nt, NB)
    n = Hm.sum(1, keepdim=True).clamp_min(1)          # samples per column
    return torch.cat([Hm, Hp], 1) / n * NB


# ── 2-D spectral correlation (2026-11-06) ──────────────────────────────────────────────────────────
_FLATTOP = (0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368)   # scipy.signal flattop


def ssca(x, Np, win2="boxcar"):
    """Non-conjugate SSCA as cyclostationary/algorithm.py ssca_flattop (flattop channelizer of Np, hop 1,
    boxcar second window, pad_length phase fix), batched; win2="hamming": a Hamming second window (sum 1) as the
    plain ssca, whose sidelobes leave no -27 dB floor beside the alpha = 0 row. x (B, N), N even -> S (B, Np, N):
    rows k = -Np/2 .. Np/2-1, columns q = -N/2 .. N/2-1, f = k/(2 Np) - q/(2 N), alpha = k/Np + q/N
    (cycles per sample)."""
    B, N = x.shape
    h = Np // 2
    i = torch.arange(Np, device=x.device, dtype=torch.float64)
    win = sum((-1) ** j * c * torch.cos(2 * math.pi * j * i / Np) for j, c in enumerate(_FLATTOP))
    z = torch.zeros(B, h, dtype=x.dtype, device=x.device)
    fr = torch.cat([z, x, z], 1).unfold(1, Np, 1)[:, :N]                 # (B, N, Np): x[n - h + i]
    X = torch.fft.fftshift(torch.fft.fft(fr * win.to(x.real.dtype), dim=-1), dim=-1)
    k = torch.arange(-h, Np - h, device=x.device, dtype=torch.float64)
    n = torch.arange(N, device=x.device, dtype=torch.float64)
    E = torch.exp(-2j * math.pi * (n[:, None] - h) * k[None, :] / Np).to(x.dtype)
    w2 = (torch.hamming_window(N, periodic=False, dtype=torch.float64, device=x.device) if win2 == "hamming"
          else torch.ones(N, dtype=torch.float64, device=x.device))
    X = X * (x.conj()[:, :, None] * E) * (w2 / w2.sum()).to(x.real.dtype)[None, :, None]
    return torch.fft.fftshift(torch.fft.fft(X, dim=1), dim=1).transpose(1, 2)


SCD_REGION = {"scd": (slice(500, 5500), 5120), "scdpre": (slice(0, 500), 640),   # samples, zero-padded length
              "scdall": (slice(0, 6500), 6656)}                                  # whole burst (2026-11-09)
SCD_A = 320                       # alpha bins over [0, 1) cycles/sample: alpha = k/5 sits on bin 64 k
_SCD_CELL = {}


def _scd_cells(Np, N, dev):
    """Flat cell of every SSCA point in the (Np f bins) x (SCD_A alpha bins) picture, -1 = alpha < 0."""
    key = (Np, N, str(dev))
    if key not in _SCD_CELL:
        k = torch.arange(-(Np // 2), Np - Np // 2, device=dev, dtype=torch.float64)[:, None]
        q = torch.arange(-(N // 2), N - N // 2, device=dev, dtype=torch.float64)[None, :]
        f, al = k / (2 * Np) - q / (2 * N), k / Np + q / N
        ia = torch.round(al * SCD_A).long()
        jf = torch.floor((f + 0.5) * Np).long().clamp(0, Np - 1)
        _SCD_CELL[key] = torch.where((ia >= 0) & (ia < SCD_A), jf * SCD_A + ia, -1).reshape(-1)
    return _SCD_CELL[key]


def scd_image(x, kind, Np, k=1, win2="boxcar", mask0=False, t=None):
    """|S| of the burst's data portion (scd) or preamble (scdpre), the max over each (f, alpha) cell, in dB,
    scaled to (dB + 50) / 20 and floored at -100 dB: (B / k, Np, SCD_A), rows f from -1/2 up, columns alpha
    0 .. 1 (|S| is even in alpha). Bursts at unit data rms, CFO removed (the non-conjugate SCD then sits on
    its f). k > 1: every k consecutive bursts (one run) give one picture, |S|^2 averaged before the dB.
    win2: the SSCA's second window (ssca). mask0: the alpha = 0 band (first two alpha bins, |alpha| < 23 kHz: the
    PSD, which carries the session's receive shaping) set to the floor. t (B, L), optional: each burst's tx (x moved
    onto it, align_ls): the picture is then |S_x - S_t|, which removes the payload's own SCD (its self-noise is the
    same in rx and tx); cd's spec, 2026-11-06."""
    sl, N = SCD_REGION[kind]
    cell = _scd_cells(Np, N, x.device)
    keep = cell >= 0
    out = []
    step = max(1, 2 ** 27 // (Np * N) // k // (2 if t is not None else 1)) * k     # ~1 GB per chunk, whole groups
    pad = lambda v: torch.cat([v, v.new_zeros(len(v), N - v.shape[1])], 1)
    for b in range(0, len(x), step):
        y = pad(x[b:b + step, sl].to(torch.complex64))
        S = ssca(y, Np, win2)
        if t is not None:
            S = S - ssca(pad(t[b:b + step, sl].to(torch.complex64)), Np, win2)
        S = S.abs().reshape(len(y), -1)[:, keep]
        im = S.new_zeros(len(y), Np * SCD_A).scatter_reduce(1, cell[keep].expand(len(y), -1), S, reduce="amax")
        im = im.pow(2).view(-1, k, Np * SCD_A).mean(1)
        im = im.view(-1, Np, SCD_A)
        if mask0:
            im[:, :, :2] = 0
        out.append((10 * torch.log10(im.clamp_min(1e-10)) + 50) / 20)
    return torch.cat(out)
