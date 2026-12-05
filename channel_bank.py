#!/usr/bin/env python3
"""Channel tap banks: load, pick and apply. NumPy only, no Sionna or torch.

A bank is one .npz per (model, delay spread, sample rate), written once by make_channel_bank.py
(which needs Sionna). It holds N channel realisations as FIR taps at the capture sample rate:

    taps          (N, L) complex64   h[l], l = l_min .. l_min + L - 1
    l_min         int                lag of the first tap (negative: the sinc tails before zero delay)
    fs            float              sample rate the taps were made for, Hz
    model         str                3GPP TR 38.901 TDL model letter
    delay_spread_ns  float           nominal rms delay spread the model was scaled to
    gain_db       (N,)               10 log10 sum |h|^2 of each realisation
    mean_delay_ns (N,)               power-weighted mean path delay of each realisation
    rms_delay_ns  (N,)               power-weighted rms path delay of each realisation (from the
                                     paths, before band-limiting; the taps' own spread is larger
                                     when the delay spread is under a sample)
    note          str                Sionna / torch versions and the seed

Delay reference: zero delay is the model's first path. apply_taps returns a signal of the same
length with that path left in place, so burst positions do not move; later paths arrive later,
as they do on air.

Sample rate matters: a 3GPP delay spread of 30-300 ns is under two samples at 5 MS/s, so those
banks are close to one complex gain with a small slope across the band. A channel gets "worse"
with delay spread and with the loss of the line-of-sight path, so choose a ladder in those two
numbers and read band_ripple_db to see how selective a bank is over the signal band.
"""
from pathlib import Path

import numpy as np


def load_bank(path):
    """The bank as a dict; 0-d entries become Python scalars."""
    z = np.load(Path(path), allow_pickle=False)
    bank = {}
    for k in z.files:
        v = z[k]
        bank[k] = v.item() if v.ndim == 0 else v
    bank["path"] = str(path)
    return bank


def pick(bank, rng, size=None):
    """Index (or indices) of a realisation, drawn uniformly with the caller's generator."""
    return rng.integers(len(bank["taps"]), size=size)


def apply_taps(x, h, l_min):
    """y[n] = sum_l h[l] x[n - l] for l = l_min .. l_min + len(h) - 1, same length as x.

    A path at zero delay stays where it was. Samples that would need x before its start or after
    its end see zeros, as for any burst with silence around it. Zero lag has to lie inside the taps
    (l_min <= 0 <= l_min + len(h) - 1), as it does in every bank make_channel_bank.py writes.
    """
    x = np.asarray(x)
    if not l_min <= 0 <= l_min + len(h) - 1:
        raise ValueError(f"zero lag is outside the taps (l_min {l_min}, {len(h)} taps)")
    full = np.convolve(x.astype(np.complex128, copy=False), np.asarray(h, np.complex128))
    return full[-l_min: -l_min + len(x)]


def tap_stats(h, l_min, fs):
    """(gain_db, mean_delay_ns, rms_delay_ns) of one tap set, delays measured from zero lag."""
    p = np.abs(np.asarray(h, np.complex128)) ** 2
    lag = (l_min + np.arange(len(p))) / fs * 1e9
    tot = p.sum()
    mean = float((p * lag).sum() / tot)
    rms = float(np.sqrt((p * (lag - mean) ** 2).sum() / tot))
    return float(10 * np.log10(tot)), mean, rms


def band_ripple_db(h, fs, half_bw_hz, nfft=4096):
    """Peak-to-peak |H(f)| in dB over |f| <= half_bw_hz: how frequency-selective the taps are there."""
    H = np.fft.fft(np.asarray(h, np.complex128), nfft)
    f = np.fft.fftfreq(nfft, 1 / fs)
    m = 20 * np.log10(np.abs(H[np.abs(f) <= half_bw_hz]) + 1e-300)
    return float(m.max() - m.min())


def describe(bank, half_bw_hz=0.675e6):
    """One-line summary of a bank, with the selectivity over the signal band.

    The ripple is read from up to 500 rows spread evenly over the bank, so a mixed bank (rows
    grouped by component) is summarised over all its components; for one, the median ripple of
    each component follows.
    """
    fs, l_min = bank["fs"], bank["l_min"]
    n = len(bank["taps"])
    rows = np.unique(np.linspace(0, n - 1, min(n, 500)).round().astype(int))
    rip = np.array([band_ripple_db(bank["taps"][i], fs, half_bw_hz) for i in rows])
    mixed = "src" in bank
    if mixed:
        label = "mix of " + ", ".join(f"{int((bank['src'] == i).sum())} x {nm}" for i, nm in enumerate(bank["src_names"]))
    else:
        label = f"TDL-{bank['model']} DS {bank['delay_spread_ns']:.0f} ns"
    s = (f"{label} at {fs / 1e6:g} MS/s: "
         f"{n} realisations x {bank['taps'].shape[1]} taps (l_min {l_min}); "
         f"gain median {np.median(bank['gain_db']):+.1f} dB (10-90 % {np.percentile(bank['gain_db'], 10):+.1f} to "
         f"{np.percentile(bank['gain_db'], 90):+.1f}); rms delay median {np.median(bank['rms_delay_ns']):.0f} ns; "
         f"ripple over +-{half_bw_hz / 1e6:g} MHz median {np.median(rip):.1f} dB "
         f"(90th pct {np.percentile(rip, 90):.1f})")
    if mixed:
        src = bank["src"][rows]
        by = [np.median(rip[src == i]) if (src == i).any() else float("nan") for i in range(len(bank["src_names"]))]
        s += "; median by component " + " / ".join(f"{v:.1f}" for v in by)
    return s


if __name__ == "__main__":
    import sys
    for a in sys.argv[1:]:
        print(describe(load_bank(a)))
