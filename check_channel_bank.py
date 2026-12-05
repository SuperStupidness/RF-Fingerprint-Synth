#!/usr/bin/env python3
"""Checks on channel banks and on apply_taps. NumPy only.

    python check_channel_bank.py bank1.npz [bank2.npz ...]        (wildcards allowed)

1. apply_taps with a unit tap at zero lag returns the input bit for bit.
2. apply_taps keeps a zero-delay path in place and puts a path at lag d exactly d samples later,
   and refuses taps that do not contain zero lag.
3. Per bank: zero lag lies inside the taps, the taps are finite, and gain_db is the taps' power.
   A single-model bank (make_channel_bank.py): mean power is 1 (0 dB); the mean power per tap equals
   the model's power delay profile passed through the same sinc (sum_m P_m sinc^2(l - fs tau_m)); no
   power is lost outside the taps kept.
   A mixed bank (make_channel_mix.py): rows without a channel are exact unit taps at zero lag; each
   model component has mean power 1 within the error of its number of draws.
"""
import glob
import sys

import numpy as np

import channel_bank as cb

rng = np.random.default_rng(0)
x = (rng.standard_normal(6500) + 1j * rng.standard_normal(6500)).astype(np.complex64)

h = np.zeros(13, np.complex64); h[6] = 1
y = cb.apply_taps(x, h, -6)
assert y.shape == x.shape and np.array_equal(y.astype(np.complex64), x), "identity"
print("1. unit tap at zero lag: output equals input bit for bit")

imp = np.zeros(200, np.complex128); imp[50] = 1
h = np.zeros(20, np.complex128); h[6] = 1; h[6 + 9] = 0.5j
y = cb.apply_taps(imp, h, -6)
assert y[50] == 1 and y[59] == 0.5j and np.count_nonzero(y) == 2, "delay reference"
for bad in (1, -20):                                   # zero lag before the first tap, after the last
    try:
        cb.apply_taps(imp, h, bad)
    except ValueError:
        continue
    raise AssertionError(f"apply_taps accepted l_min {bad} with {len(h)} taps")
print("2. zero-delay path stays at its sample; a path at lag 9 lands 9 samples later; taps without zero lag are refused")

files = sorted(f for pat in sys.argv[1:] for f in (glob.glob(pat) or [pat]))
for path in files:
    b = cb.load_bank(path)
    taps, fs, l_min = b["taps"].astype(np.complex128), b["fs"], b["l_min"]
    n, L = taps.shape
    assert l_min <= 0 <= l_min + L - 1, "zero lag outside the taps"
    assert np.isfinite(taps).all(), "taps not finite"
    pw = (np.abs(taps) ** 2).sum(1)
    assert np.abs(10 * np.log10(pw) - b["gain_db"]).max() < 1e-6, "gain_db is not the taps' power"
    print(f"3. {path}\n   {cb.describe(b)}")
    if "path_powers" in b:                              # single-model bank
        lag = l_min + np.arange(L)
        expect = (b["path_powers"][None, :] * np.sinc(lag[:, None] - fs * b["path_delays_ns"][None, :] * 1e-9) ** 2).sum(1)
        got = (np.abs(taps) ** 2).mean(0)
        # Monte-Carlo error of a mean of n exponential-like draws; cross terms between paths average to zero
        err = np.abs(got - expect).max() / expect.max()
        # power the kept lags hold, against the model's total path power
        kept = expect.sum() / b["path_powers"].sum()
        print(f"   mean power {10 * np.log10(pw.mean()):+.2f} dB; mean tap power vs sinc-filtered model profile: "
              f"largest gap {100 * err:.1f} % of the peak ({n} draws); kept lags hold {100 * kept:.2f} % of the model power")
        assert abs(10 * np.log10(pw.mean())) < 0.3, "mean power"
        assert err < 0.08, "power delay profile"
    elif "src" in b:                                    # mixed bank: no single model profile to compare with
        unit = np.zeros(L); unit[-l_min] = 1
        for i, nm in enumerate(b["src_names"]):
            m = b["src"] == i
            if nm == "none":
                assert np.array_equal(taps[m], np.broadcast_to(unit, (int(m.sum()), L))), "rows without a channel"
                print(f"   {int(m.sum())} x none: exact unit taps at zero lag")
            else:
                # a single-path power is exponential, so the mean of k draws is within 4 / sqrt(k) of 1
                tol = 10 * np.log10(1 + 4 / np.sqrt(m.sum()))
                mp = 10 * np.log10(pw[m].mean())
                print(f"   {int(m.sum())} x {nm}: mean power {mp:+.2f} dB (allowed +-{tol:.2f})")
                assert abs(mp) < tol, f"mean power of {nm}"
    else:
        raise AssertionError(f"{path}: neither a model profile (path_powers) nor components (src)")
print("all checks passed")
