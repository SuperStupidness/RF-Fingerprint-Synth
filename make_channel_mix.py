#!/usr/bin/env python3
"""Join several channel banks (and, optionally, unit-tap rows) into one mixed bank. NumPy only.

A run that picks from a mixed bank sees a channel of random severity, which is what a training set
needs. Make the component banks with make_channel_bank.py first, with a seed that differs from the
banks used for testing so that no realisation is shared:

    python make_channel_bank.py --model D --delay-spread-ns 30  --n 334 --seed 1 --out tmp_mix
    python make_channel_bank.py --model A --delay-spread-ns 30  --n 334 --seed 1 --out tmp_mix
    ...
    python make_channel_mix.py --identity 334 --out data/channels/chan_mix_5msps.npz tmp_mix/chan_*.npz

The shipped chan_mix_5msps.npz holds 334 rows each of: no channel, TDL-D 30 ns, TDL-A 30 ns,
TDL-A 100 ns, TDL-D 300 ns, TDL-A 300 ns, all drawn with seed 1 (the single-model banks are seed 0).
Extra keys: src (N,) the component of each row, src_names its label.
"""
import argparse
import glob

import numpy as np

import channel_bank as cb

ap = argparse.ArgumentParser()
ap.add_argument("banks", nargs="+", help="component bank files (wildcards allowed)")
ap.add_argument("--identity", type=int, default=0, help="rows with no channel (a unit tap at zero delay)")
ap.add_argument("--out", required=True)
a = ap.parse_args()

files = sorted(f for pat in a.banks for f in glob.glob(pat))
banks = [cb.load_bank(f) for f in files]
fs, l_min = banks[0]["fs"], banks[0]["l_min"]
assert all(b["fs"] == fs and b["l_min"] == l_min for b in banks), "component banks differ in fs or l_min"
L = max(b["taps"].shape[1] for b in banks)
taps, gain, mean_d, rms_d, src, names, notes = [], [], [], [], [], [], []
if a.identity:
    t = np.zeros((a.identity, L), np.complex64)
    t[:, -l_min] = 1
    taps.append(t); gain.append(np.zeros(a.identity)); mean_d.append(np.zeros(a.identity)); rms_d.append(np.zeros(a.identity))
    src.append(np.zeros(a.identity, np.int64)); names.append("none")
for b in banks:
    n = len(b["taps"])
    t = np.zeros((n, L), np.complex64)
    t[:, : b["taps"].shape[1]] = b["taps"]
    taps.append(t); gain.append(b["gain_db"]); mean_d.append(b["mean_delay_ns"]); rms_d.append(b["rms_delay_ns"])
    src.append(np.full(n, len(names), np.int64)); names.append(f"TDL-{b['model']} {b['delay_spread_ns']:g} ns")
    notes.append(b["note"])
assert len(set(notes)) == 1, f"component banks were made differently: {set(notes)}"
np.savez(a.out, taps=np.concatenate(taps), l_min=np.int64(l_min), fs=np.float64(fs), model=np.str_("mix"),
         delay_spread_ns=np.float64(np.nan), gain_db=np.concatenate(gain), mean_delay_ns=np.concatenate(mean_d),
         rms_delay_ns=np.concatenate(rms_d), src=np.concatenate(src), src_names=np.array(names),
         note=np.str_("mix of " + ", ".join(f"{(np.concatenate(src) == i).sum()} x {n}" for i, n in enumerate(names))
                      + "; components: " + notes[0]))
bank = cb.load_bank(a.out)
print(a.out)
print(bank["note"])
print(cb.describe(bank))
