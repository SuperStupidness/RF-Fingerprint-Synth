#!/usr/bin/env python3
"""Draw a bank of channel realisations with Sionna and save them as FIR taps (see channel_bank.py).

Needs Sionna 2.x and PyTorch, which the generator does not: run this once in its own environment
and keep the .npz with the generator's data. The generator and the test scripts only read the bank.

    pip install sionna-no-rt            (in a separate environment; needs Python 3.11+ and PyTorch 2.9+)
    python make_channel_bank.py --model A --delay-spread-ns 300 --fs 5e6 --n 2000 --seed 0

The same seed gives a byte-identical file with the same Sionna and torch versions (recorded in the
bank's note). The script draws twice with the seed and stops without writing if the two draws
differ. The shipped banks were made with sionna 2.2.0 and torch 2.15.0 (CPU), seed 0.

Each realisation is one static draw of the 3GPP TR 38.901 tapped-delay-line model (TDL-A/B/C: no
line of sight; TDL-D/E: line of sight), scaled to the given rms delay spread, then turned into
taps at the sample rate with Sionna's band-limited (sinc) discrete-time channel. Speed is zero, so
a realisation does not change within a burst.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel import cir_to_time_channel
from sionna.phy.channel.tr38901 import TDL

import channel_bank as cb

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list("ABCDE"))
ap.add_argument("--delay-spread-ns", type=float, required=True)
ap.add_argument("--fs", type=float, default=5e6)
ap.add_argument("--fc", type=float, default=433.92e6, help="carrier; only matters with a non-zero speed")
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--l-min", type=int, default=-6, help="first lag kept (Sionna's default sinc pre-cursor)")
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "channels"),
                help="bank folder (default: data/channels beside this script)")
a = ap.parse_args()
if a.l_min > 0:
    ap.error("--l-min must be zero or negative: zero lag has to lie inside the taps")


def draw():
    """Seed, build the model and draw: [n,1,1,1,1,paths,1] complex, [n,1,1,paths] seconds."""
    torch.manual_seed(a.seed)
    try:                                # Sionna's own generators, where the version has them
        sionna.phy.config.seed = a.seed
    except Exception:
        pass                            # the second draw below decides whether the seed took effect
    tdl = TDL(model=a.model, delay_spread=a.delay_spread_ns * 1e-9, carrier_frequency=a.fc,
              min_speed=0.0, max_speed=0.0, precision="double", device="cpu")
    return tdl(a.n, 1, a.fs)


coef, tau = draw()
# The note records the seed, so the seed has to control the draws: draw again and compare.
coef2, tau2 = draw()
if not (torch.equal(coef, coef2) and torch.equal(tau, tau2)):
    raise SystemExit(f"two draws with seed {a.seed} differ: the seed does not control Sionna's generator in "
                     f"sionna {sionna.__version__} / torch {torch.__version__}, so the bank could not be rebuilt. "
                     f"Nothing written.")
del coef2, tau2
l_max = int(math.ceil(float(tau.max()) * a.fs)) + 6
h = cir_to_time_channel(a.fs, coef, tau, a.l_min, l_max, normalize=False)
taps = h.reshape(a.n, -1).cpu().numpy().astype(np.complex64)
assert taps.shape[1] == l_max - a.l_min + 1, taps.shape

st = np.array([cb.tap_stats(t, a.l_min, a.fs) for t in taps])
# delays from the paths themselves: the taps' own spread is inflated by the sinc tails when the
# delay spread is under a sample
pw = (coef.abs() ** 2).reshape(a.n, -1).cpu().numpy()
td = tau.reshape(a.n, -1).cpu().numpy() * 1e9
mean_d = (pw * td).sum(1) / pw.sum(1)
st[:, 1] = mean_d
st[:, 2] = np.sqrt((pw * (td - mean_d[:, None]) ** 2).sum(1) / pw.sum(1))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
name = out / f"chan_tdl{a.model.lower()}_{a.delay_spread_ns:g}ns_{a.fs / 1e6:g}msps.npz"
np.savez(name, taps=taps, l_min=np.int64(a.l_min), fs=np.float64(a.fs), model=np.str_(a.model),
         delay_spread_ns=np.float64(a.delay_spread_ns), gain_db=st[:, 0], mean_delay_ns=st[:, 1],
         rms_delay_ns=st[:, 2], path_delays_ns=tau[0, 0, 0].cpu().numpy() * 1e9,
         path_powers=(coef.abs() ** 2).mean(0).reshape(-1).cpu().numpy(),
         note=np.str_(f"sionna {sionna.__version__}, torch {torch.__version__}, TDL spec 19.2, seed {a.seed}, "
                      f"speed 0, sinc taps at fs"))
print(name)
print(cb.describe(cb.load_bank(name)))
