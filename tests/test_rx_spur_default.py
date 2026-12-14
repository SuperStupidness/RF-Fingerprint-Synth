"""The receiver spur in profile_from_log follows the command line's rule (2026-12-06, eighth update): on at the
configs in RX_SPUR_DEFAULT (433 and 2400 MHz), off elsewhere; rx_spur=False gives the earlier Python output.

Named inputs and expected outputs:
  1 30BF779 at 77_433, 89_433, 89_2400 and 77_915, synth_run seed 5, 3 bursts, rx_spur=False: md5 of profile, tx, rx
    and ground truth equal to profile_from_log's default before this update (PINS, recorded from git archive
    5ff2e6a); the new default at 77_915 equals its pin too (no spur at 915 MHz)
  2 the default puts the spur in at 433 and 2400 MHz and nowhere else, as the command line does
  3 round trip: the default profile at 77_433 and 77_2400, one run of 200 bursts, rx_spur.estimate_rx_spur: each
    harmonic's complex coefficient c = a exp(j theta) within 3 SE of the profile's, SE = rms spread of c over 8
    disjoint blocks of 25 bursts (each block's phase moved back to the capture start) / sqrt(8); with rx_spur=False
    each |c| within 3 SE of 0
    python -m pytest -q tests/test_rx_spur_default.py
"""
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
sys.path.insert(0, str(G / "tests"))
import pin_setup  # noqa: E402
import rx_spur  # noqa: E402
import synth_dataset as sd  # noqa: E402

# profile_from_log("30BF779", cfg, match_captures=False) at 5ff2e6a (rx_spur False then), MKL_NUM_THREADS=1
PINS = {"77_433": "37cc2851589a86c0d961b49cfada06d5", "89_433": "447b0c5a601ef54e362cb5752c1600dd",
        "89_2400": "9fd3c5dbc8cb1a2f86c3adff4b8d58c1", "77_915": "316ce76d9a243c71f67cd0b8b6bf9f1d"}
PIN_SETUP = {"numpy": "2.1.3", "scipy": "1.15.3", "numpy_blas": "mkl-sdl 2023.1", "scipy_blas": "mkl-sdl 2023.1",
             "numpy_simd": "SSE SSE2 SSE3 SSSE3 SSE41 POPCNT SSE42 AVX F16C FMA3 AVX2", "blas_env": {}}
CONFIGS = ("77_433", "77_915", "77_2400", "89_433", "89_915", "89_2400")


def _profile(cfg, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return sd.profile_from_log("30BF779", cfg, **kw, match_captures=False)


def _pin_md5(prof, var):
    tx, rx, p = sd.synth_run(prof, var, np.random.default_rng(5), {}, 3)
    h = hashlib.md5(json.dumps(prof, sort_keys=True, default=str).encode())
    h.update(np.asarray(tx).tobytes())
    h.update(np.asarray(rx).tobytes())
    h.update(json.dumps(sd.truth_fields(p), sort_keys=True).encode())
    return h.hexdigest()


@pytest.mark.slow                    # bit identity, as the hash cases: the full suite
@pytest.mark.parametrize("cfg", sorted(PINS))
def test_rx_spur_false_restores(cfg):
    pin_setup.skip_unless_recorded(PIN_SETUP)
    assert _pin_md5(*_profile(cfg, rx_spur=False)) == PINS[cfg]
    if cfg == "77_915":
        assert _pin_md5(*_profile(cfg)) == PINS[cfg]


def test_default_follows_command_line():
    for cfg in CONFIGS:                  # the command line's rule since 2026-11-18: on at 433 and 2400 MHz
        assert bool(_profile(cfg)[0].get("rx_spur_enabled")) == (cfg.split("_")[1] in ("433", "2400")), cfg


@pytest.mark.slow                    # two runs of 200 bursts per config
@pytest.mark.parametrize("cfg", ["77_433", "77_2400"])
def test_round_trip(cfg):
    n, k = 200, 8
    for on in (True, False):
        prof, var = _profile(cfg) if on else _profile(cfg, rx_spur=False)
        tx, rx, _ = sd.synth_run(prof, var, np.random.default_rng(11), {}, n)
        tx = np.asarray(tx)[:sd.BURST_LEN]
        rx = np.asarray(rx)
        amps, phases, _d = rx_spur.estimate_rx_spur(rx, tx, n_bursts=n)
        c = np.asarray(amps) * np.exp(1j * np.asarray(phases))
        m = n // k * sd.BURST_SPACING
        h = np.asarray(rx_spur.RX_SPUR_HARMONICS)
        cb = []
        for i in range(k):
            a_, p_, _ = rx_spur.estimate_rx_spur(rx[i * m:(i + 1) * m], tx, n_bursts=n // k)
            # the block's sample 0 is capture sample i m: its phase carries 2 pi h i m / period more
            cb.append(np.asarray(a_) * np.exp(1j * (np.asarray(p_) - 2 * np.pi * h * i * m / rx_spur.RX_SPUR_PERIOD)))
        cb = np.asarray(cb)
        se = np.sqrt(np.sum(np.abs(cb - cb.mean(axis=0)) ** 2, axis=0) / (k - 1) / k)
        c0 = (np.asarray(prof["rx_spur"]["amps_rad"]) * np.exp(1j * np.asarray(prof["rx_spur"]["phases_rad"]))
              if on else np.zeros(len(h)))
        assert np.all(np.abs(c - c0) <= 3 * se), (cfg, on, c, c0, se)
