"""synth_run's noise-budget warning (2026-12-09, fifth update).

snr_db is the whole null tail (noise, leak and receiver DC). The noise gets the budget tot = 10^(-snr_db / 10) / R
less the leak and DC, eff = tot - 10^(leak_dbc / 10) - dc^2, floored at tot / 1000. The warning says when the floor
is taken.

Named inputs and expected outputs (RADIO 30BF7B6, profile_from_log with --no-match-captures, so the leak is the
profile's level; leak, SNR and DC fixed; 3 bursts):
  1 closed form at 89_433 and 77_915: snr_db set so that eff / tot = q for leak -50 dBc and dc 1e-4, i.e.
    snr_db = -10 log10(R (10^(-5) + 1e-8) / (1 - q)), R = sum(RX_FIR_TAIL^2) for the profile's rx_fir 'tail'.
    q = 0.002: no budget warning; q = 0.0005: one, and only one, in the run
  2 the warning moves no draw: with it shown and with warnings ignored, the run's tx, rx and truth are identical.
    snr_db 300 with leak -50 dBc (the noise-free setting of the tests and the round-trip twins, floor intended): no
    warning, and snr_db 99.9 with the same leak: one
  3 the 24 measured radios' default profiles (the match set) at all six configs, one run of 2 bursts each: no budget
    warning
    python -m pytest -q tests/test_noise_budget.py
"""
import contextlib
import io
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
import synth_dataset as sd  # noqa: E402

RADIO = "30BF7B6"
TEXT = "fill the null-tail SNR budget"


def _profile(config, leak_dbc, q, dc=1e-4):
    with contextlib.redirect_stdout(io.StringIO()):
        prof, var = sd.profile_from_log(RADIO, config, match_captures=False)
    assert prof.get("rx_fir") == "tail" and not prof.get("rx_noise_fir")
    retain = float(np.sum(sd._setting("RX_FIR_TAIL") ** 2))
    # eff / tot = q  <=>  10^(leak / 10) + dc^2 = tot (1 - q),  tot = 10^(-snr_db / 10) / retain
    snr_db = -10 * math.log10(retain * (10 ** (leak_dbc / 10) + dc * dc) / (1 - q))
    prof.update(lo_leak_dbc=leak_dbc, snr_db=snr_db, rx_dc_frac=dc)
    for k in ("lo_leak_dbc", "snr_db", "rx_dc_frac"):
        var[k] = {"kind": "fixed"}
    return prof, var


def _run(prof, var, n=3, action="always"):
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter(action)
        tx, rx, p = sd.synth_run(prof, var, np.random.default_rng(0), {}, n)
    return [str(w.message) for w in caught if TEXT in str(w.message)], (tx, rx, p)


@pytest.mark.parametrize("config", ["89_433", "77_915"])
def test_boundary(config):
    assert _run(*_profile(config, -50.0, 0.002))[0] == []
    got = _run(*_profile(config, -50.0, 0.0005))[0]
    assert len(got) == 1 and "-50.0 dBc" in got[0], got


def test_warning_moves_no_draw():
    prof, var = _profile("89_433", -50.0, 0.0005)
    shown, (tx1, rx1, p1) = _run(prof, var)
    hidden, (tx2, rx2, p2) = _run(prof, var, action="ignore")
    assert len(shown) == 1 and hidden == []
    assert np.array_equal(tx1, tx2) and np.array_equal(rx1, rx2)
    assert json.dumps(sd.truth_fields(p1), sort_keys=True) == json.dumps(sd.truth_fields(p2), sort_keys=True)
    for snr_db, n_warn in ((300.0, 0), (99.9, 1)):
        prof["snr_db"] = snr_db
        assert len(_run(prof, var)[0]) == n_warn, snr_db


@pytest.mark.slow
def test_measured_radios_quiet():
    hits = []
    for radio, configs in sd._radio_configs().items():
        for config in configs:
            with contextlib.redirect_stdout(io.StringIO()):
                prof, var = sd.profile_from_log(radio, config)
            got = _run(prof, var, n=2)[0]
            hits += [(radio, config)] if got else []
    assert hits == []
