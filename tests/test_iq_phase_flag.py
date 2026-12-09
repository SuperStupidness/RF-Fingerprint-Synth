"""--per-radio-iq-phase (opt-in, 2026-11-30): each radio's measured IQ phase, and the IQ block before the ISI taps.

Maths. Off, the run's iq_phase_deg is the fleet quantile draw v = Q(u) (Q piecewise linear through the 101 fleet
percentiles, u one uniform word of the run's stream). On, the same word gives v = m + e ndtri(u), m the radio's July
mean and e the config's excess run spread from data/iq_phase.json ("gauss_u"); with --per-radio-nuisance the
radio's own "gauss" draw becomes m + e z with the same normal word. No other draw moves.
Placement: the I/Q modulator comes before the LO's phases (burst transient, phase noise), the PA and the RF response, so
its image goes through them as the signal does: y = h * (e^{j theta} (a s + b conj(s))). On, the block sits on the
shaped burst, before blocks 3-9, with the values as given; the default has put it there too since 2026-12-06
(inverse-calibrated where the PA bends; at 77_433 b = 0, so as given). With --iq-after-pa it sits after them:
y = a (h * e^{j theta} s) + b conj(h * e^{j theta} s), and a response that is a rotation e^{j theta} turns the image
ratio by e^{-2j theta}. (Placed before the ISI only, the
2026-11-30 round trip still read the amplitude leak 0.44 deg/dB; with the transient stripped it read 0.0006.)
Named inputs and expected outputs:
  1 data/iq_phase.json: format 1, the script and the input md5 recorded, 24 radios per config, e >= 0; where the
    cyclostationary session's table is present, each mean equals its row and e = sqrt(mean sd^2 - mean floor^2)
  2 profile 30BF779 / 77_433, on: variation {"kind": "gauss_u", "mu": m, "sd": e}, profile iq_at_modulator True and
    iq_phase_deg m; --per-radio-nuisance: {"kind": "gauss", "mu": m, "sd": e}; --iq-after-pa: no iq_at_modulator
    key; default: iq_at_modulator True with the fleet's quantile draw
  3 a config or radio without an entry (89_433) stops with a message naming data/iq_phase.json
  4 two runs of 2 bursts, seed 7, on vs off: every ground-truth field equal except iq_phase_deg, which is
    m + e ndtri(Q^-1(v_off)); float rounding only
  5 add_iq_imbalance's input, 2 bursts: on, one call per run on the shaped burst, equal at unit data power to the
    transmitted reference tx (complex64 rounding); with --iq-after-pa, one call per burst, on a burst that differs
    from tx
  6 command line: with --per-radio-nuisance it runs; at 89_433 it stops with the message of 3
  7 rotation, s complex Gaussian (N 6500, seed 1), theta 10 deg, add_iq_imbalance(., 0.3, 2.0), least squares on the
    columns e^{j theta} s and e^{j theta} conj(s): on (rotation after IQ) beta / alpha = r0 =
    (g_i - g_q e^{-j phi}) / (g_i + g_q e^{j phi}), g_i = 10^(-0.3/40), g_q = 10^(0.3/40), phi 2 deg; off (rotation
    before IQ) r0 e^{-2j theta}; rounding only
  (bit identity off: the 77_433 and 77_2400 cases' before_2026_12_06 states in regression_hashes.json, recorded before
  the change and restored by --iq-after-pa --leak-after-pa)
    python -m pytest -q tests/test_iq_phase_flag.py
"""
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtri

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
import synth_dataset as sd  # noqa: E402

DATA = json.loads((G / "data" / "iq_phase.json").read_text())
ROOT_TABLES = G.parent / "cyclo_results"


def test_data_file():
    assert DATA["format"] == 1
    assert (G / DATA["script"]).exists()
    for cfg, c in DATA["configs"].items():
        assert len(c["radios"]) == 24
        assert c["excess_run_sd_deg"] >= 0
        t = ROOT_TABLES / DATA["inputs"][cfg]["file"]
        if not t.exists():
            continue
        assert hashlib.md5(t.read_bytes()).hexdigest() == DATA["inputs"][cfg]["md5"]
        rows = [ln.split("\t") for ln in t.read_text().splitlines()[2:26]]
        for r in rows:
            assert c["radios"][r[0]]["mean_deg"] == float(r[3])
        sd2 = np.mean([float(r[5]) ** 2 for r in rows])
        fl2 = np.mean([float(r[6]) ** 2 for r in rows])
        # rounded to 1e-6 deg when written
        np.testing.assert_allclose(c["excess_run_sd_deg"], math.sqrt(max(sd2 - fl2, 0)), rtol=0, atol=5e-7)


M = DATA["configs"]["77_433"]["radios"]["30BF779"]["mean_deg"]
E = DATA["configs"]["77_433"]["excess_run_sd_deg"]


def test_profile_spec():
    prof, var = sd.profile_from_log("30BF779", "77_433", per_radio_iq_phase=True, match_captures=False)
    assert var["iq_phase_deg"] == {"kind": "gauss_u", "mu": M, "sd": E}
    assert prof["iq_at_modulator"] is True and prof["iq_phase_deg"] == M
    prof, var = sd.profile_from_log("30BF779", "77_433", per_radio_iq_phase=True, fingerprint_only=False, match_captures=False)
    assert var["iq_phase_deg"] == {"kind": "gauss", "mu": M, "sd": E}
    prof, var = sd.profile_from_log("30BF779", "77_433", iq_after_pa=True, match_captures=False)
    assert "iq_at_modulator" not in prof and var["iq_phase_deg"]["kind"] == "quantile"
    prof, var = sd.profile_from_log("30BF779", "77_433", match_captures=False)          # default since 2026-12-06: that place, fleet draw
    assert prof["iq_at_modulator"] is True and var["iq_phase_deg"]["kind"] == "quantile"


def test_no_entry_stops():
    with pytest.raises(SystemExit, match="iq_phase.json"):
        sd.profile_from_log("30BF779", "89_433", per_radio_iq_phase=True, match_captures=False)


def _run(tmp, on):
    prof, var = sd.profile_from_log("30BF779", "77_433", per_radio_iq_phase=on, match_captures=False)
    d = sd.generate(prof, var, 2, 2, str(tmp), seed=7, verbose=False)
    return json.loads((d / "ground_truth.json").read_text()), json.loads((d / "profile.json").read_text())


def test_only_phase_changes(tmp_path):
    t_off, p_off = _run(tmp_path / "off", False)
    t_on, _ = _run(tmp_path / "on", True)
    q = np.asarray(p_off["variation"]["iq_phase_deg"]["q"])
    for a, b in zip(t_off, t_on):
        assert {k: v for k, v in a.items() if k != "iq_phase_deg"} == {k: v for k, v in b.items() if k != "iq_phase_deg"}
        u = np.interp(a["iq_phase_deg"], q, np.linspace(0, 1, q.size))      # Q^-1, Q increasing
        # m + e ndtri(u): the same uniform word through the Gaussian's inverse CDF; rounding only
        np.testing.assert_allclose(b["iq_phase_deg"], M + E * ndtri(u), rtol=0, atol=1e-12)


def _unit(x):
    return x / np.sqrt(np.mean(np.abs(x[sd.DATA_START:sd.DATA_END]) ** 2))


@pytest.mark.parametrize("on", [True, False])
def test_iq_input(on, monkeypatch):
    seen = []
    iq0 = sd.add_iq_imbalance
    monkeypatch.setattr(sd, "add_iq_imbalance", lambda x, *a, **k: (seen.append(np.array(x)), iq0(x, *a, **k))[1])
    prof, var = sd.profile_from_log("30BF779", "77_433", **({"per_radio_iq_phase": True} if on else {"iq_after_pa": True}), match_captures=False)
    tx, _, _ = sd.synth_run(prof, var, np.random.default_rng(3), {}, 2)
    t = tx.astype(complex)
    if on:
        assert len(seen) == 1
        # tx is the same burst at unit data power, stored as complex64 (relative rounding 6e-8)
        np.testing.assert_allclose(_unit(seen[0]), t, rtol=0, atol=1e-6)
    else:
        assert len(seen) == 2
        assert all(np.max(np.abs(_unit(x) - t)) > 1e-3 for x in seen)


@pytest.mark.parametrize("first", [True, False])
def test_rotation_closed_form(first):
    g = np.random.default_rng(1)
    s = (g.standard_normal(6500) + 1j * g.standard_normal(6500)) / np.sqrt(2)
    rot = np.exp(1j * np.radians(10.0))
    y = rot * sd.add_iq_imbalance(s, 0.3, 2.0) if first else sd.add_iq_imbalance(rot * s, 0.3, 2.0)
    al, be = np.linalg.lstsq(np.column_stack([rot * s, rot * np.conj(s)]), y, rcond=None)[0]
    g_i, g_q, ph = 10 ** (-0.3 / 40), 10 ** (0.3 / 40), np.radians(2.0)
    r0 = (g_i - g_q * np.exp(-1j * ph)) / (g_i + g_q * np.exp(1j * ph))
    # on: r0; off: r0 e^{-2j theta}; noise-free least squares, rounding only
    np.testing.assert_allclose(be / al, r0 if first else r0 * np.exp(-2j * np.radians(10.0)), rtol=0, atol=1e-12)


@pytest.mark.slow                    # subprocess runs, a few seconds each
def test_cli_pairs(tmp_path):
    env = dict(os.environ, MKL_NUM_THREADS="1")
    base = [sys.executable, str(G / "synth_dataset.py"), "--no-match-captures", "--radio", "30BF779", "--runs", "1", "--dry-run"]
    r = subprocess.run([*base, "--config", "77_433", "--per-radio-iq-phase", "--per-radio-nuisance"],
                       env=env, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run([*base, "--config", "89_433", "--per-radio-iq-phase"], env=env, capture_output=True, text=True,
                       check=False)
    assert r.returncode != 0 and "iq_phase.json" in (r.stdout + r.stderr)
