"""Tests of --hw-swing, 2026-12-09: the swing in the transmitter's I/Q frame.

Per run, as the six-column burst fit reads it (coefficients over c0), turning at four times the leak's rate with the
run's clock:
- the conj(t)^3 term, size e^(j (angle + 4a)), a the run's --leak-lattice axis angle: size = eta / 3 |b + 1.5 b5 m4|
  where the PA compresses (89_433, 89_915), the fleet's floor elsewhere (data/swing_kap_table.json);
- the breathing of the compression curve, beta1 |s|^2 s + beta2 |s|^4 s: the t|t|^2 and t|t|^4 columns swing at the
  measured ratios times the conj(t)^3 term (HW_SWING_BREATH), at every gain-89 config and 77_915.
Each is solved at the first burst from small probes, read through the receive filter. Where the gain-step route stays
(89_915, 89_2400) one joint solve also sets the route's data gain step and its two tap swings, so that the data's gain
line against the preamble (july_fleet_blocks pamod) and the taps over the main tap (measure_pa_mod_cubic) read the
route's measured values: those hold the term's and the breathing's projections on real captures. Read back on noise-free runs without phase noise, every 8th burst aligned at
its clock: the line of each column at four times the leak's rate is its target (vector error within 2 % for the
breathing, 0.5 % for conj(t)^3).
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
import synth_dataset as sd  # noqa: E402

RADIO = "30BF796"
TABLE_MD5 = "31bc4dea2617429b7a59a4201130ab79"      # md5 of the LF bytes (git's); CRLF checkouts are read as LF
NEW = ("hw_swing_re", "hw_swing_im", "hw_swing_kap0_re", "hw_swing_kap0_im")
NEW_BREATH = ("hw_breath3_re", "hw_breath3_im", "hw_breath5_re", "hw_breath5_im", "hw_breath_beta3_re",
              "hw_breath_beta3_im", "hw_breath_beta5_re", "hw_breath_beta5_im")
NEW_ROUTE = ("hw_route_step_re", "hw_route_step_im", "hw_route_tap_m1_re", "hw_route_tap_m1_im", "hw_route_tap_p1_re",
             "hw_route_tap_p1_im")


def _prof(cfg, hs=True, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return sd.profile_from_log(RADIO, cfg, leak_lattice=True, hw_frame=True, hw_swing=hs, **kw, match_captures=False)


def test_table_md5():
    b = (G / "data" / "swing_kap_table.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.md5(b).hexdigest() == TABLE_MD5


def test_stops():
    with pytest.raises(SystemExit):
        with contextlib.redirect_stdout(io.StringIO()):
            sd.profile_from_log(RADIO, "89_433", leak_lattice=True, hw_swing=True, match_captures=False)
    with pytest.raises(SystemExit):
        with contextlib.redirect_stdout(io.StringIO()):
            sd.profile_from_log(RADIO, "89_433", hw_frame=True, hw_swing=True, match_captures=False)
    for kw in ({"pa_mod_full": True}, {"pa_mod_shaped": True}, {"static_swing": True}):
        with pytest.raises(SystemExit):
            _prof("89_433", **kw)


def test_profile_entry():
    f = json.loads((G / "data" / "swing_kap_table.json").read_text())["fleet"]
    for cfg in sd.LEAK_LATTICE_CONFIGS:
        prof = _prof(cfg)[0]
        hs = prof["hw_swing"]
        assert hs["angle"] == pytest.approx(np.deg2rad(f[cfg]["angle_deg"]), abs=1e-15)
        assert hs["no_route"] == (cfg == "89_433")
        assert hs["wave"] == (prof.get("iq_path_cubic") or {"c3": [1.0, 0.0], "c3_env": [0.0, 0.0],
                                                             "s5": [0.0, 0.0], "s5_env": [0.0, 0.0]})
        if cfg in ("89_433", "89_915"):
            assert hs["eta"] == sd.HW_SWING_ETA[cfg] and "size" not in hs
        else:
            assert hs["size"] == pytest.approx(10 ** (f[cfg]["median_db"] / 20)) and "eta" not in hs
        if cfg == "77_433":
            assert hs["breath"] is None
        else:
            assert hs["breath"] == [[r, pytest.approx(np.deg2rad(a))] for r, a in sd.HW_SWING_BREATH[cfg]]


@pytest.mark.parametrize("cfg,kw", [(c, {}) for c in sd.LEAK_LATTICE_CONFIGS] + [("89_433", {"pa_quintic": True})])
def test_truth_identity(cfg, kw):
    """The conj(t)^3 target = size e^(j (angle + P + q0)), P the run's drawn clock (= leak_clock_rad); the breathing's
    targets = the measured ratios times it. With --pa-quintic the size takes the run's quintic."""
    prof, var = _prof(cfg, **kw)
    if kw:
        assert prof.get("pa_b5_re", 0.0) != 0.0
    hs, q0 = prof["hw_swing"], prof["leak_lattice"]["q0_rad"]
    for s in range(3):
        tx, _, p = sd.synth_run(prof, var, np.random.default_rng(s), {}, 1)
        t = complex(p["hw_swing_re"], p["hw_swing_im"])
        assert abs(np.angle(t * np.exp(-1j * (hs["angle"] + p["leak_clock_rad"] + q0)))) < 1e-12
        if "eta" in hs:
            m4 = np.mean(np.abs(tx[sd.DATA_START:sd.DATA_END]) ** 4)
            b, b5 = complex(p["pa_b_re"], p["pa_b_im"]), complex(prof.get("pa_b5_re", 0.0), prof.get("pa_b5_im", 0.0))
            # m4 of the generator's own burst differs from the stored tx's by a few 1e-4 (rel 5e-5 in the size)
            assert abs(t) == pytest.approx(hs["eta"] / 3 * abs(b + 1.5 * b5 * m4), rel=1e-3)
        else:
            assert abs(t) == pytest.approx(hs["size"], rel=1e-12)
        if hs["breath"] is not None:
            for (r, a), k in zip(hs["breath"], ("hw_breath3", "hw_breath5")):
                assert abs(complex(p[k + "_re"], p[k + "_im"]) - r * np.exp(1j * a) * t) < 1e-15


@pytest.mark.parametrize("cfg", sd.LEAK_LATTICE_CONFIGS)
def test_other_draws_and_iq_unchanged(cfg):
    """The flag draws nothing: the transmitted IQ and every drawn truth field are as without it. The leak's own
    fields follow the drawn clock (as with --hw-image); the fitted I/Q-path block's fields go."""
    on, v_on = _prof(cfg)
    off, v_off = _prof(cfg, hs=False)
    may_move = {"lo_leak_dbc", "leak_phase_rad", "leak_clock_rad", "leak_axis_rad", "leak_carrier_rad"}
    for s in range(2):
        tx1, _, p1 = sd.synth_run(on, v_on, np.random.default_rng(s), {}, 2)
        tx0, _, p0 = sd.synth_run(off, v_off, np.random.default_rng(s), {}, 2)
        assert np.array_equal(tx0, tx1)
        new = set(NEW) | (set(NEW_BREATH) if cfg != "77_433" else set()) | (set(NEW_ROUTE) if cfg in ("89_915", "89_2400")
                                                                             else set())
        assert set(p1) - set(p0) == new
        assert {k for k in set(p0) - set(p1)} <= {k for k in p0 if k.startswith("iq_path_")}
        assert all(np.array_equal(p0[k], p1[k]) for k in set(p0) & set(p1) - may_move)


def _lines(cfg, n=480, stride=8):
    """Noise-free run without phase noise: per read burst (every stride-th, aligned at its clock, CFO off) the six-column
    fit's t|t|^2, t|t|^4 and conj(t)^3 coefficients over c0; their lines at four times the leak's rate."""
    prof, var = _prof(cfg, no_rx_dc=True, rx_spur=False)
    prof["snr_db"] = 300.0
    var["snr_db"] = {"kind": "fixed"}
    prof["pn_curve"] = [(f, -300.0) for f, _ in prof["pn_curve"]]
    prof["pn_far_db"] = None
    tx, rx, p = sd.synth_run(prof, var, np.random.default_rng(11), {}, n)
    cfo = p["ref_ppm"] * 1e-6 * prof["fc_hz"]
    adv = -p["clock_mismatch_ppm"] * 1e-6 * sd.BURST_SPACING
    bs = np.arange(0, n, stride)
    cs = []
    for j in bs:
        tot = p["cp0_samp"] + adv * j
        frac = (tot + 0.5) % 1.0 - 0.5
        idx = j * sd.BURST_SPACING + int(round(tot - frac)) + np.arange(sd.BURST_LEN)
        y = rx[idx].astype(complex) * np.exp(-2j * np.pi * cfo * (idx - tot) / sd.FS)
        y = sd.add_symbol_clock_phase(y, -frac, method="fir", N_taps=25)
        c = sd._burst_fit_cols6(np.array([y]), tx)[:, 0]
        cs.append(c[[1, 2, 5]] / c[0])
    w = 4 * 2 * np.pi * prof["lo_leak_offset_hz"] * sd.BURST_SPACING / sd.FS
    E = np.stack([np.exp(1j * w * bs), np.exp(-1j * w * bs), np.ones(len(bs))], 1)
    return np.linalg.lstsq(E, np.array(cs), rcond=None)[0][0], p


@pytest.mark.parametrize("cfg", ["89_433", "89_915", "77_433"])
def test_reads_its_targets(cfg):
    """89_433: the block's waveform with its counter-turning pair, no route, breathing; 89_915: pure conj(s)^3, the
    gain-step route's own share, breathing; 77_433: the floor alone."""
    line, p = _lines(cfg)
    want = [complex(p.get(k + "_re", 0.0), p.get(k + "_im", 0.0)) for k in ("hw_breath3", "hw_breath5", "hw_swing")]
    # vector error |read / target - 1|: the breathing within 0.02 (reads 0.003-0.007), conj(t)^3 within 0.005 (reads
    # 0.0002-0.0035; solving the burst-0 value in place of the line misses by 0.008 at 89_433)
    for got, tg, tol in zip(line, want, (0.02, 0.02, 0.005)):
        if tg == 0:
            continue
        assert abs(got / tg - 1) < tol


def _route_lines(cfg, pn, stride, n=480):
    """Noise-free run (phase noise on or off), every stride-th burst aligned at its clock, CFO off. The data's gain as
    july_fleet_blocks pamod reads it (phase set on the preamble, against the first read burst, over the run mean) and the
    taps -1, +1 over the main tap of measure_pa_mod_cubic's Hammerstein fit; their lines at four times the leak's rate
    over the route's measured gain line and tap swings (amp r_0, c_d r_0)."""
    prof, var = _prof(cfg, no_rx_dc=True, rx_spur=False)
    prof["snr_db"] = 300.0
    var["snr_db"] = {"kind": "fixed"}
    if not pn:
        prof["pn_curve"] = [(f, -300.0) for f, _ in prof["pn_curve"]]
        prof["pn_far_db"] = None
    tx, rx, p = sd.synth_run(prof, var, np.random.default_rng(11), {}, n)
    cfo = p["ref_ppm"] * 1e-6 * prof["fc_hz"]
    adv = -p["clock_mismatch_ppm"] * 1e-6 * sd.BURST_SPACING
    bs = np.arange(0, n, stride)
    ys = []
    for j in bs:
        tot = p["cp0_samp"] + adv * j
        frac = (tot + 0.5) % 1.0 - 0.5
        idx = j * sd.BURST_SPACING + int(round(tot - frac)) + np.arange(sd.BURST_LEN)
        y = rx[idx].astype(complex) * np.exp(-2j * np.pi * cfo * (idx - tot) / sd.FS)
        ys.append(sd.add_symbol_clock_phase(y, -frac, method="fir", N_taps=25))
    ds, ps = slice(sd.DATA_START, sd.DATA_END), slice(0, sd.DATA_START)
    g = np.array([np.vdot(ys[0][ds], y[ds]) / np.vdot(ys[0][ds], ys[0][ds]) * np.exp(-1j * np.angle(np.vdot(ys[0][ps], y[ps])))
                  for y in ys])
    g = g / g.mean()
    u = tx[:sd.BURST_LEN].astype(complex)
    u = u / np.sqrt(np.mean(np.abs(u[ds]) ** 2))
    rip = np.array([complex(a, b) for a, b in prof["ripple_fir"]]) if prof.get("ripple_fir") else None
    hc = [sd._shift_lin(c, -d * sd.SPS) for c in (u, u * np.abs(u) ** 2) for d in (-1, 0, 1)]
    if rip is not None:
        hc = [np.convolve(c, rip, mode="same") for c in hc]
    sl = slice(sd.DATA_START + 50, sd.DATA_END - 50)
    H = np.stack(hc, 1)[sl]
    h = np.array([np.linalg.lstsq(H, y[sl], rcond=None)[0] for y in ys])
    w = 4 * 2 * np.pi * prof["lo_leak_offset_hz"] * sd.BURST_SPACING / sd.FS
    E = np.stack([np.exp(1j * w * bs), np.exp(-1j * w * bs), np.ones(len(bs))], 1)
    lines = np.linalg.lstsq(E, np.stack([g - 1, h[:, 0] / h[:, 1], h[:, 2] / h[:, 1]], 1), rcond=None)[0][0]
    r0 = np.exp(1j * p["pa_mod_phase_rad"])
    sw = dict(zip(prof["pa_mod"]["tap_swing_lags"], prof["pa_mod"]["tap_swing"]))
    return lines / np.array([prof["pa_mod"]["amp"] * r0, complex(*sw[-1]) * r0, complex(*sw[1]) * r0])


@pytest.mark.parametrize("cfg", ["89_915", "89_2400"])
def test_route_reads_its_measured_values(cfg):
    """Where the route stays, its gain line and tap swings read the measured ones with the term and the breathing in
    place (vector error within 3 %; reads 0.3-0.7 % at 89_915; without the joint solve the gain line reads 2.2 and the
    taps 1.6). At 89_2400 the measured tap swings are 15 times smaller (2e-4), and this read, after the receive filter
    where the solve reads them before it as measure_pa_mod_cubic does, misses them by about 1.4e-5: 10 % there."""
    r = _route_lines(cfg, pn=False, stride=8)
    tol = np.array([0.03, 0.03, 0.03]) if cfg == "89_915" else np.array([0.03, 0.10, 0.10])
    assert np.all(np.abs(r - 1) < tol), r


def test_route_gain_line_with_phase_noise():
    """With the phase noise on, every burst read: the gain line, the reading the histogram's centres follow, is still
    the measured one (vector error within 5 %; reads 0.1 % at +1.4 deg)."""
    r = _route_lines("89_915", pn=True, stride=1)
    assert abs(r[0] - 1) < 0.05, r


def test_cli_flag_reaches_the_profile(tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        sd.main(["--no-match-captures", "--radio", RADIO, "--config", "89_915", "--runs", "1", "--bursts", "2", "--leak-lattice",
                 "--hw-frame", "--hw-swing", "--out", str(tmp_path)])
    d = json.loads((tmp_path / RADIO / "89_915" / "profile.json").read_text())
    assert "hw_swing" in d["profile"]
    (t,) = json.loads((tmp_path / RADIO / "89_915" / "ground_truth.json").read_text())
    assert set(NEW) | set(NEW_BREATH) <= set(t)
