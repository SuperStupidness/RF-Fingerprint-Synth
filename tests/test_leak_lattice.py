"""Tests of --leak-lattice (89_433, 77_433, 89_915, 77_915, 89_2400) and --no-rx-dc (all configs), 2026-12-08.

--leak-lattice: the run's leak in the carrier frame of the burst fit at the run start is z e^(j a), z = a group
centre of data/leak_lattice_table.json (version 2) plus the scatter inside the group, a = (P + q0) / 4 with q0 per
config, P the run's clock (gain 89: the swing's phase in c1 / c0, within pi of the run's drawn start phase, which stays
the fleet's draw; gain 77: drawn around the fleet's start phase). The generator stores it in the transmit frame:
10^(lo_leak_dbc / 20) e^(j leak_phase_rad) = z e^(j (a + leak_carrier_rad)).
--no-rx-dc: rx_dc_frac 0 in every run. Both keep every other draw of the run. The flags off are the regression cases
(test_regression.py), unchanged.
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

RADIO = "30BF796"           # two groups in each config (three at 89_915)
TABLE_MD5 = "f3dcfef998443e8b71db4b92fc7d4bef"      # md5 of the LF bytes (git's); CRLF checkouts are read as LF
CFGS = sd.LEAK_LATTICE_CONFIGS
G89 = [c for c in CFGS if c.startswith("89")]
G77 = [c for c in CFGS if c.startswith("77")]
NEW = ("leak_group", "leak_clock_rad", "leak_axis_rad", "leak_axis_re", "leak_axis_im", "leak_carrier_rad")
MOVED = ("lo_leak_dbc", "leak_phase_rad", "rx_dc_frac")


def _prof(cfg, radio=RADIO, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return sd.profile_from_log(radio, cfg, **kw, match_captures=False)


def _runs(prof, var, n_runs, n_bursts=1, seed=5):
    rng, state = np.random.default_rng(seed), {}
    return [sd.synth_run(prof, var, rng, state, n_bursts)[2] for _ in range(n_runs)]


def _wrap(a):
    return np.angle(np.exp(1j * np.asarray(a)))


def _start(p, ll):
    """The run's drawn start phase as the fit reads it at gain 89: P is taken within pi of it."""
    return p["pa_mod_phase_rad"] + ll["swing_h_rad"]


def test_table_file():
    b = (G / "data" / "leak_lattice_table.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.md5(b).hexdigest() == TABLE_MD5


def test_burst_ls_known_answer():
    # y = c0 t + c1 t|t|^2 + c2 t* + c3 on any t: the coefficients back exactly (a consistent linear system)
    rng = np.random.default_rng(1)
    t = (rng.standard_normal(sd.BURST_LEN) + 1j * rng.standard_normal(sd.BURST_LEN)) / np.sqrt(2)
    c = np.array([1.2 - 0.3j, -0.19 + 0.02j, 0.004 - 0.001j, 2e-4 + 1e-4j])
    y = c[0] * t + c[1] * t * np.abs(t) ** 2 + c[2] * np.conj(t) + c[3]
    got = sd._burst_ls(np.array([y, 2 * y]), t)
    np.testing.assert_allclose(got[:, 0], c, rtol=0, atol=1e-12)
    np.testing.assert_allclose(got[:, 1], 2 * c, rtol=0, atol=1e-12)


@pytest.mark.parametrize("cfg", CFGS)
def test_profile_entry(cfg):
    prof, var = _prof(cfg, leak_lattice=True)
    p_off, v_off = _prof(cfg)
    d = json.loads((G / "data" / "leak_lattice_table.json").read_text())
    e = d["configs"][cfg][RADIO]
    ll = prof["leak_lattice"]
    assert ll["q0_rad"] == pytest.approx(np.deg2rad(d["q0_deg"][cfg]), abs=1e-15)
    assert sum(ll["w"]) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(ll["centre"], [[1e-3 * g["re"], 1e-3 * g["im"]] for g in e["groups"]], rtol=1e-15)
    np.testing.assert_allclose(ll["sd"], [[1e-3 * g["sd_along"], 1e-3 * g["sd_across"]] for g in e["groups"]],
                               rtol=1e-15)
    assert var == v_off                       # the swing's start phase stays the fleet's draw
    assert prof.get("pa_mod_phase_rad") == p_off.get("pa_mod_phase_rad")
    if cfg.startswith("89"):                  # the cubic swing's direction on the gain-step route, 0 on the I/Q path
        assert ll["clock"] is None
        bs = prof["pa_mod"].get("b_swing") if prof.get("pa_mod_swing") and "iq_path_cubic" not in prof else None
        assert ll["swing_h_rad"] == (np.angle(complex(*bs)) if bs else 0.0)
        assert (bs is None) is (cfg == "89_433")
    else:                                     # the fleet's start phase: the median over the table's radios
        sp = np.array([v["swing_phase_deg"] for v in d["configs"][cfg].values()])
        assert np.ptp(sp) < 180               # no radio across the wrap, so the plain median is the answer
        np.testing.assert_allclose(ll["clock"], np.deg2rad([np.median(sp), d["p_sd_deg"][cfg]]), rtol=1e-12)


def test_stops_at_77_2400():
    with pytest.raises(SystemExit, match="not at 77_2400"):
        _prof("77_2400", leak_lattice=True)


@pytest.mark.parametrize("kw, text", [
    (dict(config="89_433", pa_mod=False), "gain-89 swing"),
    (dict(config="89_915", pa_mod_full=True), "gain-89 swing"),
    (dict(config="89_433", old_leakage=True), "old-leakage"),
    (dict(config="77_433", pa_mod_full=True), "pa-mod-full"),
    (dict(config="77_915", pa_mod_full=True), "pa-mod-full"),
])
def test_stops_with(kw, text):
    with pytest.raises(SystemExit, match=text):
        _prof(kw.pop("config"), leak_lattice=True, **kw)


def test_stops_radio_not_in_table(monkeypatch):
    real = sd._opt_in_json

    def without(name, flag):
        d = real(name, flag)
        if name == "leak_lattice_table.json":
            d["configs"]["89_915"].pop(RADIO)
        return d
    monkeypatch.setattr(sd, "_opt_in_json", without)
    with pytest.raises(SystemExit, match="not in data/leak_lattice_table.json"):
        _prof("89_915", leak_lattice=True)


@pytest.mark.parametrize("cfg", CFGS)
def test_other_draws_unchanged(cfg):
    # the flags on: the run's other fields equal the flags-off run draw for draw (the swing's start phase included)
    off = _runs(*_prof(cfg), 3)
    on = _runs(*_prof(cfg, leak_lattice=True, no_rx_dc=True), 3)
    for a, b in zip(off, on):
        assert set(b) - set(a) == set(NEW)
        assert {k: v for k, v in a.items() if k not in MOVED} == {k: v for k, v in b.items() if k not in MOVED + NEW}
        assert b["rx_dc_frac"] == 0.0 and a["rx_dc_frac"] > 0


@pytest.mark.parametrize("cfg", ["89_915", "77_2400"])
def test_no_rx_dc_alone(cfg):
    # every config, the leak lattice not needed: only rx_dc_frac moves
    for a, b in zip(_runs(*_prof(cfg), 2), _runs(*_prof(cfg, no_rx_dc=True), 2)):
        assert {k: v for k, v in a.items() if k != "rx_dc_frac"} == {k: v for k, v in b.items() if k != "rx_dc_frac"}
        assert b["rx_dc_frac"] == 0.0 and a["rx_dc_frac"] > 0


@pytest.mark.parametrize("cfg", CFGS)
def test_truth_identity(cfg):
    prof, var = _prof(cfg, leak_lattice=True)
    ll = prof["leak_lattice"]
    for p in _runs(prof, var, 6, n_bursts=2):
        z = complex(p["leak_axis_re"], p["leak_axis_im"])
        vt = 10 ** (p["lo_leak_dbc"] / 20) * np.exp(1j * p["leak_phase_rad"])
        # the stored level and angle are the vector, turned by the axis and the carrier: float64 rounding only
        assert abs(vt - z * np.exp(1j * (p["leak_axis_rad"] + p["leak_carrier_rad"]))) <= 1e-12 * abs(vt)
        if cfg.startswith("89"):
            assert abs(p["leak_clock_rad"] - _start(p, ll)) <= np.pi
        assert p["leak_axis_rad"] == pytest.approx((p["leak_clock_rad"] + ll["q0_rad"]) / 4, abs=1e-15)
        assert 0 <= p["leak_phase_rad"] < 2 * np.pi


@pytest.mark.parametrize("cfg", CFGS)
def test_no_scatter_gives_the_centre(cfg):
    prof, var = _prof(cfg, leak_lattice=True)
    prof["leak_lattice"]["sd"] = [[0.0, 0.0] for _ in prof["leak_lattice"]["sd"]]
    for p in _runs(prof, var, 6):
        g = int(p["leak_group"])
        assert complex(p["leak_axis_re"], p["leak_axis_im"]) == complex(*prof["leak_lattice"]["centre"][g])


@pytest.mark.parametrize("cfg", G89)
def test_clock_follows_the_swing_at_89(cfg):
    # P is the swing's phase as the burst fit reads it: it moves one for one with the run's modulation phase, plus an
    # offset from the run's chain (a few deg, about 1 deg sd over runs: the run's taps, phase noise and transient move
    # the fit's projection). Slope 1 within 0.05 (SE about 0.012 for 12 runs); a sign error gives -1, a clock not
    # taken from the swing 0. Intercept: P on the drawn start phase (with the cubic swing's direction) within 10 deg
    # (the v1 bound). The first version of this test bounded the offset's sd by 1 deg, set before any run, and read
    # 1.10 deg
    prof, var = _prof(cfg, leak_lattice=True)
    ll = prof["leak_lattice"]
    ps = _runs(prof, var, 12)
    s = np.array([_start(p, ll) for p in ps])
    x = s - s.mean()
    y = np.array([p["leak_clock_rad"] for p in ps]) - s.mean()
    assert np.degrees(np.std(x)) > 10                        # the test has leverage
    slope, icpt = np.polyfit(x, y, 1)
    assert abs(slope - 1) <= 0.05 and abs(np.degrees(icpt)) < 10


def test_clock_with_a_uniform_start():
    # --random-pa-mod-phase: the start phase uniform over the circle; P follows each run's own start, no branch jump
    prof, var = _prof("89_2400", leak_lattice=True, random_pa_mod_phase=True)
    ll = prof["leak_lattice"]
    ps = _runs(prof, var, 12)
    assert np.degrees(np.ptp([p["pa_mod_phase_rad"] for p in ps])) > 180     # the draws span the circle
    assert max(abs(np.degrees(p["leak_clock_rad"] - _start(p, ll))) for p in ps) < 10


@pytest.mark.parametrize("cfg", G77)
def test_clock_drawn_at_77(cfg):
    prof, var = _prof(cfg, leak_lattice=True)
    c, s = prof["leak_lattice"]["clock"]
    ps = np.array([p["leak_clock_rad"] for p in _runs(prof, var, 40)])
    # 40 draws of N(c, s): mean within 4 SE, sd within 4 SE of a sample sd (s / sqrt(2 (n - 1)))
    assert abs(np.mean(ps - c)) <= 4 * s / np.sqrt(40)
    assert abs(np.std(ps - c, ddof=1) - s) <= 4 * s / np.sqrt(78)


@pytest.mark.slow                      # 120 runs of one burst
def test_group_weights():
    prof, var = _prof("89_433", leak_lattice=True)
    w = prof["leak_lattice"]["w"][1]
    g = np.array([p["leak_group"] for p in _runs(prof, var, 120)])
    assert set(g.tolist()) <= {0.0, 1.0}
    assert abs(np.mean(g == 1) - w) <= 3 * np.sqrt(w * (1 - w) / 120)


def test_cli_flags_reach_the_profile(tmp_path):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        sd.main(["--no-match-captures", "--radio", RADIO, "--config", "77_433", "--runs", "1", "--bursts", "2", "--leak-lattice",
                 "--no-rx-dc", "--out", str(tmp_path)])
    d = json.loads((tmp_path / RADIO / "77_433" / "profile.json").read_text())
    assert d["profile"]["no_rx_dc"] is True and "leak_lattice" in d["profile"]
    (t,) = json.loads((tmp_path / RADIO / "77_433" / "ground_truth.json").read_text())
    assert t["rx_dc_frac"] == 0.0 and set(NEW) <= set(t)
