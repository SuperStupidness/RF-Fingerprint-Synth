"""Tests of --inburst-leak, 2026-12-09: the leak under the burst from data/inburst_dc_table.json (version 3).

Target per run, as the burst fit over the data portion reads it (the constant column over c0 times |c0|, in units of
the data rms as the tables hold it; six columns at gain 89, four at gain 77): (K + slope z) e^(j a) + scatter, z and a the run's --leak-lattice draw. The term is a DC over INBURST_GATE
turning with the leak, its size solved at the first burst so the turning part of the column reads the target: the
column less that of the same burst without the leak, whose carrier-fixed part does not turn (15, step 4, 2026-12-09). The term's own stream (tag 8) keeps every other draw; the
transmitted IQ, the other truth fields, and the receive filter's input outside the gates are unchanged.
"""
import contextlib
import copy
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
CFGS = sd.LEAK_LATTICE_CONFIGS
TABLE_MD5 = "37389775e94168b4988377bb9928cf9d"      # md5 of the LF bytes (git's); CRLF checkouts are read as LF
NEW = ("inburst_dc_re", "inburst_dc_im", "inburst_dc_delta_re", "inburst_dc_delta_im", "inburst_dc_scatter_re",
       "inburst_dc_scatter_im", "inburst_dc_fixed_re", "inburst_dc_fixed_im")


def _prof(cfg, ib=True, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return sd.profile_from_log(RADIO, cfg, leak_lattice=True, inburst_leak=ib, **kw, match_captures=False)


def _target(prof, p):
    ib = prof["inburst_leak"]
    z = complex(p["leak_axis_re"], p["leak_axis_im"])
    return ((complex(*ib["K"]) + complex(*ib["slope"]) * z) * np.exp(1j * p["leak_axis_rad"])
            + complex(p["inburst_dc_scatter_re"], p["inburst_dc_scatter_im"]))


def test_table_md5():
    b = (G / "data" / "inburst_dc_table.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.md5(b).hexdigest() == TABLE_MD5


def test_needs_leak_lattice():
    with pytest.raises(SystemExit):
        with contextlib.redirect_stdout(io.StringIO()):
            sd.profile_from_log(RADIO, "89_433", inburst_leak=True, match_captures=False)


def test_profile_entry():
    d = json.loads((G / "data" / "inburst_dc_table.json").read_text())
    for cfg in CFGS:
        ib = _prof(cfg)[0]["inburst_leak"]
        r, s = d["configs"][cfg][RADIO], d["slope"][cfg]
        assert ib["K"] == [1e-3 * r["re"], 1e-3 * r["im"]] and ib["slope"] == [s["re"], s["im"]]
        assert ib["sd"] == 1e-3 * r["sd_excess"] and ib["six"] == cfg.startswith("89")


@pytest.mark.parametrize("cfg", CFGS)
def test_truth_identity(cfg):
    prof, var = _prof(cfg)
    for s in range(3):
        _, _, p = sd.synth_run(prof, var, np.random.default_rng(s), {}, 2)
        assert abs(_target(prof, p) - complex(p["inburst_dc_re"], p["inburst_dc_im"])) < 1e-12


@pytest.mark.parametrize("six", [True, False])
def test_solve_reads_the_target(six):
    """_inburst_delta on a synthetic burst (gain 0.9, so |c0| is not 1) with a carrier-fixed constant and a leak: after
    adding delta x the unit term, the fit's constant less that of the burst without the leak, over c0 times |c0|, reads
    the target."""
    rng = np.random.default_rng(1)
    t = (rng.standard_normal(sd.BURST_LEN) + 1j * rng.standard_normal(sd.BURST_LEN)) / np.sqrt(2)
    bnl = 0.9 * t * (1 - 0.1 * np.abs(t) ** 2) + 0.03 * np.conj(t) + 1.1e-3 * np.exp(1j * 2.3)
    b = bnl + 2e-3 * np.exp(1j * 0.7)
    u = sd._inburst_gate() * np.exp(1j * 1e-4 * np.arange(sd.BURST_LEN))
    tgt = 4e-4 * np.exp(-1j * 1.1)
    s0 = sd._burst_fit_c0_dc(np.array([bnl]), t, six)[1][0]
    d = sd._inburst_delta(b, u, t, tgt, six, s0)
    c0, c = sd._burst_fit_c0_dc(np.array([b + d * u]), t, six)
    assert abs((c[0] - s0) / c0[0] * abs(c0[0]) - tgt) < 1e-12
    assert abs((c[0] - s0) / c0[0] - tgt) > 1e-5           # the tables' units, not the constant over c0
    assert abs(c[0] / c0[0] * abs(c0[0]) - tgt) > 1e-4     # the carrier-fixed part is not in the target


def _capture(prof, var, monkeypatch, seed=0):
    """synth_run of one burst, keeping _inburst_delta's arguments and result."""
    seen, real = {}, sd._inburst_delta

    def grab(b, u, t, target, six, s0):
        d = real(b, u, t, target, six, s0)
        seen.update(b=b.copy(), u=u, t=t, six=six, s0=s0, d=d)
        return d

    monkeypatch.setattr(sd, "_inburst_delta", grab)
    _, _, p = sd.synth_run(prof, var, np.random.default_rng(seed), {}, 1)
    monkeypatch.setattr(sd, "_inburst_delta", real)
    return seen, p


@pytest.mark.parametrize("cfg", ["89_433", "89_915", "77_433"])
def test_fixed_part_is_the_burst_without_the_leak(cfg, monkeypatch):
    """The carrier-fixed part the solve takes off is the constant column of the first burst with the leak off (its
    tone and PA cross terms), through the same steps (at 89_915 the data gain step), and is not negligible."""
    prof, var = _prof(cfg)
    on, _ = _capture(prof, var, monkeypatch)
    q = copy.deepcopy(prof)
    q["leak_lattice"]["centre"] = [[1e-30, 0.0] for _ in q["leak_lattice"]["centre"]]
    q["leak_lattice"]["sd"] = [[0.0, 0.0] for _ in q["leak_lattice"]["sd"]]
    off, _ = _capture(q, var, monkeypatch)
    c0, c = sd._burst_fit_c0_dc(np.array([off["b"]]), off["t"], off["six"])
    assert abs(on["s0"] - c[0]) < 1e-9 * abs(on["s0"])
    assert abs(on["s0"] / c0[0]) > 1e-4


@pytest.mark.parametrize("cfg", CFGS)
def test_first_burst_reads_target_plus_fixed(cfg, monkeypatch):
    """Truth: the first burst's constant over c0 times |c0|, term added, is inburst_dc + inburst_dc_fixed."""
    prof, var = _prof(cfg)
    s, p = _capture(prof, var, monkeypatch)
    c0, c = sd._burst_fit_c0_dc(np.array([s["b"] + s["d"] * s["u"]]), s["t"], s["six"])
    want = complex(p["inburst_dc_re"], p["inburst_dc_im"]) + complex(p["inburst_dc_fixed_re"], p["inburst_dc_fixed_im"])
    assert abs(c[0] / c0[0] * abs(c0[0]) - want) < 1e-12


def test_gate():
    """The whole non-zero burst: constant over [EDGE, DATA_END), raised-cosine edges over the first EDGE samples and
    over [DATA_END, DATA_END + EDGE), zero after; it ends 110 samples before the null-tail window (DATA_END + 150)."""
    g, e = sd._inburst_gate(), sd.INBURST_EDGE
    assert g[e:sd.DATA_END].min() == 1 and g[sd.DATA_END + e:].max() == 0
    assert np.all(np.diff(g[:e]) > 0) and np.all(np.diff(g[sd.DATA_END:sd.DATA_END + e]) < 0)
    assert 0 < g[0] < 0.01 and 0 < g[sd.DATA_END + e - 1] < 0.01
    assert sd.DATA_END + 150 - sd.INBURST_GATE[1] == 110


@pytest.mark.parametrize("cfg", CFGS)
def test_other_draws_and_iq_unchanged(cfg):
    on, v_on = _prof(cfg)
    off, v_off = _prof(cfg, ib=False)
    for s in range(2):
        tx1, _, p1 = sd.synth_run(on, v_on, np.random.default_rng(s), {}, 2)
        tx0, _, p0 = sd.synth_run(off, v_off, np.random.default_rng(s), {}, 2)
        assert np.array_equal(tx0, tx1)
        assert set(p1) - set(p0) == set(NEW)
        assert all(np.array_equal(p0[k], p1[k]) for k in p0)


@pytest.mark.parametrize("cfg", ["89_433", "77_915"])
def test_filter_input_unchanged_outside_the_gates(cfg, monkeypatch):
    """J5a: the receive filter's input is bit-equal outside the gates (tail windows and gaps), widened by 20 samples
    for the clock FIR and the clock's shift of the burst."""
    seen = []
    real = sd.add_decimation_filter

    def grab(x, fs, fir=None):
        seen.append(x.copy())
        return real(x, fs, fir=fir)

    monkeypatch.setattr(sd, "add_decimation_filter", grab)
    for ib in (False, True):
        prof, var = _prof(cfg, ib=ib, no_rx_dc=True)
        sd.synth_run(prof, var, np.random.default_rng(7), {}, 3)
    x0, x1 = seen[0], seen[-1]
    a, b = sd.INBURST_GATE
    outside = np.ones(x0.size, bool)
    for j in range(3):
        outside[max(0, j * sd.BURST_SPACING + a - 20):j * sd.BURST_SPACING + b + 20] = False
    assert np.array_equal(x0[outside], x1[outside])
    assert not np.array_equal(x0, x1)


def test_scatter_spread():
    prof, var = _prof("77_433")
    sc = np.array([[p["inburst_dc_scatter_re"], p["inburst_dc_scatter_im"]]
                   for p in (sd.synth_run(prof, var, np.random.default_rng(s), {}, 1)[2] for s in range(300))])
    n, sd_ = sc.size, prof["inburst_leak"]["sd"]
    assert abs(np.sqrt(np.mean(sc ** 2)) / sd_ - 1) < 3 * np.sqrt(1 / (2 * n))


def test_term_survives_the_receiver():
    """End to end with noise: received burst 0 with the flag minus without (the same noise) is the gated term,
    delta over the gate, through the receive filter (unit DC gain): its mean over the data portion, CFO taken off,
    is delta times the gate's mean there, within 1 %."""
    rx = {}
    for ib in (False, True):
        prof, var = _prof("89_915", ib=ib, no_rx_dc=True)
        tx, rx[ib], p = sd.synth_run(prof, var, np.random.default_rng(2), {}, 1)
    n = np.arange(sd.BURST_LEN)
    cfo = p["ref_ppm"] * 1e-6 * prof["fc_hz"]
    d = (rx[True][:sd.BURST_LEN].astype(complex) - rx[False][:sd.BURST_LEN]) * np.exp(
        -1j * (p["phi0_rad"] + 2 * np.pi * cfo * n / sd.FS))
    delta = complex(p["inburst_dc_delta_re"], p["inburst_dc_delta_im"])
    want = delta * sd._inburst_gate()[sd.DATA_START:sd.DATA_END].mean()
    assert abs(d[sd.DATA_START:sd.DATA_END].mean() - want) < 0.01 * abs(want)


def test_cli_flag_reaches_the_profile(tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        sd.main(["--no-match-captures", "--radio", RADIO, "--config", "89_433", "--runs", "1", "--bursts", "2", "--leak-lattice",
                 "--inburst-leak", "--out", str(tmp_path)])
    d = json.loads((tmp_path / RADIO / "89_433" / "profile.json").read_text())
    assert "inburst_leak" in d["profile"]
    (t,) = json.loads((tmp_path / RADIO / "89_433" / "ground_truth.json").read_text())
    assert set(NEW) <= set(t)
