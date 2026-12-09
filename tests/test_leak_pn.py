"""Tests of --leak-pn, 2026-12-09: the leak takes the burst's phase noise, as the LO it is.

The tone in the burst and the null tail, its PA cross terms and the --inburst-leak term take the burst's own phase
(the run's continuous process and the far part); the gap leak takes the continuous process. No new draw: the
transmitted IQ and every truth field are those without the flag. Read back on noise-free runs: the tail leak over the
burst's carrier gain holds its angle through a run (after the leak's own turn), and the leak's phase runs on from the
tail into the gap.
"""
import contextlib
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


def _prof(cfg, pn=True, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return sd.profile_from_log(RADIO, cfg, leak_pn=pn, **kw, match_captures=False)


def _quiet(prof, var):
    prof["snr_db"] = 300.0
    var["snr_db"] = {"kind": "fixed"}


def _derotated(rx, p, prof, j):
    """Burst j of a noise-free run with the run's CFO taken off at transmit time (as synth_run places it), and its
    sample indices; it reaches 200 samples into the gap after the burst."""
    adv = -p["clock_mismatch_ppm"] * 1e-6 * sd.BURST_SPACING
    tot = p["cp0_samp"] + adv * j
    idx = j * sd.BURST_SPACING + int(round(tot - ((tot + 0.5) % 1.0 - 0.5))) + np.arange(sd.BURST_LEN + 200)
    cfo = p["ref_ppm"] * 1e-6 * prof["fc_hz"]
    return rx[idx].astype(complex) * np.exp(-2j * np.pi * cfo * (idx - tot) / sd.FS)


def test_profile_entry_and_stops():
    assert "leak_pn" not in _prof("89_433", pn=False)[0]
    assert _prof("89_433")[0]["leak_pn"] is True
    with pytest.raises(SystemExit):
        _prof("89_433", continuous_pn=False)


@pytest.mark.parametrize("cfg", ["89_433", "77_915", "89_2400"])
def test_no_new_draw(cfg):
    on, v_on = _prof(cfg)
    off, v_off = _prof(cfg, pn=False)
    for s in range(2):
        tx1, rx1, p1 = sd.synth_run(on, v_on, np.random.default_rng(s), {}, 3)
        tx0, rx0, p0 = sd.synth_run(off, v_off, np.random.default_rng(s), {}, 3)
        assert np.array_equal(tx0, tx1) and set(p0) == set(p1)
        assert all(np.array_equal(p0[k], p1[k]) for k in p0)
        assert not np.array_equal(rx0, rx1)


@pytest.mark.parametrize("cfg", ["89_2400", "77_2400"])
def test_leak_holds_its_angle_against_the_carrier(cfg):
    """25 bursts 16 apart (about half a second, the real reading's spacing): the tail mean over the burst fit's c0,
    the leak's own turn taken off, has coherence 0.999 or more with the flag, and less without (the burst's phase
    noise moves c0, the leak without it does not follow)."""
    cohs = {}
    for pn in (False, True):
        prof, var = _prof(cfg, pn=pn, no_rx_dc=True, rx_spur=False)
        _quiet(prof, var)
        tx, rx, p = sd.synth_run(prof, var, np.random.default_rng(3), {}, 400)
        r = []
        for j in range(0, 400, 16):
            y = _derotated(rx, p, prof, j)
            c0 = sd._burst_ls(np.array([y[:sd.BURST_LEN]]), tx)[0, 0]
            tm = y[sd.DATA_END + 150:sd.BURST_LEN - 50].mean()
            r.append(tm / c0 * np.exp(-2j * np.pi * prof["lo_leak_offset_hz"] * j * sd.BURST_SPACING / sd.FS))
        r = np.array(r)
        cohs[pn] = abs(np.mean(r / abs(r)))
    assert cohs[True] >= 0.999 and cohs[False] < cohs[True]


def test_leak_terms_carry_the_burst_phase(monkeypatch):
    """89_2400 with --leak-lattice --inburst-leak, first burst: the leak handed to the PA's cross terms and the
    --inburst-leak term, against the leak's own turn, carry the burst's phase noise with --leak-pn (their angle varies
    along the burst) and are fixed without it. (Read in the burst, where the swing also moves the fit's constant.)"""
    rec = {}
    lt, idl = sd._pa_leak_terms, sd._inburst_delta
    monkeypatch.setattr(sd, "_pa_leak_terms", lambda x, pa, ell: (rec.setdefault("ell", ell.copy()), lt(x, pa, ell))[1])
    monkeypatch.setattr(sd, "_inburst_delta",
                        lambda b, u, t, tg, six, s0: (rec.setdefault("u", u.copy()), idl(b, u, t, tg, six, s0))[1])
    for pn in (False, True):
        rec.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            prof, var = sd.profile_from_log(RADIO, "89_2400", leak_pn=pn, leak_lattice=True, inburst_leak=True, match_captures=False)
        sd.synth_run(prof, var, np.random.default_rng(3), {}, 1)
        law = np.exp(2j * np.pi * prof["lo_leak_offset_hz"] * np.arange(sd.BURST_LEN) / sd.FS)
        g = sd._inburst_gate() > 0
        spread = [np.ptp(np.unwrap(np.angle(rec["ell"] / law))), np.ptp(np.unwrap(np.angle(rec["u"][g] / law[g])))]
        if pn:
            assert min(spread) > 1e-3
        else:
            assert max(spread) < 1e-9


def test_gap_leak_runs_on_from_the_tail(monkeypatch):
    """Noise-free 89_2400, on the receive filter's input (the gap is 25 samples, and after the filter the next
    burst's onset reaches into it): the leak's angle over null-tail samples 6460-6488 (clear of the clock FIR's edge)
    and over the 25 gap samples, the leak's own turn between them taken off, differ by under 1 deg in every burst."""
    seen = []
    real = sd.add_decimation_filter
    monkeypatch.setattr(sd, "add_decimation_filter", lambda x, fs, fir=None: (seen.append(x.copy()), real(x, fs, fir=fir))[1])
    prof, var = _prof("89_2400", no_rx_dc=True, rx_spur=False)
    _quiet(prof, var)
    _, _, p = sd.synth_run(prof, var, np.random.default_rng(5), {}, 30)
    x = seen[0]
    gap = sd.BURST_SPACING - sd.BURST_LEN
    turn = 2 * np.pi * prof["lo_leak_offset_hz"] * (sd.BURST_LEN + gap / 2 - 6474) / sd.FS
    for j in range(0, 29, 4):
        y = _derotated(x, p, prof, j)
        a = np.angle(y[6460:6488].mean())
        b = np.angle(y[sd.BURST_LEN:sd.BURST_LEN + gap].mean())
        assert abs(np.degrees(np.angle(np.exp(1j * (b - a - turn))))) < 1.0


def test_with_inburst_leak():
    """With --inburst-leak the truth is as without --leak-pn (the target does not depend on it)."""
    with contextlib.redirect_stdout(io.StringIO()):
        a = sd.profile_from_log(RADIO, "89_915", leak_lattice=True, inburst_leak=True, leak_pn=True, match_captures=False)
        b = sd.profile_from_log(RADIO, "89_915", leak_lattice=True, inburst_leak=True, match_captures=False)
    pa = sd.synth_run(*a, np.random.default_rng(1), {}, 2)[2]
    pb = sd.synth_run(*b, np.random.default_rng(1), {}, 2)[2]
    for k in ("inburst_dc_re", "inburst_dc_im", "inburst_dc_scatter_re", "inburst_dc_scatter_im"):
        assert pa[k] == pb[k]


def test_cli_flag_reaches_the_profile(tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        sd.main(["--no-match-captures", "--radio", RADIO, "--config", "89_2400", "--runs", "1", "--bursts", "2", "--leak-pn",
                 "--out", str(tmp_path)])
    d = json.loads((tmp_path / RADIO / "89_2400" / "profile.json").read_text())
    assert d["profile"]["leak_pn"] is True
