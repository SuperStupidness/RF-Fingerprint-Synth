"""Tests of --hw-frame, 2026-12-09: one clock for the terms fixed in the transmitter's I/Q frame.

uhd_tx_shift_hz: f_d = the DUC's shift, the remainder requested - actual TX LO of UHD's fractional-N tuning (reference
80 MHz, modulus 8388593, fraction truncated up to UHD 4.9) on the DUC's 32-bit frequency word at the 40 MHz tick,
checked against exact rational arithmetic. With the flag the leak turns at -f_d (read
from the null tail of a noise-free run), the gain-89 swing at -4 f_d, the swing starts at swing_phase - 8 pi f_d tau,
and with --leak-lattice the gain-77 clock is the table's median - 8 pi f_d tau. The flag keeps every other draw of the
run. The flag off is the regression cases (test_regression.py), unchanged.
"""
import contextlib
import io
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
import synth_dataset as sd  # noqa: E402

RADIO = "30BF796"
G89 = ("89_433", "89_915", "89_2400")


def _prof(cfg, radio=RADIO, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return sd.profile_from_log(radio, cfg, **kw, match_captures=False)


def _exact_shift(fc_hz, rounding, tick=None):
    """f_d by exact rational arithmetic on the same recipe (divider 2..128 putting the VCO in 6-12 GHz), then, with a
    tick, the DUC word lround(f / tick 2^32) (half away from zero)."""
    fc = Fraction(fc_hz)
    div = next(2 << i for i in range(7) if 6 * 10 ** 9 <= fc * (2 << i) <= 12 * 10 ** 9)
    r = fc * div / 80_000_000
    nint = r.numerator // r.denominator
    x = (r - nint) * 8388593
    nfrac = x.numerator // x.denominator if rounding == "truncate" else (x + Fraction(1, 2)).__floor__()
    rem = fc - Fraction(80_000_000) * (nint + Fraction(nfrac, 8388593)) / div
    if tick is None:
        return float(rem)
    w = rem / Fraction(tick) * 2 ** 32
    word = (abs(w) + Fraction(1, 2)).__floor__() * (1 if w >= 0 else -1)
    return float(Fraction(word) * Fraction(tick) / 2 ** 32)


@pytest.mark.parametrize("fc", [433.92e6, 915e6, 2450e6, 1.0e9, 5.8e9])
@pytest.mark.parametrize("rounding", ["truncate", "round"])
@pytest.mark.parametrize("tick", [None, 40e6, 20e6])
def test_shift_against_exact_arithmetic(fc, rounding, tick):
    """The remainder alone carries double rounding (fc - LO at 4e8 Hz: about 1e-7 Hz, as in UHD's own doubles); the
    DUC word lands on its exact grid value."""
    tol = 1e-6 if tick is None else 1e-12
    assert sd.uhd_tx_shift_hz(fc, rounding, tick) == pytest.approx(_exact_shift(fc, rounding, tick), abs=tol)


def test_duc_words():
    """The DUC words at the 40 MHz tick: 58, 64 and 128 steps of 40e6 / 2^32 Hz."""
    step = 40e6 / 2 ** 32
    for fc, word in ((433.92e6, 58), (915e6, 64), (2450e6, 128)):
        assert sd.uhd_tx_shift_hz(fc) == pytest.approx(word * step, abs=1e-12)


def test_shift_against_the_measured_leak_offsets():
    """The real leak offsets (lo_leakage.json) are -f_d of the truncating recipe at the 40 MHz tick, within 0.04 %:
    guards the recipe, the band's divider and the tick, not a fit."""
    for cfg in ("77_433", "77_915", "77_2400"):
        p, _ = _prof(cfg)
        assert p["lo_leak_offset_hz"] == pytest.approx(-sd.uhd_tx_shift_hz(p["fc_hz"]), rel=5e-4)


def test_profile_entry():
    for cfg in G89 + ("77_433", "77_2400"):
        off, _ = _prof(cfg)
        on, var = _prof(cfg, hw_frame=True)
        hw = on["hw_frame"]
        pm = sd._pa_mod_params(cfg)
        assert "hw_frame" not in off
        assert hw["f_d_hz"] == sd.uhd_tx_shift_hz(off["fc_hz"])
        assert on["lo_leak_offset_hz"] == -hw["f_d_hz"]
        assert hw["swing_phase_rad"] == pm["phase_rad"]
        assert hw["tau_sd_s"] * 8 * np.pi * hw["f_d_hz"] == pytest.approx(pm["phase_sd_rad"], rel=1e-12)
        if cfg.startswith("89"):
            assert on["pa_mod"]["freq_hz"] == -4 * hw["f_d_hz"]
        assert {k: v for k, v in on.items() if k not in ("hw_frame", "lo_leak_offset_hz", "pa_mod")} == \
            {k: v for k, v in off.items() if k not in ("lo_leak_offset_hz", "pa_mod")}


def test_stops_with_old_leakage():
    with pytest.raises(SystemExit):
        _prof("89_433", hw_frame=True, old_leakage=True)


@pytest.mark.parametrize("cfg", G89)
def test_swing_start_from_tau(cfg):
    prof, var = _prof(cfg, hw_frame=True)
    hw = prof["hw_frame"]
    taus = []
    for s in range(6):
        _, _, p = sd.synth_run(prof, var, np.random.default_rng(s), {}, 1)
        assert p["pa_mod_phase_rad"] == pytest.approx(
            hw["swing_phase_rad"] - 8 * np.pi * hw["f_d_hz"] * p["hw_tau_s"], abs=1e-12)
        taus.append(p["hw_tau_s"])
    assert len(set(taus)) == 6


def test_uniform_tau():
    prof, var = _prof("89_915", hw_frame=True, random_pa_mod_phase=True)
    f = prof["hw_frame"]["f_d_hz"]
    taus = [sd.synth_run(prof, var, np.random.default_rng(s), {}, 1)[2]["hw_tau_s"] for s in range(20)]
    assert all(0.0 <= t < 1.0 / f for t in taus)


@pytest.mark.parametrize("cfg", G89 + ("77_915",))
def test_other_draws_unchanged(cfg):
    off, var_off = _prof(cfg)
    on, var_on = _prof(cfg, hw_frame=True)
    for s in range(3):
        tx0, _, p0 = sd.synth_run(off, var_off, np.random.default_rng(s), {}, 2)
        tx1, _, p1 = sd.synth_run(on, var_on, np.random.default_rng(s), {}, 2)
        assert np.array_equal(tx0, tx1)
        assert set(p1) - set(p0) == {"hw_tau_s"}
        moved = {k for k in p0 if not np.array_equal(p0[k], p1[k])}
        assert moved <= {"pa_mod_phase_rad", "iq_path_c3_re", "iq_path_c3_im"}


@pytest.mark.parametrize("cfg", ["77_433", "77_915"])
def test_gain77_clock_from_tau(cfg):
    prof, var = _prof(cfg, hw_frame=True, leak_lattice=True)
    f, c0 = prof["hw_frame"]["f_d_hz"], prof["leak_lattice"]["clock"][0]
    for s in range(4):
        _, _, p = sd.synth_run(prof, var, np.random.default_rng(s), {}, 1)
        assert p["leak_clock_rad"] == pytest.approx(c0 - 8 * np.pi * f * p["hw_tau_s"], abs=1e-12)


def test_gain89_clock_follows_the_swing():
    prof, var = _prof("89_915", hw_frame=True, leak_lattice=True)
    h = prof["leak_lattice"]["swing_h_rad"]
    for s in range(4):
        _, _, p = sd.synth_run(prof, var, np.random.default_rng(s), {}, 1)
        d = np.angle(np.exp(1j * (p["leak_clock_rad"] - p["pa_mod_phase_rad"] - h)))
        assert abs(np.degrees(d)) < 10


@pytest.mark.parametrize("hw", [False, True])
def test_leak_turns_at_minus_f_d(hw):
    """A noise-free 77_433 run (no receiver DC, no receiver spur): the null tail's mean, with the run's CFO taken
    off at transmit time (burst j sits tot_j = cp0 + advance j samples late, as synth_run places it), turns burst to
    burst at lo_leak_offset_hz, which the flag sets to -f_d."""
    prof, var = _prof("77_433", hw_frame=hw, no_rx_dc=True, rx_spur=False)
    prof["snr_db"] = 150.0
    var["snr_db"] = {"kind": "fixed"}
    n = 40
    _, rx, p = sd.synth_run(prof, var, np.random.default_rng(3), {}, n)
    cfo = p["ref_ppm"] * 1e-6 * prof["fc_hz"]
    advance = -p["clock_mismatch_ppm"] * 1e-6 * sd.BURST_SPACING
    tail = np.arange(sd.DATA_END + 150, sd.BURST_LEN - 50)
    ph = []
    for j in range(n):
        idx = j * sd.BURST_SPACING + tail
        tot = p["cp0_samp"] + advance * j
        ph.append(np.angle(np.mean(rx[idx] * np.exp(-2j * np.pi * cfo * (idx - tot) / sd.FS))))
    f_hat = np.polyfit(np.arange(n), np.unwrap(ph), 1)[0] * sd.FS / (2 * np.pi * sd.BURST_SPACING)
    want = -prof["hw_frame"]["f_d_hz"] if hw else prof["lo_leak_offset_hz"]
    assert f_hat == pytest.approx(want, abs=2e-4)


def test_cli_flag_reaches_the_profile(tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        sd.main(["--no-match-captures", "--radio", RADIO, "--config", "89_433", "--runs", "1", "--bursts", "2", "--hw-frame",
                 "--out", str(tmp_path)])
    d = json.loads((tmp_path / RADIO / "89_433" / "profile.json").read_text())
    assert "hw_frame" in d["profile"]
    (t,) = json.loads((tmp_path / RADIO / "89_433" / "ground_truth.json").read_text())
    assert "hw_tau_s" in t
