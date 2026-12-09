"""Tests of --hw-image, 2026-12-09: the IQ image at the modulator, turning at twice the leak's rate.

Target per run, as the burst fit reads it (conj(t) column over c0; six columns at gain 89, four at gain 77):
(re + j im) e^(j 2a) + scatter, a the run's --leak-lattice axis angle from the drawn clock. Built at the modulator as
rho0 conj(burst) e^(j 2 (2 pi f_off) n / FS), rho0 = target / P with P the PA's first-order gain for an image (the
fit's t|t|^2 column takes the PA's own compression, so the image reads P rho). Read back on noise-free runs with the
image made 20 times larger (so the chain's own carrier-fixed conj part is small beside it): the co-turning line at
twice the leak's rate is the target within 3 % and 2 deg. The carrier-frame IQ block is off; its draws are kept.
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
TABLE_MD5 = "41c408861dd5e867937f6fe1247e054d"      # md5 of the LF bytes (git's); CRLF checkouts are read as LF
NEW = ("img_re", "img_im", "img_scatter_re", "img_scatter_im", "img_rho0_re", "img_rho0_im")


def _prof(cfg, img=True, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return sd.profile_from_log(RADIO, cfg, leak_lattice=True, hw_image=img, **kw, match_captures=False)


def test_table_md5():
    b = (G / "data" / "iq_image_table.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.md5(b).hexdigest() == TABLE_MD5


def test_stops():
    with pytest.raises(SystemExit):
        with contextlib.redirect_stdout(io.StringIO()):
            sd.profile_from_log(RADIO, "89_433", hw_image=True, match_captures=False)
    for kw in ({"iq_after_pa": True}, {"iq_before_pa": True}, {"iq_at_modulator": True}, {"per_radio_iq_phase": True}):
        with pytest.raises(SystemExit):
            _prof("77_433", **kw)


def test_profile_entry():
    d = json.loads((G / "data" / "iq_image_table.json").read_text())
    for cfg in sd.LEAK_LATTICE_CONFIGS:
        r = d["configs"][cfg][RADIO]
        assert _prof(cfg)[0]["hw_image"] == {"z": [1e-3 * r["re"], 1e-3 * r["im"]], "sd": 1e-3 * r["sd_excess"]}


@pytest.mark.parametrize("cfg", sd.LEAK_LATTICE_CONFIGS)
def test_truth_identity_and_clock(cfg):
    """M1: the image = (re + j im) e^(j 2a) + its scatter, a = the run's leak_axis_rad; the lattice's clock is the
    drawn one (at gain 89 the drawn swing start + the cubic swing's direction)."""
    prof, var = _prof(cfg)
    ll = prof["leak_lattice"]
    for s in range(3):
        _, _, p = sd.synth_run(prof, var, np.random.default_rng(s), {}, 1)
        want = (complex(*prof["hw_image"]["z"]) * np.exp(2j * p["leak_axis_rad"])
                + complex(p["img_scatter_re"], p["img_scatter_im"]))
        assert abs(want - complex(p["img_re"], p["img_im"])) < 1e-12
        if ll["clock"] is None:
            assert p["leak_clock_rad"] == pytest.approx(p["pa_mod_phase_rad"] + ll["swing_h_rad"], abs=1e-12)


@pytest.mark.parametrize("cfg", ["89_433", "77_915"])
def test_draws_kept_and_iq_block_off(cfg):
    on, v_on = _prof(cfg)
    off, v_off = _prof(cfg, img=False)
    tx1, _, p1 = sd.synth_run(on, v_on, np.random.default_rng(2), {}, 1)
    tx0, _, p0 = sd.synth_run(off, v_off, np.random.default_rng(2), {}, 1)
    assert np.array_equal(tx0, tx1)
    for k in ("iq_amp_db", "iq_phase_deg", "snr_db", "ref_ppm", "lo_leak_dbc"):
        assert p0[k] == p1[k]
    assert set(NEW) <= set(p1) and "iq_mod_image_re" not in p1


def _co_line(cfg, n=400, stride=8, seed=3):
    prof, var = _prof(cfg, no_rx_dc=True, rx_spur=False)
    prof["hw_image"]["z"] = [20 * v for v in prof["hw_image"]["z"]]
    prof["hw_image"]["sd"] = 0.0
    prof["snr_db"] = 300.0
    var["snr_db"] = {"kind": "fixed"}
    tx, rx, p = sd.synth_run(prof, var, np.random.default_rng(seed), {}, n)
    cfo = p["ref_ppm"] * 1e-6 * prof["fc_hz"]
    adv = -p["clock_mismatch_ppm"] * 1e-6 * sd.BURST_SPACING
    six = cfg.startswith("89")
    s = tx[sd.DATA_START:sd.DATA_END].astype(complex)
    a2 = np.abs(s) ** 2
    cols = np.stack([s, s * a2, s * a2 ** 2, np.conj(s), np.ones(len(s)), np.conj(s) ** 3] if six
                    else [s, s * a2, np.conj(s), np.ones(len(s))], 1)
    bs = np.arange(0, n, stride)
    z = []
    for j in bs:
        tot = p["cp0_samp"] + adv * j
        idx = j * sd.BURST_SPACING + int(round(tot - ((tot + 0.5) % 1.0 - 0.5))) + np.arange(sd.BURST_LEN)
        y = rx[idx].astype(complex) * np.exp(-2j * np.pi * cfo * (idx - tot) / sd.FS)
        c = np.linalg.lstsq(cols, y[sd.DATA_START:sd.DATA_END], rcond=None)[0]
        z.append(c[3 if six else 2] / c[0])
    w = 2 * 2 * np.pi * prof["lo_leak_offset_hz"] * sd.BURST_SPACING / sd.FS
    co = np.linalg.lstsq(np.stack([np.exp(1j * w * bs), np.exp(-1j * w * bs), np.ones(len(bs))], 1),
                         np.array(z), rcond=None)[0][0]
    return co / complex(p["img_re"], p["img_im"])


@pytest.mark.slow
@pytest.mark.parametrize("cfg", ["89_433", "89_2400", "77_915"])
def test_image_reads_back_and_turns_at_twice_the_leak(cfg):
    r = _co_line(cfg)
    assert abs(abs(r) - 1) < 0.03 and abs(np.degrees(np.angle(r))) < 2


def test_cli_flag_reaches_the_profile(tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        sd.main(["--no-match-captures", "--radio", RADIO, "--config", "77_915", "--runs", "1", "--bursts", "2", "--leak-lattice",
                 "--hw-image", "--out", str(tmp_path)])
    d = json.loads((tmp_path / RADIO / "77_915" / "profile.json").read_text())
    assert "hw_image" in d["profile"]
    (t,) = json.loads((tmp_path / RADIO / "77_915" / "ground_truth.json").read_text())
    assert set(NEW) <= set(t)
