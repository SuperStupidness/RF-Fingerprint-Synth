"""examples/multi_session_bursts.py, the IQ image from data/iq_image_table.json (2026-12-14, the default; off:
--no-measured-image, Python measured_image=False).

Named inputs and expected outputs (z: image over data, amplitude ratio; b, b5: the PA; t: the burst at unit data rms):
  M1  off: the earlier pins of tests/test_multi_session_bursts.py (P1, P22) hold unchanged (tested there)
  M2  the table's 24 radios give image_fleet's mean and covariance (numpy, here). 5000 radios: the 8 means within 4 SE,
      the 36 covariances within 4 SE (closed form for a normal), the level against the 24 radios' by a
      Kolmogorov-Smirnov test at 1e-3. A cell's image is the radio's in every session; every other entry of the design
      equals the design without the option
  M3  run images: mean of |z_run - z e^(j phi)|^2 = 2 sd^2 gives E|z_run|^2 = |z|^2 + 2 sd^2, and the mean of z_run 0,
      each within 4 SE over 20000 runs; the first 10 runs do not depend on the number of runs
  M4  iq_pair: the chain's nu / mu of the pair (synth_dataset._iq_mu_nu) is rho to 1e-12, at 16 angles and 3 sizes
  M5  PA only, t|t|^2 and t|t|^4 exact, the PAs of 6 synthetic radios at 89_433, z at 16 angles of 22.5 deg: the fit of
      the table (t, t|t|^2, t|t|^4, t*, 1, t*^3) reads z + (Q / conj(P)) conj(z), P and Q written out here, within 1 % of |z|
      of the largest angle, with rho = z / P put in directly and through the stored pair and the generator's inverse;
      over the angles the turned-back mean is z within 0.15 dB and 1 deg, coherence >= 0.999; without a PA every angle
      reads z
  M6  the whole chain at the four configs (fast_run, 24 bursts, no noise, phase noise, modulation, spur or receiver DC):
      the image read from the received bursts, less the read of the same run without an image, is
      z + (Q / conj(P)) conj(z) within 0.5 dB and 4 deg, at two angles of z. (Without an image the fit reads the
      payload's chance correlation with the transient and the linear response, 0.1e-3 to 0.25e-3 and zero on average:
      over 24 payloads its mean is within 4 SE of 0)
  M7  no run of the 50 x 2 design takes the inverse-calibration fallback that does not take it without the option
  M8  tiny sets at 89_433 and 77_915: every truth draw except iq_* and image_* equals the set without the option;
      image_radio equal over a radio's runs and sessions; md5 pinned (measured_image in multi_session_hashes.json)
  M9  command line: --dry-run prints the fleet line, with --no-measured-image the range's line, and writes nothing;
      --help names the option; a build from the command line with it writes the earlier pins' bytes, without it the
      default pins'
    python -m pytest -q tests/test_measured_image.py
"""
import contextlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.stats

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(G / "examples"), str(G / "tests")]
import multi_session_bursts as ms  # noqa: E402
import pin_setup  # noqa: E402
from test_multi_session_bursts import PINS, _build, _files, _set_md5  # noqa: E402

pytestmark = pytest.mark.slow
CONFIGS = ("89_433", "89_915", "77_433", "77_915")
TABLE = json.loads((G / "data" / "iq_image_table.json").read_text(encoding="utf-8"))["configs"]
RADIOS = sorted(set.intersection(*[set(TABLE[c]) for c in CONFIGS]))
MEASURED = np.array([[TABLE[c][r]["re"] + 1j * TABLE[c][r]["im"] for c in CONFIGS] for r in RADIOS]) * 1e-3   # (24, 4)
ANGLES = np.exp(2j * np.pi * np.arange(16) / 16)
PIN_CONFIGS = ("89_433", "77_915")
DATA = slice(ms.DS, ms.DE)


def _iq8(z):
    """(n, 4) complex -> (n, 8) re, im by config."""
    return np.stack([z.real, z.imag], -1).reshape(len(z), -1)


def test_fleet_and_population():
    f, m = ms.image_fleet(), _iq8(MEASURED) * 1e3
    assert f["radios"] == len(RADIOS) == 24
    np.testing.assert_allclose(f["mean"], m.mean(0), rtol=1e-12, atol=1e-13)        # rounding of a sum of 24
    np.testing.assert_allclose(f["cov"], np.cov(m.T), rtol=1e-10, atol=1e-13)
    n = 5000
    z = np.array([[ms.radio_image(0, i, c) for c in CONFIGS] for i in range(n)])
    x, mu, cov = _iq8(z), _iq8(MEASURED).mean(0), np.cov(_iq8(MEASURED).T)
    var = np.diag(cov)
    assert np.all(np.abs(x.mean(0) - mu) <= 4 * np.sqrt(var / n))
    # normal sample covariance: var = (s_ii s_jj + s_ij^2) / (n - 1)
    assert np.all(np.abs(np.cov(x.T) - cov) <= 4 * np.sqrt((np.outer(var, var) + cov ** 2) / (n - 1)))
    for k, c in enumerate(CONFIGS):
        assert scipy.stats.ks_2samp(np.abs(z[:, k]), np.abs(MEASURED[:, k])).pvalue > 1e-3, c


@pytest.mark.parametrize("config", CONFIGS)
def test_design(config):
    on, off = ms.design(config, 6, 3, 5, measured_image=True), ms.design(config, 6, 3, 5, measured_image=False)
    for a, b in zip(on["cells"], off["cells"], strict=True):
        z = ms.radio_image(5, on["radios"].index(a["radio"]), config)
        assert a["image"] == [z.real, z.imag] and "iq" not in a and "image" not in b
        assert {k: v for k, v in a.items() if k != "image"} == {k: v for k, v in b.items() if k != "iq"}
    assert {k: v for k, v in on.items() if k != "cells"} == {k: v for k, v in off.items() if k != "cells"}
    assert len({tuple(c["image"]) for c in on["cells"]}) == 6       # one per radio, the same in its three sessions


@pytest.mark.parametrize("config", CONFIGS)
def test_run_images(config):
    n, z = 20000, complex(MEASURED[0, CONFIGS.index(config)])
    s = float(np.median([TABLE[config][r]["sd_excess"] for r in RADIOS])) * 1e-3
    v = np.array(ms.run_images(0, config, 0, 1, z, n))
    assert ms.run_images(0, config, 0, 1, z, 10) == v[:10].tolist()
    # |z e^(j phi) + e|^2: mean |z|^2 + 2 s^2, variance 4 s^2 |z|^2 + 4 s^4; E v = 0, each axis variance |z|^2 / 2 + s^2
    assert abs(np.mean(np.abs(v) ** 2) - abs(z) ** 2 - 2 * s ** 2) <= 4 * math.sqrt(
        (4 * s ** 2 * abs(z) ** 2 + 4 * s ** 4) / n)
    assert max(abs(v.mean().real), abs(v.mean().imag)) <= 4 * math.sqrt((abs(z) ** 2 / 2 + s ** 2) / n)
    assert np.abs(np.abs(v) - abs(z)).max() <= 6.5 * s                      # 20000 Rayleigh draws: P(> 6.5 s) 1e-5


def test_iq_pair():
    for size in (1e-4, 6e-4, 2e-2):
        for u in ANGLES:
            a, ph = ms.iq_pair(complex(size * u))
            mu, nu = ms.sd._iq_mu_nu(ms.sd.IQ_SIGN * a, ph)
            assert abs(nu / mu - size * u) < 1e-12


def _unit(x):
    return x / np.sqrt(np.mean(np.abs(x[DATA]) ** 2))


def _pq(t, b, b5):
    """P = <|t|^2 (1 + 2b|t|^2 + 3b5|t|^4)>, Q = <t^4 (b + 2b5|t|^2)> over the data."""
    w, a2 = t[DATA], np.abs(t[DATA]) ** 2
    return np.mean(a2 * (1 + 2 * b * a2 + 3 * b5 * a2 ** 2)), np.mean(w ** 4 * (b + 2 * b5 * a2))


def _read(y, t, gain):
    """The table's fit: the coefficient of conj(t) over that of t. y: (..., 6500)."""
    a2 = np.abs(t) ** 2
    cols = [t, t.conj(), t * a2, np.ones_like(t)] + ([t * a2 ** 2, t.conj() ** 3] if gain == "89" else [])
    c = np.linalg.lstsq(np.array(cols).T[DATA], y[..., DATA].T, rcond=None)[0]
    return c[1] / c[0]


def test_pa_only():
    t = _unit(ms._reference_bursts()[0])
    z0 = complex(MEASURED[:, 0].mean())
    for cell in ms.design("89_433", 6, 1, 0)["cells"]:
        fp = cell["fp"]
        b, b5 = complex(fp["pa_b_re"], fp["pa_b_im"]), complex(fp["pa_b5_re"], fp["pa_b5_im"])
        p, q = _pq(t, b, b5)
        prof = dict(pa_kind="cubic", pa_b_re=b.real, pa_b_im=b.imag, pa_b5_re=b5.real, pa_b5_im=b5.imag)
        direct, stored = [], []
        for z in z0 * ANGLES:
            ms.set_run_image(prof, complex(z))
            mu, nu = ms.sd._iq_mu_nu(ms.sd.IQ_SIGN * prof["iq_amp_db"], prof["iq_phase_deg"])
            for out, rho in ((direct, z / p), (stored, ms.sd._iq_inverse(nu / mu, t, b, b5))):
                x = t + rho * t.conj()
                a2 = np.abs(x) ** 2
                out.append(_read(x * (1 + b * a2 + b5 * a2 ** 2), t, "89"))
        for name, v in (("direct", np.array(direct)), ("stored pair", np.array(stored))):
            want = z0 * ANGLES + q / np.conj(p) * np.conj(z0 * ANGLES)
            assert np.abs(v - want).max() <= 0.01 * abs(z0), (cell["radio"], name, np.abs(v - want).max() / abs(z0))
            back = v * ANGLES.conj()
            m = back.mean() / z0
            assert abs(20 * np.log10(abs(m))) <= 0.15 and abs(np.degrees(np.angle(m))) <= 1.0, (cell["radio"], name, m)
    prof = dict(pa_kind="cubic", pa_b_re=0.0, pa_b_im=0.0)
    for z in z0 * ANGLES:                                           # no PA: the pair is z itself
        ms.set_run_image(prof, complex(z))
        y = ms.sd.add_iq_imbalance(t, ms.sd.IQ_SIGN * prof["iq_amp_db"], prof["iq_phase_deg"])
        assert abs(_read(y, t, "77") - z) <= 1e-9


def _quiet_read(config, cell, z, seed):
    """One 24-burst run of the cell without noise, phase noise, modulation, spur, receiver DC or carrier offset, the
    modulator set for the image z: (its mean read, its PA's P, Q)."""
    prof, var = ms.cell_profile(ms._fleet_profiles(config)[1][0], config, cell, noiseless=True, pa_mod=False)
    var["ref_ppm"] = {"kind": "fixed"}
    prof["rx_dc_frac"] = 0.0
    prof["rx_spur"] = {**prof["rx_spur"], "amps_rad": [0.0] * len(prof["rx_spur"]["amps_rad"])}
    ms.set_run_image(prof, z)
    with contextlib.redirect_stdout(io.StringIO()):
        tx, rx, p = ms.fast_run.synth_run_fast(prof, var, np.random.default_rng(seed), {}, 26)
    t = _unit(np.asarray(tx[:ms.L], complex))
    pq = _pq(t, complex(p["pa_b_re"], p["pa_b_im"]), complex(prof.get("pa_b5_re", 0), prof.get("pa_b5_im", 0)))
    return np.mean([_chain_read(x, t, config[:2]) for x in ms.cut(rx, tx, 24)[0].astype(complex)]), pq


@pytest.mark.parametrize("config", CONFIGS)
def test_chain(config):
    cell = ms.design(config, 1, 1, 0, measured_image=True)["cells"][0]
    z0 = complex(*cell["image"])
    none = _quiet_read(config, cell, 0j, 1)[0]
    for turn in (1.0, 1j):
        z = z0 * turn
        read, (p, q) = _quiet_read(config, cell, z, 1)
        got = (read - none) / (z + q / np.conj(p) * np.conj(z))
        assert abs(20 * np.log10(abs(got))) <= 0.5 and abs(np.degrees(np.angle(got))) <= 4, (config, turn, got)
    v = np.array([_quiet_read(config, cell, 0j, k)[0] for k in range(24)])
    assert abs(v.mean()) <= 4 * v.std(ddof=1) / math.sqrt(24), (config, v.mean())


def _chain_read(y, t, gain):
    """As _read, with the burst's delay and the linear response in the design: lags of t and of conj(t), one symbol
    apart up to 3, and their slopes; the conj(t) term over the t term, both at the design's zero lag."""
    a2 = np.abs(t) ** 2
    f = np.fft.fftfreq(len(t))
    r = y * np.exp(-1j * np.angle(np.vdot(t[DATA], y[DATA])))
    d = np.fft.ifft(2j * np.pi * f * np.fft.fft(t))
    cols = [t, t.conj(), t * a2, np.ones_like(t), d, d.conj()] + [np.roll(t, 5 * k) for k in (-3, -2, -1, 1, 2, 3)]
    cols += [np.roll(t.conj(), 5 * k) for k in (-3, -2, -1, 1, 2, 3)]
    if gain == "89":
        cols += [t * a2 ** 2, t.conj() ** 3]
    c = np.linalg.lstsq(np.array(cols).T[DATA], r[DATA], rcond=None)[0]
    return c[1] / c[0]


@pytest.mark.parametrize("config", CONFIGS)
def test_fallback(config):
    """The inverse calibration's stop depends on the PA and the payload alone, so the runs it stops are the same."""
    tpl = ms._fleet_profiles(config)[1][0]
    on, off = ms.design(config, 50, 2, 0, measured_image=True), ms.design(config, 50, 2, 0, measured_image=False)
    assert ms.fallback_cells(config, on) == ms.fallback_cells(config, off)
    for cell in on["cells"]:
        prof = ms.cell_profile(tpl, config, cell)[0]
        assert abs(prof["iq_amp_db"]) < 0.15 and abs(prof["iq_phase_deg"]) < 1.0, cell["radio"]


@pytest.fixture(scope="module")
def tiny_image(tmp_path_factory):
    root = tmp_path_factory.mktemp("img")
    return {c: _build(root / c, c, measured_image=True, capture_runs=c == "89_433") for c in PIN_CONFIGS}


@pytest.mark.parametrize("config", PIN_CONFIGS)
def test_set(tiny_image, tmp_path, config):
    out = tiny_image[config]
    off = _build(tmp_path / "off", config, capture_runs=config == "89_433", measured_image=False)
    s = json.loads((out / "set.json").read_text())
    assert s["measured_image"] is True and s["image_fleet"]["radios"] == 24
    for i, r in enumerate(s["radio_names"]):
        q1, q0 = (json.loads((d / f"{r}_truth.json").read_text()) for d in (out, off))
        z = ms.radio_image(0, i, config)
        for a, b in zip(q1, q0, strict=True):
            assert a["image_radio"] == [z.real, z.imag] and "image_run" in a and "image_run" not in b
            assert {k: v for k, v in a.items() if not k.startswith(("iq_", "image_"))} == {
                k: v for k, v in b.items() if not k.startswith("iq_")}
            want = ms.run_images(0, config, i, a["session"], z, 2)[a["j"] - 1]
            assert a["image_run"] == [want.real, want.imag]
            if "iq_mod_image_re" in a and not a["iq_inverse_fallback"]:
                # the modulator's image is z_run / P of the reference burst, up to this payload's own P, Q and alpha0
                fp = next(c for c in s["cells"] if (c["radio"], c["session"]) == (r, a["session"]))["fp"]
                p = ms.image_response(complex(a["pa_b_re"], a["pa_b_im"]),
                                      complex(fp.get("pa_b5_re", 0), fp.get("pa_b5_im", 0)))[0]
                rho = complex(a["iq_mod_image_re"], a["iq_mod_image_im"])
                assert abs(rho * p / want - 1) < 0.1
    assert s["files_md5"] == _files(out)
    pin_setup.skip_unless_recorded(PINS)
    want = PINS["measured_image"][config]
    assert _files(out) == want["files"] and _set_md5(out) == want["set"]


def test_cli(tmp_path):
    for flag, line in (([], "IQ image per radio from 24 measured radios, mean -0.496+0.016j"),
                       (["--no-measured-image"], "--no-measured-image: IQ imbalance per radio and session, iq_amp_db")):
        o = io.StringIO()
        with contextlib.redirect_stdout(o):
            ms.main(["--tiny", *flag, "--dry-run", "--config", "89_433", "--out", str(tmp_path / "dry")])
        assert line in o.getvalue()
    assert not (tmp_path / "dry").exists()
    h = io.StringIO()
    with contextlib.redirect_stdout(h), pytest.raises(SystemExit):
        ms.main(["--help"])
    assert "--no-measured-image" in h.getvalue()


@pytest.mark.parametrize("flag, key", [([], "default"), (["--no-measured-image"], "configs")])
def test_cli_build(tmp_path, flag, key):
    with contextlib.redirect_stdout(io.StringIO()):
        ms.main(["--tiny", *flag, "--config", "89_915", "--workers", "2", "--out", str(tmp_path / "b")])
    s = json.loads((tmp_path / "b" / "set.json").read_text())
    assert ("measured_image" in s) == ("image" in s["cells"][0]) == (not flag)
    pin_setup.skip_unless_recorded(PINS)
    assert _files(tmp_path / "b") == PINS[key]["89_915"]["files"] and _set_md5(tmp_path / "b") == PINS[key]["89_915"]["set"]
