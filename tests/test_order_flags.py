"""IQ and leak placement relative to the PA. Default since 2026-12-06: the IQ block at the I/Q modulator, inverse-calibrated
where the PA bends, and the leak entering the PA with the burst. --iq-after-pa --leak-after-pa: the earlier order.

Maths. IQ block: add_iq_imbalance(x, A, phi) = mu x + nu conj(x), g_i = 10^(-A/40), g_q = 10^(A/40),
p = sqrt((g_i^2 + g_q^2) / 2), mu = (g_i + g_q e^{j phi}) / 2p, nu = (g_i - g_q e^{-j phi}) / 2p (A = IQ_SIGN a).
PA: A(w) = w + b|w|^2 w + b5|w|^4 w on w = x / s0, s0 = rms over the data portion, output rescaled to the input's rms.
  default IQ: first, on the shaped burst, as mu x + mu rho_m conj(x), rho_m from _iq_inverse: P rho_m + Q conj(rho_m) =
    rho conj(alpha0), rho = nu / mu, P = <|t|^2 (1 + 2b|t|^2 + 3b5|t|^4)>, Q = <t^4 (b + 2b5|t|^2)>, alpha0 = <|t|^2 (1 +
    b|t|^2 + b5|t|^4)> over the data portion of the unit burst t, so a widely linear reader (beta / conj(alpha)) reads
    after the PA what it read with the block after the PA. Where b = b5 = 0: add_iq_imbalance, as --iq-at-modulator.
  --iq-at-modulator: the same place, stored values as given. --iq-before-pa: on the PA input (after phase noise and the
    cubic-route transient). The I/Q-path term is built from the image-free burst in both.
  leak before the PA (default where the PA bends): the PA's own cross terms on the leak, added to the burst; the output
    tone stays. D = s0 g [A(u + l) - A(u) - A(l)], u = x / s0, g = 1 / rms_data(A(u)), l = ell / (s0 g), ell = tone / G0,
    G0 = (1 + sum c_d) (sum rip_k) / n, so the in-burst DC over the tail tone is 1 + 2b and D = 0 wherever x = 0.
    First order: D = (2b|u|^2 + 3 b5|u|^4) ell + (b u^2 + 2 b5 |u|^2 u^2) conj(ell); for b5 = 0 the remainder per
    sample is s0 g b (2u|l|^2 + l^2 conj(u)), at most 3 s0 g |b| |u| |l|^2.
Named inputs and expected outputs (EARLIER = --iq-after-pa --leak-after-pa; each arm is compared with it):
  1 add_iq_imbalance on an SRRC QPSK burst (seed 1), A 0.5 dB, phi 3 deg: mu x + nu conj(x); rounding only
  2 _pa(add_iq_imbalance(x)) with b -0.19+0.08j, b5 0 / 0.02-0.01j: the PA formula on v = mu x + nu conj(x); rounding only
  3 _pa_leak_terms, same x and PA, ell 0.01 e^{0.7j} times a 3 Hz rotation: the formula for D; rounding only.
    First-order remainder within 3 s0 g |b| |u| |l|^2 (b5 0). Zero exactly where x = 0, and everywhere when b = b5 = 0
  4 _iq_inverse: the 2x2 equation holds to rounding (moments retyped). Through _pa, the reader beta / conj(alpha) on
    the data portion reads the calibrated block as the block after the PA within 2(|b| + 2|b5|)(|<t^2>| + |rho|)|rho|
    (every neglected term carries the PA's bend times rho and either the burst's own <t^2> or rho); the uncalibrated
    block is more than 5 times that far off
  5 profile keys: default iq_at_modulator, iq_inverse_cal, leak_before_pa wherever the PA is cubic (gain 77 too); the
    opt-outs write their own keys; two IQ places or two leak places stop, in profile_from_log and in synth_run; the CLI
    runs or stops the same way
  6 2 runs x 2 bursts at 89_433, 89_915, 89_2400, each arm: every ground-truth field equal to EARLIER's, the default
    adding iq_mod_image_re / _im (the calibrated ratio) on every run
  7 the transmitted bursts (add_cfo's input): bit-equal to EARLIER's from DATA_END + 200 on; the capture from
    DATA_END + 520 to BURST_SPACING - 330 of each slot within 1e-6 of the data rms (complex64 rounding, the AWGN scale)
  8 --iq-before-pa, 89_433: _pa's input is add_iq_imbalance of EARLIER's; the I/Q-path term (first _isi_wave call)
    equal to EARLIER's within 4 |nu| |m2| (the PA rescale sees the image power), m2 = mean x^2 / mean |x|^2
  9 --iq-before-pa, 77_433 (b = 0), ISI taps 0, ripple and transient off, leak off: tx_on rho = tx_off, rho =
    rms_data(mu x + nu conj(x)); rounding only. Blocks on: after a least-squares real scale,
    |tx_on c - tx_off| <= |nu| ||H - conj(H)||_1 max|x| + 1e-9, H = ripple * ISI composite FIR
 10 --iq-at-modulator: add_iq_imbalance once per run on the shaped burst; the I/Q-path term as in 8. Default at 89_433:
    no add_iq_imbalance call; _iq_inverse once per run with rho = nu / mu, the run's b and the profile's b5, its result
    in the ground truth; the PA input is v / rms_data(v), v = mu o + mu rho_m o conj(x) / x, with o EARLIER's PA input
    and x the unit burst (complex64 rounding); the I/Q-path term as in 8
 11 default at 77_433 (b = 0), leak off, every linear block on (transient, phase noise, ISI, ripple): with o EARLIER's
    PA input and x the unit burst, the default's add_cfo input is lin(v) / rms_data(lin(v)), v = mu o + nu o conj(x) / x
    (the image meets the LO phases and the receive-side response H as the signal does), lin = ISI then ripple; rounding
    only. EARLIER's is add_iq_imbalance(lin(o) / rms_data(lin(o)))
 12 leak before the PA, 89_433, IQ 0, blocks off (ISI taps 0, ripple off) and on (the run's taps, the ripple FIR):
    tx_on - tx_off = H(D) / n, H the ISI then ripple, n = rms_data(H(PA output)), ell = tone / G0; rounding only
 13 a profile without placement keys (89_433's with the three default keys removed): tx, rx and ground truth equal to
    the default's, bit for bit
 14 the run's own PA decides: 77_433 (b = 0) with b set to -0.19+0.08j after profile_from_log: _iq_inverse once per run
    with that b, ground truth iq_mod_image_re / _im, one leak-term call per burst; with --iq-at-modulator
    --leak-after-pa neither
 15 _iq_inverse's guard: the largest |rho_m| / |rho| over image phases is |alpha0| / (|P| - |Q|) (a 3600-phase grid,
    relative 1e-6); None where that exceeds IQ_INVERSE_MAX_GAIN (b -0.30 on the SRRC burst), a value at the shipped
    worst (30ECB66, 89_433, b -0.208); in synth_run a warning and the stored image as given, iq_mod_image = nu / mu
  (bit identity of EARLIER with the output before 2026-12-06: every case in regression_hashes.json)
    python -m pytest -q tests/test_order_flags.py
"""
import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.signal

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
sys.path.insert(0, str(G / "tests"))
import synth_dataset as sd  # noqa: E402
import test_regression as tr  # noqa: E402

DS, DE = sd.DATA_START, sd.DATA_END
EARLIER = {"iq_after_pa": True, "leak_after_pa": True}                 # the order before 2026-12-06
ARMS = {"iq_before_pa": {"iq_before_pa": True, "leak_after_pa": True},
        "iq_at_modulator": {"iq_at_modulator": True, "leak_after_pa": True},
        "leak_before_pa": {"iq_after_pa": True},
        "default": {}}
NEW_TRUTH = ("iq_mod_image_re", "iq_mod_image_im")


def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def _prof(radio, cfg, **kw):
    return _quiet(sd.profile_from_log, radio, cfg, match_captures=False, **kw)


def _burst(seed=1):
    g = np.random.default_rng(seed)
    grid = np.concatenate([sd.PREAMBLE, sd.IDEAL[g.integers(0, 4, sd.N_DATA)], np.zeros(sd.N_TAIL, complex)])
    x = scipy.signal.upfirdn(sd.SRRC, grid, up=sd.SPS)[sd.MF_DELAY:sd.MF_DELAY + sd.BURST_LEN]
    return x / np.sqrt(np.mean(np.abs(x[DS:DE]) ** 2))


def _mu_nu(A, phi_deg):
    gi, gq, ph = 10 ** (-A / 40), 10 ** (A / 40), np.radians(phi_deg)
    p = np.sqrt((gi ** 2 + gq ** 2) / 2)
    return (gi + gq * np.exp(1j * ph)) / (2 * p), (gi - gq * np.exp(-1j * ph)) / (2 * p)


def _rms(x):
    return np.sqrt(np.mean(np.abs(x[DS:DE]) ** 2))


def _A(w, b, b5):
    a2 = np.abs(w) ** 2
    return w + b * a2 * w + b5 * a2 ** 2 * w


def _pa_par(b, b5):
    return {"kind": "cubic", "b_re": b.real, "b_im": b.imag, "b5": b5, "A": 1e6, "p": 3.0}


B, B5S = -0.19 + 0.08j, (0j, 0.02 - 0.01j)


def test_iq_map_closed_form():
    x = _burst()
    mu, nu = _mu_nu(0.5, 3.0)
    # add_iq_imbalance = mu x + nu conj(x), (mu, nu) from the block's own gains and power scale; rounding only
    np.testing.assert_allclose(sd.add_iq_imbalance(x, 0.5, 3.0), mu * x + nu * np.conj(x), rtol=0, atol=1e-12)
    np.testing.assert_allclose(sd._iq_mu_nu(0.5, 3.0), (mu, nu), rtol=0, atol=1e-15)


@pytest.mark.parametrize("b5", B5S)
def test_pa_after_iq_closed_form(b5):
    x = _burst()
    mu, nu = _mu_nu(0.5, 3.0)
    v = mu * x + nu * np.conj(x)
    s0 = _rms(v)
    a = _A(v / s0, B, b5)
    # s0_v A(v / s0_v) / rms_data(A(v / s0_v)) s0_v, v = mu x + nu conj(x); rounding only (complex128)
    np.testing.assert_allclose(sd._pa(sd.add_iq_imbalance(x, 0.5, 3.0), _pa_par(B, b5)), s0 * a / _rms(a),
                               rtol=0, atol=1e-12)


def _ell(scale=1.0):
    n = np.arange(sd.BURST_LEN)
    return 0.01 * scale * np.exp(1j * (0.7 + 2 * np.pi * 3.0 * n / sd.FS))


@pytest.mark.parametrize("b5", B5S)
def test_leak_terms_closed_form(b5):
    x, ell = 0.8 * _burst(), _ell()
    s0 = _rms(x)
    u = x / s0
    g = 1 / _rms(_A(u, B, b5))
    lh = ell / (s0 * g)
    # D = s0 g [A(u + l) - A(u) - A(l)], l = ell / (s0 g); rounding only (complex128). This retypes the definition, so
    # it pins it; the independent evidence is the first-order test and the in-chain test below
    np.testing.assert_allclose(sd._pa_leak_terms(x, _pa_par(B, b5), ell),
                               s0 * g * (_A(u + lh, B, b5) - _A(u, B, b5) - _A(lh, B, b5)), rtol=0, atol=1e-15)


def test_leak_terms_first_order():
    x, ell = 0.8 * _burst(), _ell()
    s0 = _rms(x)
    u = x / s0
    g = 1 / _rms(_A(u, B, 0j))
    lh = ell / (s0 * g)
    d = sd._pa_leak_terms(x, _pa_par(B, 0j), ell)
    fo = 2 * B * np.abs(u) ** 2 * ell + B * u ** 2 * np.conj(ell)
    # remainder s0 g b (2u|l|^2 + l^2 conj(u)): at most 3 s0 g |b| |u| |l|^2 per sample (+ rounding)
    assert np.all(np.abs(d - fo) <= 3 * s0 * g * abs(B) * np.abs(u) * np.abs(lh) ** 2 + 1e-15)
    # in-burst DC over the tone at unit data power: 2b, to the first-order mean of b u^2 conj(ell) / ell
    dc = np.mean(d[DS:DE] / ell[DS:DE])
    want = 2 * B * np.mean(np.abs(u[DS:DE]) ** 2) + B * np.mean(u[DS:DE] ** 2 * np.conj(ell[DS:DE]) / ell[DS:DE])
    assert abs(dc - want) <= 3 * abs(B) * s0 * g * np.max(np.abs(u)) * np.max(np.abs(lh)) ** 2 / np.min(np.abs(ell)) + 1e-12


def test_leak_terms_zero():
    x, ell = _burst(), _ell()
    x[DE + 200:] = 0
    pa = _pa_par(B, 0.02 - 0.01j)
    assert np.all(sd._pa_leak_terms(x, pa, ell)[DE + 200:] == 0)
    assert np.all(sd._pa_leak_terms(x, dict(pa, b_re=0.0, b_im=0.0, b5=0j), ell) == 0)


@pytest.mark.parametrize("b5", B5S)
def test_iq_inverse_solve(b5):
    t = _burst()
    w = t[DS:DE]
    a2 = np.abs(w) ** 2
    P = np.mean(a2 * (1 + 2 * B * a2 + 3 * b5 * a2 ** 2))
    Q = np.mean(w ** 4 * (B + 2 * b5 * a2))
    a0 = np.mean(a2 * (1 + B * a2 + b5 * a2 ** 2))
    rho = 6e-3 * np.exp(0.9j)
    rm = sd._iq_inverse(rho, 3.7 * t, B, b5)                      # any input scale
    # P rho_m + Q conj(rho_m) = rho conj(alpha0); rounding only
    assert abs(P * rm + Q * np.conj(rm) - rho * np.conj(a0)) <= 1e-15
    assert sd._iq_inverse(rho, t, 0j, 0j) == pytest.approx(rho, abs=1e-17)


def _read(y, t):
    """Widely linear reader on the data portion: beta / conj(alpha), alpha = <y, t>, beta = <y, conj(t)>."""
    w, v = t[DS:DE], y[DS:DE]
    return np.vdot(np.conj(w), v) / np.conj(np.vdot(w, v))


@pytest.mark.parametrize("b5", B5S)
@pytest.mark.parametrize("b", [B, -0.0132 + 0.0067j])
@pytest.mark.parametrize("A,ph", [(-0.08, 0.6), (0.5, 3.0), (-0.004, 0.03)])
def test_iq_inverse_reads_as_stored(b, b5, A, ph):
    t = _burst()
    mu, nu = _mu_nu(A, ph)
    rho = nu / mu
    pa = _pa_par(b, b5)
    post = _read(sd.add_iq_imbalance(sd._pa(t, pa), A, ph), t)              # the block after the PA
    rm = sd._iq_inverse(rho, t, b, b5)
    cal = _read(sd._pa(mu * t + mu * rm * np.conj(t), pa), t)              # first, calibrated
    raw = _read(sd._pa(sd.add_iq_imbalance(t, A, ph), pa), t)               # first, as given
    tol = 2 * (abs(b) + 2 * abs(b5)) * (abs(np.mean(t[DS:DE] ** 2)) + abs(rho)) * abs(rho)
    assert abs(cal - post) <= tol
    assert abs(raw - post) > 5 * tol


def test_profile_keys_and_stops():
    keys = ("iq_at_modulator", "iq_inverse_cal", "leak_before_pa", "iq_before_pa", "iq_after_pa", "leak_after_pa")

    def on(radio, cfg, **kw):
        prof, _ = _prof(radio, cfg, **kw)
        return {k for k in keys if prof.get(k)}
    full = {"iq_at_modulator", "iq_inverse_cal", "leak_before_pa"}
    assert on("30BF779", "89_433") == full
    assert on("30BF779", "77_433") == full                 # b = 0: the keys are there, the run's PA bends nothing
    assert on("30BF779", "77_433", pa_77=True) == full
    assert on("30BF779", "89_433", **EARLIER) == set(EARLIER)
    assert on("30BF779", "89_433", iq_at_modulator=True) == {"iq_at_modulator", "leak_before_pa"}
    assert on("30BF779", "89_433", iq_before_pa=True) == {"iq_before_pa", "leak_before_pa"}
    assert on("30BF779", "89_433", leak_before_pa=True) == full
    for kw in ({"iq_before_pa": True, "iq_at_modulator": True}, {"iq_after_pa": True, "iq_before_pa": True},
               {"iq_after_pa": True, "iq_at_modulator": True}):
        with pytest.raises(SystemExit, match="IQ block"):
            _prof("30BF779", "89_433", **kw)
    for kw in ({"iq_before_pa": True, "per_radio_iq_phase": True}, {"iq_at_modulator": True, "per_radio_iq_phase": True},
               {"iq_after_pa": True, "per_radio_iq_phase": True}):
        with pytest.raises(SystemExit, match="IQ block"):
            _prof("30BF779", "77_433", **kw)
    with pytest.raises(SystemExit, match="two places"):
        _prof("30BF779", "89_433", leak_before_pa=True, leak_after_pa=True)
    prof, var = _prof("30BF779", "89_433")
    for extra, msg in (({"iq_after_pa": True}, "IQ block"), ({"leak_after_pa": True}, "two places")):
        with pytest.raises(ValueError, match=msg):
            _quiet(sd.synth_run, dict(prof, **extra), var, np.random.default_rng(3), {}, 1)


@pytest.mark.slow                    # subprocess runs, a few seconds each
def test_cli_pairs():
    env = dict(os.environ, MKL_NUM_THREADS="1")
    base = [sys.executable, str(G / "synth_dataset.py"), "--no-match-captures", "--radio", "30BF779", "--runs", "1", "--dry-run"]
    runs = [["--config", "89_433", "--leak-tail-cal", "--leak-phase", "--pa-quintic"],
            ["--config", "89_433", "--iq-after-pa", "--leak-after-pa"],
            ["--config", "77_433", "--leak-before-pa", "--pa-gain77", "--iq-before-pa"],
            ["--config", "89_2400", "--iq-at-modulator", "--leak-before-pa"]]
    for a in runs:
        r = subprocess.run([*base, *a], env=env, capture_output=True, text=True, check=False)
        assert r.returncode == 0, (a, r.stderr[-2000:])
    for a, msg in ((["--config", "89_433", "--iq-before-pa", "--iq-at-modulator"], "IQ block"),
                   (["--config", "77_433", "--iq-after-pa", "--per-radio-iq-phase"], "IQ block"),
                   (["--config", "89_433", "--leak-before-pa", "--leak-after-pa"], "two places")):
        r = subprocess.run([*base, *a], env=env, capture_output=True, text=True, check=False)
        assert r.returncode != 0 and msg in (r.stdout + r.stderr), a


@pytest.mark.slow                    # subprocess runs, a few seconds each
def test_leak_place_b0_is_default(tmp_path):
    """At b = 0 (77_433) the leak's place changes nothing: --leak-before-pa and --leak-after-pa both give the stored
    default hashes (profile.json less --leak-after-pa's own key and the default's leak_before_pa)."""
    if (np.__version__, scipy.__version__) != (tr.STORED["numpy"], tr.STORED["scipy"]):
        pytest.skip(f"hashes recorded with numpy {tr.STORED['numpy']} / scipy {tr.STORED['scipy']}")
    c = tr.STORED["cases"]["default_77_433_3_bursts"]
    tr._check_reads(c)
    assert tr.run_hashes([*c["args"], "--leak-before-pa"], tmp_path / "on") == c["current"]
    off = tr.run_hashes([*c["args"], "--leak-after-pa"], tmp_path / "off", drop="leak_after_pa")
    on = tr.run_hashes([*c["args"]], tmp_path / "on2", records=["leak_before_pa"])
    assert off == on and {k: off[k] for k in ("tx", "rx", "ground_truth")} == {
        k: c["current"][k] for k in ("tx", "rx", "ground_truth")}


@pytest.mark.slow                    # 12 two-run datasets
@pytest.mark.parametrize("cfg", ["89_433", "89_915", "89_2400"])
@pytest.mark.parametrize("arm", list(ARMS))
def test_no_draw_moves(cfg, arm, tmp_path):
    out = []
    for kw in (EARLIER, ARMS[arm]):
        prof, var = _prof("30BF779", cfg, **kw)
        d = _quiet(sd.generate, prof, var, 2, 2, str(tmp_path / str(len(out))), seed=7, verbose=False)
        out.append(json.loads((d / "ground_truth.json").read_text()))
    added = [{k: r.pop(k) for k in NEW_TRUTH if k in r} for r in out[1]]
    assert out[0] == out[1]
    assert all(len(a) == (2 if arm == "default" else 0) for a in added)


def _record(monkeypatch, name, keep=0, ret=False):
    seen = []
    f0 = getattr(sd, name)

    def f(*a, **k):
        y = f0(*a, **k)
        seen.append((a, y) if ret else np.array(a[keep]))
        return y
    monkeypatch.setattr(sd, name, f)
    return seen


def _run(monkeypatch, prof, var, n=2, names=("add_cfo",), ret=()):
    rec = {nm: _record(monkeypatch, nm, ret=nm in ret) for nm in names}
    tx, rx, p = _quiet(sd.synth_run, prof, var, np.random.default_rng(3), {}, n)
    monkeypatch.undo()
    rec["rx"] = np.asarray(rx, complex)
    rec["tx"] = np.asarray(tx, complex)
    return rec, rx, p


@pytest.mark.parametrize("cfg", ["89_433", pytest.param("89_2400", marks=pytest.mark.slow)])
@pytest.mark.parametrize("arm", list(ARMS))
def test_outside_burst_unchanged(cfg, arm, monkeypatch):
    r0, _, _ = _run(monkeypatch, *_prof("30BF779", cfg, **EARLIER))
    r1, _, _ = _run(monkeypatch, *_prof("30BF779", cfg, **ARMS[arm]))
    a0, a1 = r0["add_cfo"], r1["add_cfo"]
    assert len(a0) == len(a1) == 2
    for x0, x1 in zip(a0, a1):
        assert np.array_equal(x0[DE + 200:], x1[DE + 200:])
        assert not np.array_equal(x0[DS:DE], x1[DS:DE])
    # the capture past the receive filter's reach (601 taps), gaps included: complex64 rounding and the AWGN scale,
    # which follows the burst's power (relative change at most 1e-5 here)
    q0, q1 = r0["rx"], r1["rx"]
    for j in range(2):
        sl = slice(j * sd.BURST_SPACING + DE + 520, (j + 1) * sd.BURST_SPACING - 330)
        assert np.max(np.abs(q1[sl] - q0[sl])) <= 1e-6 * np.sqrt(np.mean(np.abs(q0[j * sd.BURST_SPACING + DS:
                                                                               j * sd.BURST_SPACING + DE]) ** 2))


def _iq_term(rec):
    return rec["_isi_wave"][0]                    # at 89_433 the I/Q-path term goes through the ISI first


def _iq_term_close(r0, r1, p):
    _, nu = _mu_nu(sd.IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
    x = r0["_pa"][0]
    m2 = abs(np.sum(x[DS:DE] ** 2) / np.sum(np.abs(x[DS:DE]) ** 2))
    v0, v1 = _iq_term(r0), _iq_term(r1)
    # image-free source; only the PA rescale sees the image power: relative 4|nu||m2| + rounding
    assert np.max(np.abs(v1 - v0)) <= (4 * abs(nu) * m2 + 1e-12) * np.max(np.abs(v0))


def test_iq_before_pa_placement(monkeypatch):
    names = ("_pa", "_isi_wave", "add_iq_imbalance")
    r0, _, p = _run(monkeypatch, *_prof("30BF779", "89_433", **EARLIER), names=names)
    r1, _, _ = _run(monkeypatch, *_prof("30BF779", "89_433", **ARMS["iq_before_pa"]), names=names)
    A, ph = sd.IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"]
    for x0, x1 in zip(r0["_pa"], r1["_pa"]):
        # the PA's input is the earlier PA input through the IQ block; rounding only
        np.testing.assert_allclose(x1, sd.add_iq_imbalance(x0, A, ph), rtol=0, atol=1e-13)
    assert len(r1["add_iq_imbalance"]) == len(r1["_pa"])             # once per burst, on the PA input
    _iq_term_close(r0, r1, p)


def _linear_only(prof, var):
    prof = dict(prof, transient_shape=None, settling=[], settling_shape=None, preamble_transient=None, ripple_fir=None)
    prof["isi_base"] = [[0.0, 0.0] for _ in prof["isi_base"]]
    prof["isi_taps"] = dict(prof["isi_taps"], c=[[0.0, 0.0] for _ in prof["isi_taps"]["c"]])
    return prof, var


def _no_leak(prof, var):
    var = dict(var, lo_leak_dbc={"kind": "fixed"})
    return dict(prof, lo_leak_dbc=-300.0), var


def test_iq_before_pa_b0_blocks_off(monkeypatch):
    r0, _, p = _run(monkeypatch, *_no_leak(*_linear_only(*_prof("30BF779", "77_433", **EARLIER))),
                    names=("add_cfo", "_pa"))
    r1, _, _ = _run(monkeypatch, *_no_leak(*_linear_only(*_prof("30BF779", "77_433", **ARMS["iq_before_pa"]))),
                    names=("add_cfo", "_pa"))
    mu, nu = _mu_nu(sd.IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
    for x, t0, t1 in zip(r0["_pa"], r0["add_cfo"], r1["add_cfo"]):
        rho = _rms(mu * x + nu * np.conj(x)) / _rms(x)
        # pre: IQ(x) / rho; post: IQ(x); rounding only (complex128)
        np.testing.assert_allclose(t1 * rho, t0, rtol=0, atol=1e-12)


def _taps_rip(prof, p):
    taps = sd._isi_taps_from_shift([complex(a, b) for a, b in prof["isi_base"]], p["isi_shift_khz"])
    return taps, np.array([complex(a, b) for a, b in prof["ripple_fir"]])


def test_iq_before_pa_b0_blocks_on(monkeypatch):
    prof, var = _no_leak(*_prof("30BF779", "77_433", **EARLIER))
    r0, _, p = _run(monkeypatch, prof, var, names=("add_cfo", "_pa"))
    r1, _, _ = _run(monkeypatch, *_no_leak(*_prof("30BF779", "77_433", **ARMS["iq_before_pa"])),
                    names=("add_cfo", "_pa"))
    _, nu = _mu_nu(sd.IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
    taps, rip = _taps_rip(prof, p)
    isi = np.zeros(2 * sd.SPS * max(abs(d) for d in prof["isi_taps"]["lags"]) + 1, complex)
    c0 = (isi.size - 1) // 2
    isi[c0] = 1
    for c, d in zip(taps, prof["isi_taps"]["lags"]):
        isi[c0 + d * sd.SPS] += c
    h = np.convolve(isi, rip)
    l1 = np.sum(np.abs(h - np.conj(h)))
    for x, t0, t1 in zip(r0["_pa"], r0["add_cfo"], r1["add_cfo"]):
        c = np.real(np.vdot(t1[DS:DE], t0[DS:DE]) / np.vdot(t1[DS:DE], t1[DS:DE]))
        # first order: |nu (H - conj H) * conj(x)| <= |nu| ||H - conj H||_1 max|x|
        assert np.max(np.abs(c * t1 - t0)) <= abs(nu) * l1 * np.max(np.abs(x)) + 1e-9


def test_iq_at_modulator(monkeypatch):
    names = ("_isi_wave", "add_iq_imbalance", "_pa")
    r0, _, p = _run(monkeypatch, *_prof("30BF779", "89_433", **EARLIER), names=names)
    r1, _, _ = _run(monkeypatch, *_prof("30BF779", "89_433", **ARMS["iq_at_modulator"]), names=names)
    assert len(r1["add_iq_imbalance"]) == 1                          # once per run, on the shaped burst
    _iq_term_close(r0, r1, p)


def test_default_iq_calibrated(monkeypatch):
    prof, var = _prof("30BF779", "89_433")
    names = ("_isi_wave", "add_iq_imbalance", "_pa", "_iq_inverse")
    r0, _, p0 = _run(monkeypatch, *_prof("30BF779", "89_433", **EARLIER), names=names)
    r1, _, p = _run(monkeypatch, prof, var, names=names, ret=("_iq_inverse",))
    assert len(r1["add_iq_imbalance"]) == 0 and len(r1["_iq_inverse"]) == 1          # once per run
    (rho, x, b, b5), rm = r1["_iq_inverse"][0]
    mu, nu = _mu_nu(sd.IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
    assert rho == pytest.approx(nu / mu, abs=1e-15)
    assert b == complex(p["pa_b_re"], p["pa_b_im"]) and b5 == complex(prof.get("pa_b5_re", 0), prof.get("pa_b5_im", 0))
    assert (p["iq_mod_image_re"], p["iq_mod_image_im"]) == (rm.real, rm.imag)
    np.testing.assert_allclose(x[DS:DE] / _rms(x), r1["tx"][DS:DE], rtol=0, atol=1e-6)  # the unit burst (tx: complex64)
    # the PA input: EARLIER's (o = LO x, normalised) with the calibrated image, mu o + mu rho_m o conj(x) / x
    t = r0["tx"]
    ratio = np.divide(np.conj(t), t, out=np.zeros_like(t), where=t != 0)
    for o, y in zip(r0["_pa"], r1["_pa"]):
        v = mu * o + mu * rm * o * ratio
        np.testing.assert_allclose(y, v / _rms(v), rtol=0, atol=1e-6)
    _iq_term_close(r0, r1, p0)


def test_default_b0_closed_form(monkeypatch):
    """Item 11: at b = 0 the default differs from EARLIER only by where the image meets the linear blocks."""
    prof, var = _no_leak(*_prof("30BF779", "77_433", **EARLIER))
    r0, _, p = _run(monkeypatch, prof, var, names=("add_cfo", "_pa", "add_iq_imbalance"))
    r1, _, _ = _run(monkeypatch, *_no_leak(*_prof("30BF779", "77_433")), names=("add_cfo", "_pa"))
    mu, nu = _mu_nu(sd.IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
    taps, rip = _taps_rip(prof, p)

    def lin(w):
        return np.convolve(sd._isi_wave(w, taps, prof["isi_taps"]["lags"]), rip, mode="same")
    x = r0["tx"]
    ratio = np.divide(np.conj(x), x, out=np.zeros_like(x), where=x != 0)
    for o, t0, t1, i0 in zip(r0["_pa"], r0["add_cfo"], r1["add_cfo"], r0["add_iq_imbalance"]):
        v = lin(mu * o + nu * o * ratio)
        np.testing.assert_allclose(t1, v / _rms(v), rtol=0, atol=1e-6)        # x is complex64: 1e-7 relative
        w = lin(o)
        np.testing.assert_allclose(i0, w / _rms(w), rtol=0, atol=1e-12)        # EARLIER: the IQ block's input
        assert np.max(np.abs(t1 - t0)) > 10 * 1e-6                             # and the two differ


@pytest.mark.parametrize("blocks", [False, True])
def test_leak_before_pa_in_chain(blocks, monkeypatch):
    def setup(**kw):
        prof, var = _prof("30BF779", "89_433", **kw)
        if not blocks:
            prof, var = _linear_only(prof, var)
        var = dict(var, iq_amp_db={"kind": "fixed"}, iq_phase_deg={"kind": "fixed"})
        return dict(prof, iq_amp_db=0.0, iq_phase_deg=0.0), var
    prof, var = setup(**EARLIER)
    r0, _, p = _run(monkeypatch, prof, var, names=("add_cfo", "_pa"))
    r1, _, _ = _run(monkeypatch, *setup(**ARMS["leak_before_pa"]), names=("add_cfo", "_pa"))
    b = complex(p["pa_b_re"], p["pa_b_im"])
    b5 = complex(prof.get("pa_b5_re", 0.0), prof.get("pa_b5_im", 0.0))
    lags = prof["isi_taps"]["lags"]
    taps = (sd._isi_taps_from_shift([complex(a, c) for a, c in prof["isi_base"]], p["isi_shift_khz"]) if blocks
            else [0j] * len(lags))
    rip = np.array([complex(a, c) for a, c in prof["ripple_fir"]]) if blocks else np.ones(1, complex)

    def lin(w):                                    # the linear blocks after the PA (no settling shape at 89_433)
        return np.convolve(sd._isi_wave(w, taps, lags), rip, mode="same")
    n = np.arange(sd.BURST_LEN)
    for j, (x, t0, t1) in enumerate(zip(r0["_pa"], r0["add_cfo"], r1["add_cfo"])):
        tone = 10 ** (p["lo_leak_dbc"] / 20) * np.exp(1j * (p["leak_phase_rad"] + 2 * np.pi * prof.get(
            "lo_leak_offset_hz", 0.0) / sd.FS * (n + j * sd.BURST_SPACING)))
        s0 = _rms(x)
        u = x / s0
        g = 1 / _rms(_A(u, b, b5))
        nn = _rms(lin(s0 * g * _A(u, b, b5)))      # the final normalisation, from the PA output alone
        G0 = (1 + sum(taps)) * np.sum(rip) / nn    # DC gain of ISI, ripple and normalisation
        lh = tone / G0 / (s0 * g)                  # l = ell / (s0 g), ell = tone / G0
        d = s0 * g * (_A(u + lh, b, b5) - _A(u, b, b5) - _A(lh, b, b5))
        # tx_on - tx_off = lin(D) / n; rounding only
        np.testing.assert_allclose(t1 - t0, lin(d) / nn, rtol=0, atol=1e-13)


DEFAULT_KEYS = ("iq_at_modulator", "iq_inverse_cal", "leak_before_pa")


def test_keyless_profile_is_default():
    """Item 13: a profile without placement keys gets the default placement."""
    prof, var = _prof("30BF779", "89_433")
    bare = {k: v for k, v in prof.items() if k not in DEFAULT_KEYS}
    assert all(prof[k] is True for k in DEFAULT_KEYS)
    out = [_quiet(sd.synth_run, pr, var, np.random.default_rng(3), {}, 2) for pr in (prof, bare)]
    assert np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1])
    assert out[0][2] == out[1][2] and "iq_mod_image_re" in out[1][2]


@pytest.mark.parametrize("how", ["profile", "draw"])
def test_run_b_decides(how, monkeypatch):
    """Item 14: b set after profile_from_log at 77_433 (b = 0 there), in the profile or drawn per run with the profile's
    b left at 0, gets the calibration and the leak terms with the run's b."""
    def setup(**kw):
        prof, var = _prof("30BF779", "77_433", **kw)
        if how == "draw":
            return prof, dict(var, pa_b_re={"kind": "gauss", "sd": 0.1})
        return dict(prof, pa_b_re=B.real, pa_b_im=B.imag), var
    r1, _, p = _run(monkeypatch, *setup(), names=("_iq_inverse", "_pa_leak_terms"), ret=("_iq_inverse",))
    assert len(r1["_iq_inverse"]) == 1 and len(r1["_pa_leak_terms"]) == 2
    (rho, _, b, _), rm = r1["_iq_inverse"][0]
    assert b == complex(p["pa_b_re"], p["pa_b_im"]) == (B if how == "profile" else b) and b != 0
    assert (p["iq_mod_image_re"], p["iq_mod_image_im"]) == (rm.real, rm.imag)
    r0, _, p0 = _run(monkeypatch, *setup(iq_at_modulator=True, leak_after_pa=True),
                     names=("_iq_inverse", "_pa_leak_terms"))
    assert len(r0["_iq_inverse"]) == 0 and len(r0["_pa_leak_terms"]) == 0 and "iq_mod_image_re" not in p0


def test_iq_inverse_guard():
    """Item 15: the largest image gain in closed form, the limit, and synth_run's fallback."""
    t = _burst()
    w = t[DS:DE]
    a2 = np.abs(w) ** 2

    def moments(b):
        return (np.mean(a2 * (1 + 2 * b * a2)), np.mean(w ** 4 * b), np.mean(a2 * (1 + b * a2)))
    P, Q, a0 = moments(B)
    rhos = 1e-3 * np.exp(1j * np.linspace(0, 2 * np.pi, 3600, endpoint=False))
    worst = max(abs(sd._iq_inverse(r, t, B, 0j)) for r in rhos) / 1e-3
    assert worst == pytest.approx(abs(a0) / (abs(P) - abs(Q)), rel=1e-6)
    P, Q, a0 = moments(-0.30 + 0j)
    assert abs(a0) / (abs(P) - abs(Q)) > sd.IQ_INVERSE_MAX_GAIN
    assert sd._iq_inverse(1e-3, t, -0.30 + 0j, 0j) is None
    assert sd._iq_inverse(1e-3, t, -0.2079 - 0.0062j, 0j) is not None
    prof, var = _prof("30BF779", "89_433")
    with pytest.warns(UserWarning, match="inverse IQ calibration"):
        _, _, p = _quiet(sd.synth_run, dict(prof, pa_b_re=-0.30, pa_b_im=0.0), var, np.random.default_rng(3), {}, 1)
    mu, nu = _mu_nu(sd.IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
    assert complex(p["iq_mod_image_re"], p["iq_mod_image_im"]) == pytest.approx(nu / mu, abs=1e-15)
