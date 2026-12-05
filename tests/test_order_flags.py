"""IQ and leak placement relative to the PA (opt-in, 2026-12-05): --iq-before-pa, --iq-at-modulator, --leak-before-pa.

Maths. IQ block: add_iq_imbalance(x, A, phi) = mu x + nu conj(x), g_i = 10^(-A/40), g_q = 10^(A/40),
p = sqrt((g_i^2 + g_q^2) / 2), mu = (g_i + g_q e^{j phi}) / 2p, nu = (g_i - g_q e^{-j phi}) / 2p (A = IQ_SIGN a).
PA: A(w) = w + b|w|^2 w + b5|w|^4 w on w = x / s0, s0 = rms over the data portion, output rescaled to the input's rms.
  --iq-before-pa: the IQ block on the PA input (after phase noise and the cubic-route transient, before the PA, the
    I/Q-path term, ISI, settling and ripple). Every data-power normalisation after it is taken from the burst with its
    image. The I/Q-path term is built from the image-free PA input (the baseband I/Q paths come before the modulator).
  --iq-at-modulator: the --per-radio-iq-phase placement (first, on the shaped burst) with the fleet draws; the I/Q-path
    term is built from the image-free burst carried alongside with its own normalisations.
  --leak-before-pa: the PA's own cross terms on the leak, added to the burst; the output tone stays as before.
    D = s0 g [A(u + l) - A(u) - A(l)], u = x / s0, g = 1 / rms_data(A(u)), l = ell / (s0 g),
    ell = tone / G0, G0 = (1 + sum c_d) (sum rip_k) / n (DC gains of ISI and ripple, n the final normalisation),
    so the in-burst DC over the tail tone is 1 + 2b (cubic, unit data power) and D = 0 wherever x = 0.
    First order: D = (2b|u|^2 + 3 b5|u|^4) ell + (b u^2 + 2 b5 |u|^2 u^2) conj(ell); for b5 = 0 the remainder per
    sample is s0 g b (2u|l|^2 + l^2 conj(u)), at most 3 s0 g |b| |u| |l|^2.
Named inputs and expected outputs:
  1 add_iq_imbalance on an SRRC QPSK burst (seed 1), A 0.5 dB, phi 3 deg: mu x + nu conj(x); rounding only
  2 _pa(add_iq_imbalance(x)) with b -0.19+0.08j, b5 0 / 0.02-0.01j: s0_v A(v / s0_v) / rms_data(A(v / s0_v)) s0_v ... with
    v = mu x + nu conj(x); rounding only
  3 _pa_leak_terms, same x and PA, ell 0.01 e^{0.7j} times a 3 Hz rotation: the formula for D; rounding only.
    First-order remainder within 3 s0 g |b| |u| |l|^2 (b5 0). Zero exactly where x = 0, and everywhere when b = b5 = 0
  4 profile keys only when on; any two IQ placements together stop; the CLI pairs run or stop
  5 2 runs x 2 bursts at 89_433, 89_915, 89_2400, each flag: every ground-truth field equal to the default's
  6 the transmitted bursts (add_cfo's input): bit-equal to the default's from DATA_END + 200 on; the capture from
    DATA_END + 520 to BURST_SPACING - 330 of each slot (past the receive filter's reach, the gap included) within
    1e-6 of the data rms (complex64 rounding and the AWGN scale)
  7 --iq-before-pa, 89_433: _pa's input is add_iq_imbalance of the default's; the I/Q-path term (first _isi_wave call)
    equal to the default's within 4 |nu| |m2| (the PA rescale sees the image power), m2 = mean x^2 / mean |x|^2
  8 --iq-before-pa, 77_433 (b = 0), ISI taps 0, ripple and transient off, leak off: tx_on rho = tx_off, rho =
    rms_data(mu x + nu conj(x)); rounding only. Blocks on: after a least-squares real scale,
    |tx_on c - tx_off| <= |nu| ||H - conj(H)||_1 max|x| + 1e-9, H = ripple * ISI composite FIR
  9 --iq-at-modulator: add_iq_imbalance once per run on the shaped burst; the I/Q-path term as in 7
 10 --leak-before-pa, 89_433, IQ 0, blocks off (ISI taps 0, ripple off) and on (the run's taps, the ripple FIR):
    tx_on - tx_off = H(D) / n, H the ISI then ripple, n = rms_data(H(PA output)), ell = tone / G0; rounding only
  (bit identity off: every case in regression_hashes.json, three of them recorded before the change)
    python -m pytest -q github_generator/tests/test_order_flags.py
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
import synth_dataset as sd  # noqa: E402

DS, DE = sd.DATA_START, sd.DATA_END
FLAGS = ("iq_before_pa", "iq_at_modulator", "leak_before_pa")


def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def _prof(radio, cfg, **kw):
    return _quiet(sd.profile_from_log, radio, cfg, **kw)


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


B, B5S = -0.19 + 0.08j, (0j, 0.02 - 0.01j)


def test_iq_map_closed_form():
    x = _burst()
    mu, nu = _mu_nu(0.5, 3.0)
    # add_iq_imbalance = mu x + nu conj(x), (mu, nu) from the block's own gains and power scale; rounding only
    np.testing.assert_allclose(sd.add_iq_imbalance(x, 0.5, 3.0), mu * x + nu * np.conj(x), rtol=0, atol=1e-12)


@pytest.mark.parametrize("b5", B5S)
def test_pa_after_iq_closed_form(b5):
    x = _burst()
    mu, nu = _mu_nu(0.5, 3.0)
    v = mu * x + nu * np.conj(x)
    s0 = _rms(v)
    a = _A(v / s0, B, b5)
    want = s0 * a / _rms(a)
    pa = {"kind": "cubic", "b_re": B.real, "b_im": B.imag, "b5": b5, "A": 1e6, "p": 3.0}
    # s0_v A(v / s0_v) / rms_data(A(v / s0_v)), v = mu x + nu conj(x); rounding only (complex128)
    np.testing.assert_allclose(sd._pa(sd.add_iq_imbalance(x, 0.5, 3.0), pa), want, rtol=0, atol=1e-12)


def _ell(scale=1.0):
    n = np.arange(sd.BURST_LEN)
    return 0.01 * scale * np.exp(1j * (0.7 + 2 * np.pi * 3.0 * n / sd.FS))


@pytest.mark.parametrize("b5", B5S)
def test_leak_terms_closed_form(b5):
    x, ell = 0.8 * _burst(), _ell()
    pa = {"kind": "cubic", "b_re": B.real, "b_im": B.imag, "b5": b5, "A": 1e6, "p": 3.0}
    s0 = _rms(x)
    u = x / s0
    g = 1 / _rms(_A(u, B, b5))
    lh = ell / (s0 * g)
    # D = s0 g [A(u + l) - A(u) - A(l)], l = ell / (s0 g); rounding only (complex128). This retypes the definition, so
    # it pins it; the independent evidence is the first-order test and the in-chain test below
    np.testing.assert_allclose(sd._pa_leak_terms(x, pa, ell), s0 * g * (_A(u + lh, B, b5) - _A(u, B, b5) - _A(lh, B, b5)),
                               rtol=0, atol=1e-15)


def test_leak_terms_first_order():
    x, ell = 0.8 * _burst(), _ell()
    pa = {"kind": "cubic", "b_re": B.real, "b_im": B.imag, "b5": 0j, "A": 1e6, "p": 3.0}
    s0 = _rms(x)
    u = x / s0
    g = 1 / _rms(_A(u, B, 0j))
    lh = ell / (s0 * g)
    d = sd._pa_leak_terms(x, pa, ell)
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
    pa = {"kind": "cubic", "b_re": B.real, "b_im": B.imag, "b5": 0.02 - 0.01j, "A": 1e6, "p": 3.0}
    d = sd._pa_leak_terms(x, pa, ell)
    assert np.all(d[DE + 200:] == 0)
    assert np.all(sd._pa_leak_terms(x, dict(pa, b_re=0.0, b_im=0.0, b5=0j), ell) == 0)


def test_profile_keys_and_stops():
    for f in FLAGS:
        prof, _ = _prof("30BF779", "89_433", **{f: True})
        assert prof[f] is True
    prof, _ = _prof("30BF779", "89_433")
    assert not any(f in prof for f in FLAGS)
    with pytest.raises(SystemExit, match="IQ block"):
        _prof("30BF779", "89_433", iq_before_pa=True, iq_at_modulator=True)
    with pytest.raises(SystemExit, match="IQ block"):
        _prof("30BF779", "77_433", iq_before_pa=True, per_radio_iq_phase=True)
    with pytest.raises(SystemExit, match="IQ block"):
        _prof("30BF779", "77_433", iq_at_modulator=True, per_radio_iq_phase=True)


def test_cli_pairs():
    env = dict(os.environ, MKL_NUM_THREADS="1")
    base = [sys.executable, str(G / "synth_dataset.py"), "--radio", "30BF779", "--runs", "1", "--dry-run"]
    runs = [["--config", "89_433", "--leak-before-pa", "--leak-tail-cal", "--leak-phase", "--pa-quintic"],
            ["--config", "77_433", "--leak-before-pa", "--pa-gain77", "--iq-before-pa"],
            ["--config", "89_2400", "--iq-at-modulator", "--leak-before-pa"]]
    for a in runs:
        r = subprocess.run([*base, *a], env=env, capture_output=True, text=True, check=False)
        assert r.returncode == 0, (a, r.stderr[-2000:])
    for a in (["--config", "89_433", "--iq-before-pa", "--iq-at-modulator"],
              ["--config", "77_433", "--iq-at-modulator", "--per-radio-iq-phase"]):
        r = subprocess.run([*base, *a], env=env, capture_output=True, text=True, check=False)
        assert r.returncode != 0 and "IQ block" in (r.stdout + r.stderr), a


def test_leak_before_pa_b0_is_default(tmp_path):
    """At b = 0 (77_433 default) --leak-before-pa adds exactly nothing: the stored default hashes (profile.json less the
    option's own key)."""
    sys.path.insert(0, str(G / "tests"))
    import test_regression as tr
    c = tr.STORED["cases"]["default_77_433_3_bursts"]
    got = tr.run_hashes([*c["args"], "--leak-before-pa"], tmp_path / "on", drop="leak_before_pa")
    assert got == c["current"]


@pytest.mark.parametrize("cfg", ["89_433", "89_915", "89_2400"])
@pytest.mark.parametrize("flag", FLAGS)
def test_no_draw_moves(cfg, flag, tmp_path):
    out = []
    for on in (False, True):
        prof, var = _prof("30BF779", cfg, **({flag: True} if on else {}))
        d = _quiet(sd.generate, prof, var, 2, 2, str(tmp_path / str(on)), seed=7, verbose=False)
        out.append(json.loads((d / "ground_truth.json").read_text()))
    assert out[0] == out[1]


def _record(monkeypatch, name, keep=0):
    seen = []
    f0 = getattr(sd, name)

    def f(*a, **k):
        seen.append(np.array(a[keep]))
        return f0(*a, **k)
    monkeypatch.setattr(sd, name, f)
    return seen


def _run(monkeypatch, prof, var, n=2, names=("add_cfo",)):
    rec = {nm: _record(monkeypatch, nm) for nm in names}
    tx, rx, p = _quiet(sd.synth_run, prof, var, np.random.default_rng(3), {}, n)
    monkeypatch.undo()
    rec["rx"] = np.asarray(rx, complex)
    return rec, rx, p


@pytest.mark.parametrize("cfg", ["89_433", "89_2400"])
@pytest.mark.parametrize("flag", FLAGS)
def test_outside_burst_unchanged(cfg, flag, monkeypatch):
    r0, _, _ = _run(monkeypatch, *_prof("30BF779", cfg))
    r1, _, _ = _run(monkeypatch, *_prof("30BF779", cfg, **{flag: True}))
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


def test_iq_before_pa_placement(monkeypatch):
    names = ("_pa", "_isi_wave", "add_iq_imbalance")
    r0, _, p = _run(monkeypatch, *_prof("30BF779", "89_433"), names=names)
    r1, _, _ = _run(monkeypatch, *_prof("30BF779", "89_433", iq_before_pa=True), names=names)
    A, ph = sd.IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"]
    for x0, x1 in zip(r0["_pa"], r1["_pa"]):
        # the PA's input is the default's PA input through the IQ block; rounding only
        np.testing.assert_allclose(x1, sd.add_iq_imbalance(x0, A, ph), rtol=0, atol=1e-13)
    assert len(r1["add_iq_imbalance"]) == len(r1["_pa"])             # once per burst, on the PA input
    _, nu = _mu_nu(A, ph)
    x = r0["_pa"][0]
    m2 = abs(np.sum(x[DS:DE] ** 2) / np.sum(np.abs(x[DS:DE]) ** 2))
    v0, v1 = _iq_term(r0), _iq_term(r1)
    # image-free source; only the PA rescale sees the image power: relative 4|nu||m2| + rounding
    assert np.max(np.abs(v1 - v0)) <= (4 * abs(nu) * m2 + 1e-12) * np.max(np.abs(v0))


def _linear_only(prof, var):
    prof = dict(prof, transient_shape=None, settling=[], settling_shape=None, preamble_transient=None, ripple_fir=None)
    prof["isi_base"] = [[0.0, 0.0] for _ in prof["isi_base"]]
    prof["isi_taps"] = dict(prof["isi_taps"], c=[[0.0, 0.0] for _ in prof["isi_taps"]["c"]])
    return prof, var


def _no_leak(prof, var):
    var = dict(var, lo_leak_dbc={"kind": "fixed"})
    return dict(prof, lo_leak_dbc=-300.0), var


def test_iq_before_pa_b0_blocks_off(monkeypatch):
    r0, _, p = _run(monkeypatch, *_no_leak(*_linear_only(*_prof("30BF779", "77_433"))), names=("add_cfo", "_pa"))
    r1, _, _ = _run(monkeypatch, *_no_leak(*_linear_only(*_prof("30BF779", "77_433", iq_before_pa=True))),
                    names=("add_cfo", "_pa"))
    mu, nu = _mu_nu(sd.IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
    for x, t0, t1 in zip(r0["_pa"], r0["add_cfo"], r1["add_cfo"]):
        rho = _rms(mu * x + nu * np.conj(x)) / _rms(x)
        # pre: IQ(x) / rho; post: IQ(x); rounding only (complex128)
        np.testing.assert_allclose(t1 * rho, t0, rtol=0, atol=1e-12)


def test_iq_before_pa_b0_blocks_on(monkeypatch):
    prof, var = _no_leak(*_prof("30BF779", "77_433"))
    r0, _, p = _run(monkeypatch, prof, var, names=("add_cfo", "_pa"))
    r1, _, _ = _run(monkeypatch, *_no_leak(*_prof("30BF779", "77_433", iq_before_pa=True)), names=("add_cfo", "_pa"))
    _, nu = _mu_nu(sd.IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
    taps = sd._isi_taps_from_shift([complex(a, b) for a, b in prof["isi_base"]], p["isi_shift_khz"])
    isi = np.zeros(2 * sd.SPS * max(abs(d) for d in prof["isi_taps"]["lags"]) + 1, complex)
    c0 = (isi.size - 1) // 2
    isi[c0] = 1
    for c, d in zip(taps, prof["isi_taps"]["lags"]):
        isi[c0 + d * sd.SPS] += c
    h = np.convolve(isi, np.array([complex(a, b) for a, b in prof["ripple_fir"]]))
    l1 = np.sum(np.abs(h - np.conj(h)))
    for x, t0, t1 in zip(r0["_pa"], r0["add_cfo"], r1["add_cfo"]):
        c = np.real(np.vdot(t1[DS:DE], t0[DS:DE]) / np.vdot(t1[DS:DE], t1[DS:DE]))
        # first order: |nu (H - conj H) * conj(x)| <= |nu| ||H - conj H||_1 max|x|
        assert np.max(np.abs(c * t1 - t0)) <= abs(nu) * l1 * np.max(np.abs(x)) + 1e-9


def test_iq_at_modulator(monkeypatch):
    names = ("_isi_wave", "add_iq_imbalance", "_pa")
    r0, _, p = _run(monkeypatch, *_prof("30BF779", "89_433"), names=names)
    r1, _, _ = _run(monkeypatch, *_prof("30BF779", "89_433", iq_at_modulator=True), names=names)
    assert len(r1["add_iq_imbalance"]) == 1                          # once per run, on the shaped burst
    _, nu = _mu_nu(sd.IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
    x = r0["_pa"][0]
    m2 = abs(np.sum(x[DS:DE] ** 2) / np.sum(np.abs(x[DS:DE]) ** 2))
    v0, v1 = _iq_term(r0), _iq_term(r1)
    assert np.max(np.abs(v1 - v0)) <= (4 * abs(nu) * m2 + 1e-12) * np.max(np.abs(v0))


@pytest.mark.parametrize("blocks", [False, True])
def test_leak_before_pa_in_chain(blocks, monkeypatch):
    def setup(**kw):
        prof, var = _prof("30BF779", "89_433", **kw)
        if not blocks:
            prof, var = _linear_only(prof, var)
        var = dict(var, iq_amp_db={"kind": "fixed"}, iq_phase_deg={"kind": "fixed"})
        return dict(prof, iq_amp_db=0.0, iq_phase_deg=0.0), var
    prof, var = setup()
    r0, _, p = _run(monkeypatch, prof, var, names=("add_cfo", "_pa"))
    r1, _, _ = _run(monkeypatch, *setup(leak_before_pa=True), names=("add_cfo", "_pa"))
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
