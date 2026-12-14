"""fast_run.synth_run_fast against synth_dataset.synth_run on the cells of examples/multi_session_bursts.py
--capture-runs (2026-12-12). 40-burst runs, the same rng; differences per burst, re the burst's power.

Named inputs and expected outputs:
  F1 check() passes the four configs' profiles and stops on each block it does not build, naming it
  F2 p and tx equal synth_run's, every key and value (the draws come in synth_run's order)
  F3 no noise, phase noise or spur: each burst's difference at most its bound + 1 dB. The bound: the error is the burst
     through H_d minus the clock-delay table's linear interpolation, so its power is at most sum |X(f)|^2 E(f)^2 /
     sum |X(f)|^2, E(f) the largest interpolation error of the 25-tap delay family over delays (fine grid), X the
     burst's spectrum (synth_run's, 6500 samples at the slot start; the 1 dB is that estimate's window, which misses
     the filtered burst's last ~600 samples), plus 2e-10 (the leak's PA cross terms to first order, the pruned
     waveforms)
  F4 phase noise and spur on (synth_run's realisation, exact_pn_length), no noise: each burst's difference at most F3's
     bound (the phase noise of the main waveforms is applied before the filters, as synth_run does) plus the spur's
     part, (sum_k |h_k| sqrt(Ds(k)))^2: its phase applied after the receive filter h in place of before it,
     |e^(ja) - e^(jb)| <= |a - b| and Minkowski, Ds the spur's structure function; plus 1e-10 for the small waveforms'
     phase noise after the filters (each under 1 % of the burst)
  F5 the phase-noise level 10 dB up: the median burst's difference moves by 1 dB at most (the phase noise is exact
     for the main waveforms, so the difference is the delay table's)
  F6 the noise (a run at snr_db 40 minus the same run at 300): power in six bands from 0 to 2.5 MHz, in the data and in
     the null tails, equal to synth_run's within 4 SE of the difference, SE per estimate the closed form of _band_se
     (Gaussian noise through the receive taps; the bins' unequal power and their correlation counted); the floor
     gated: the 2.2-2.5 MHz band at least 20 dB higher in the data than in the tails, in both
    python -m pytest -q tests/test_fast_run.py
"""
import contextlib
import copy
import io
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
sys.path.insert(0, str(G / "examples"))
import fast_run as fr  # noqa: E402
import multi_session_bursts as ms  # noqa: E402

pytestmark = pytest.mark.slow            # synth_run against fast_run, 40-burst runs: about 1 min
sd, S, FS, L = ms.sd, ms.sd.BURST_SPACING, ms.sd.FS, ms.sd.BURST_LEN
NB = 40


def _cell(config, quiet=False, snr=None, pn_up=0.0, spur=True):
    cell = ms.design(config, 1, 1, 0, capture_runs=True)["cells"][0]
    prof, var = ms.cell_profile(ms._fleet_profiles(config)[1][0], config, cell, capture_runs=True, noiseless=quiet)
    if snr is not None:
        prof["snr_db"] = snr
        var["snr_db"] = {"kind": "fixed"}
    prof["pn_level_db"] += pn_up
    if not spur:
        prof["rx_spur"] = {**prof["rx_spur"], "amps_rad": [0.0] * len(prof["rx_spur"]["amps_rad"])}
    return prof, var


def _both(prof, var, seed=11, n=NB):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sd.synth_run(copy.deepcopy(prof), var, np.random.default_rng(seed), {}, n)
        b = fr.synth_run_fast(copy.deepcopy(prof), var, np.random.default_rng(seed), {}, n, exact_pn_length=True)
    return a, b


def _diff_db(a, b):
    r, r2 = a[1].astype(complex), b[1].astype(complex)
    return np.array([10 * np.log10(np.sum(np.abs(r2[j * S:(j + 1) * S] - r[j * S:(j + 1) * S]) ** 2)
                                   / np.sum(np.abs(r[j * S:(j + 1) * S]) ** 2)) for j in range(NB)])


def test_check():
    for config in ms.CONFIGS:
        fr.check(*_cell(config))
    prof, var = _cell("89_433")
    for k in fr.OFF_KEYS:
        with pytest.raises(ValueError, match=k):
            fr.check(dict(prof, **{k: True}), var)


@pytest.mark.parametrize("config", ms.CONFIGS)
def test_draws_and_tx(config):
    a, b = _both(*_cell(config))
    assert np.array_equal(a[0], b[0])
    assert set(a[2]) == set(b[2]) and all(np.array_equal(a[2][k], b[2][k]) for k in a[2]), config


def _delay_error():
    """Per frequency of an L-point FFT, the largest error of the table's linear interpolation in the delay family."""
    w = 2 * np.pi * np.fft.fftfreq(L, 1 / FS) / FS
    kk = np.arange(fr.CLOCK_TAPS) - fr.CLOCK_TAPS // 2
    H = lambda d: np.exp(-1j * np.outer(w, kk)) @ fr._clock_taps(d)  # noqa: E731
    grid = -0.5 + np.arange(fr.N_DELAYS + 1) / fr.N_DELAYS
    Hg = [H(d) for d in grid]
    E = np.zeros(L)
    for d in np.linspace(-0.5, 0.5, 401)[:-1]:
        i = min(int((d + 0.5) * fr.N_DELAYS), fr.N_DELAYS - 1)
        a = (d + 0.5) * fr.N_DELAYS - i
        E = np.maximum(E, np.abs(H(d) - ((1 - a) * Hg[i] + a * Hg[i + 1])))
    return E


@pytest.mark.parametrize("config", ms.CONFIGS)
def test_quiet_bound(config):
    a, b = _both(*_cell(config, quiet=True, spur=False))
    E2 = _delay_error() ** 2
    r = a[1].astype(complex)
    for j, got in enumerate(_diff_db(a, b)):
        P = np.abs(np.fft.fft(r[j * S:j * S + L])) ** 2
        bound = 10 * np.log10(np.sum(P * E2) / np.sum(P) + 2e-10) + 1.0
        assert got <= bound, (config, j, got, bound)


@pytest.mark.parametrize("config", ms.CONFIGS)
def test_phase_noise_bound(config):
    prof, var = _cell(config, snr=300.0)
    a, b = _both(prof, var)
    h = np.asarray(sd._setting("RX_FIR_TAIL"), float)
    sp = fr.rx_spur.rx_spur_phase(np.arange(200000), prof["rx_spur"]["amps_rad"], prof["rx_spur"]["phases_rad"])
    K = len(h) // 2
    Ds = np.array([np.mean((sp[abs(k):] - sp[:len(sp) - abs(k)]) ** 2) for k in range(-K, K + 1)])
    spur = np.sum(np.abs(h) * np.sqrt(Ds)) ** 2          # the spur after the receive filter, Minkowski as F4 states
    E2 = _delay_error() ** 2
    r = a[1].astype(complex)
    for j, got in enumerate(_diff_db(a, b)):
        P = np.abs(np.fft.fft(r[j * S:j * S + L])) ** 2
        bound = 10 * np.log10(np.sum(P * E2) / np.sum(P) + spur + 3e-10) + 1.0
        assert got <= bound, (config, j, got, bound)


def test_phase_noise_exact():
    med = []
    for up in (0.0, 10.0):
        a, b = _both(*_cell("89_433", snr=300.0, pn_up=up, spur=False))
        med.append(np.median(_diff_db(a, b)))
    assert abs(med[1] - med[0]) <= 1.0, med


BANDS = [(0, 0.6e6), (0.6e6, 1.2e6), (1.2e6, 1.7e6), (1.7e6, 2.0e6), (2.0e6, 2.2e6), (2.2e6, 2.5e6)]


def _bands(x, segs):
    out, nbin = np.zeros(len(BANDS)), np.zeros(len(BANDS))
    for a, b in segs:
        win = np.hanning(b - a)
        P = np.abs(np.fft.fft(x[a:b] * win)) ** 2 / np.sum(win ** 2)
        f = np.abs(np.fft.fftfreq(b - a, 1 / FS))
        for i, (lo, hi) in enumerate(BANDS):
            sel = (f >= lo) & (f < hi)
            out[i] += P[sel].sum()
            nbin[i] += sel.sum()
    return 10 * np.log10(out / nbin), nbin


def _band_se(h, n_win, n_seg, floor=0.0):
    """SE in dB of each band's mean power over n_seg windows of n_win samples, for white noise through the taps h
    plus a white floor of that fraction of its power (the post-filter floor while transmitting).

    Gaussian noise: var(sum |X_k|^2) = sum_kl |K_kl|^2, K = E[X X^H] over the band's bins, X the Hann-window DFT."""
    M = 1 << 14                                   # past n_win + len(h): no wrap
    H2 = np.abs(np.fft.fft(h, M)) ** 2 + floor * np.sum(np.abs(h) ** 2)
    win, f, k = np.hanning(n_win), np.abs(np.fft.fftfreq(n_win, 1 / FS)), np.arange(n_win)
    se = []
    for lo, hi in BANDS:
        E = np.exp(-2j * np.pi * np.outer(np.flatnonzero((f >= lo) & (f < hi)), k) / n_win) * win
        K = E @ np.fft.ifft(np.fft.fft(E.conj(), M, axis=1) * H2, axis=1)[:, :n_win].T
        se.append(4.34 * np.sqrt(np.sum(np.abs(K) ** 2) / n_seg) / np.trace(K).real)
    return np.array(se)


@pytest.mark.parametrize("config", ["89_433", "77_915"])
def test_noise(config):
    n = 120
    data = [(j * S + 600, j * S + 5400) for j in range(1, n - 1)]
    tail = [(j * S + 5560, j * S + 6480) for j in range(1, n - 1)]
    res = {}
    for k in ("ref", "fast"):
        rows = []
        for seed in (1, 2):
            runs = []
            for snr in (40.0, 300.0):
                prof, var = _cell(config, snr=snr)
                with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gen = sd.synth_run if k == "ref" else fr.synth_run_fast
                    runs.append(gen(prof, var, np.random.default_rng(seed), {}, n)[1].astype(complex))
            rows.append([_bands(runs[0] - runs[1], segs) for segs in (data, tail)])
        res[k] = [(np.mean([r[i][0] for r in rows], 0), sum(r[i][1] for r in rows)) for i in (0, 1)]
    for i, where in enumerate(("data", "tail")):
        (p0, _), (p1, _) = res["ref"][i], res["fast"][i]
        segs = (data, tail)[i]
        se = _band_se(np.asarray(sd._setting("RX_FIR_TAIL"), float), segs[0][1] - segs[0][0], 2 * len(segs),
                      10 ** (sd.RX_FLOOR_DBC / 10) if where == "data" else 0.0)
        # SE = 4.34 sqrt(sum_kl |K_kl|^2 / windows) / trace K dB, K = E[X X^H] over the band's bins
        assert np.all(np.abs(p1 - p0) <= 4 * np.sqrt(2) * se), (config, where, p1 - p0, se)
    for k in ("ref", "fast"):
        assert res[k][0][0][-1] - res[k][1][0][-1] >= 20.0, (config, k)   # the floor only while transmitting
