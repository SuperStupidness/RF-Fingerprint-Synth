"""Closed-form tests of the phase-noise draw (_pn_amplitude, _pn_draw)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import synth_dataset as sd

FS = 5e6
S0 = 1e-10                                  # one-sided density, rad^2/Hz
FLAT = [(1.0, -100.0), (2.5e6, -100.0)]     # knots (Hz, dB): S0 at every frequency


@pytest.mark.parametrize("n", [64, 63])
def test_flat_curve_mean_square(n):
    # flat process with DC removed: E[phi^2] = S0 df (n-1)/2, df = FS/n
    want = S0 * FS / n * (n - 1) / 2
    draws = 50_000
    se = want * np.sqrt(2 / (n * draws))    # one draw's mean square has relative sd sqrt(2/n)
    amp, rng = sd._pn_amplitude(FLAT, n, FS), np.random.default_rng(1)
    got = np.mean([np.mean(sd._pn_draw(amp, n, rng) ** 2) for _ in range(draws)])
    assert abs(got - want) < 4 * se
    assert abs(S0 * FS / 2 - want) > 15 * se            # S0 FS/2, without the end bins, would fail


@pytest.mark.parametrize("n", [4096, 4095])
def test_flat_curve_per_bin(n):
    # mean of 2 |rfft(phi)_k|^2 / (n FS) = S0 for 0 < k <= n/2, 0 at DC
    draws = 2000
    amp, rng = sd._pn_amplitude(FLAT, n, FS), np.random.default_rng(2)
    P = sum(np.abs(np.fft.rfft(sd._pn_draw(amp, n, rng))) ** 2 for _ in range(draws)) * 2 / (draws * n * FS * S0)
    inner = P[1:-1] if n % 2 == 0 else P[1:]
    assert abs(inner.mean() - 1) < 4 / np.sqrt(draws * inner.size)
    assert np.abs(inner - 1).max() < 6 / np.sqrt(draws)
    assert P[0] < 1e-20
    if n % 2 == 0:                                      # the last bin is real: relative sd sqrt(2) per draw
        assert abs(P[-1] - 1) < 6 * np.sqrt(2 / draws)


@pytest.mark.parametrize("n", [64, 63])
def test_change_is_the_last_bin_only(n):
    amp = sd._pn_amplitude(FLAT, n, FS)
    new = sd._pn_draw(amp, n, np.random.default_rng(4))
    old = sd._pn_draw(amp, n, np.random.default_rng(4), nyquist_half=True)
    if n % 2:
        np.testing.assert_array_equal(new, old)
        return
    g1 = np.random.default_rng(4).standard_normal(amp.size)            # Re(w_K) = g1[K] / sqrt(2), K = n/2
    # new - old = (sqrt(2) - 1) a_K Re(w_K) (-1)^m / n
    c = (np.sqrt(2) - 1) * amp[-1] * g1[-1] / np.sqrt(2) / n
    # atol: float64 rounding of two length-n irffts of values ~1e-2 rad is ~1e-17; c here is ~1e-4
    np.testing.assert_allclose(new - old, c * (-1.0) ** np.arange(n), rtol=0, atol=1e-15)


def test_curve_interpolation_and_hold():
    # linear in dB against log10(f) between knots, held outside them
    n = 5000
    amp = sd._pn_amplitude([(1e3, -90.0), (1e5, -110.0)], n, FS)
    f = np.fft.rfftfreq(n, 1 / FS)[1:]
    level = 10 * np.log10(amp[1:] ** 2 * 2 / (n * FS))
    for fq, want in ((1e3, -90.0), (1e4, -100.0), (1e5, -110.0), (1e6, -110.0)):
        assert abs(level[np.argmin(np.abs(f - fq))] - want) < 1e-9


def test_zero_mean():
    amp = sd._pn_amplitude(FLAT, 4096, FS)
    assert abs(sd._pn_draw(amp, 4096, np.random.default_rng(3)).mean()) < 1e-15
