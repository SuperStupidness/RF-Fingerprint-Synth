"""Closed-form tests of the bundled library's add_phase_noise, mask mode."""
import sys
from pathlib import Path

import numpy as np
import pytest

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
import synth_dataset as sd                      # puts the bundled PA_modelling_with_GMP first on the path
from cel_signal_gen_lib.impairments import hardware as hw

FS = 5e6
S0 = 1e-10                                      # one-sided density, rad^2/Hz
FLAT = [(1.0, -100.0), (2.5e6, -100.0)]


def phase(n, rng, **kw):
    return np.angle(hw.add_phase_noise(np.ones(n, complex), phase_noise_mask=FLAT, sample_rate=FS, rng=rng, **kw))


def test_bundled_copy():
    assert Path(hw.__file__).resolve().is_relative_to(G.resolve())


@pytest.mark.parametrize("n", [4096, 4095])
def test_flat_mask_per_bin(n):
    # mean of 2 |rfft(phi)_k|^2 / (n FS) = S0 for 0 < k <= n/2, 0 at DC
    draws, rng = 2000, np.random.default_rng(5)
    P = sum(np.abs(np.fft.rfft(phase(n, rng))) ** 2 for _ in range(draws)) * 2 / (draws * n * FS * S0)
    inner = P[1:-1] if n % 2 == 0 else P[1:]
    assert abs(inner.mean() - 1) < 4 / np.sqrt(draws * inner.size)
    assert P[0] < 1e-20
    if n % 2 == 0:                                      # the last bin is real: relative sd sqrt(2) per draw
        assert abs(P[-1] - 1) < 6 * np.sqrt(2 / draws)


@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("n", [64, 63])
def test_same_draw_as_generator(n, half):
    # add_phase_noise = exp(j _pn_draw(_pn_amplitude(mask, n, fs), n, rng, half)) for the same seed
    want = sd._pn_draw(sd._pn_amplitude(FLAT, n, FS), n, np.random.default_rng(6), half)
    # atol: angle(exp(jx)) returns x to ~1e-17 at |x| ~ 1e-2 rad
    np.testing.assert_allclose(phase(n, np.random.default_rng(6), nyquist_half=half), want, rtol=0, atol=1e-15)
