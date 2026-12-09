"""Closed-form tests of --static-swing (_static_swing) and its flag checks.

w = F[b - c s] (a1 kap + b1 conj(kap) + a2 kap^2 + b2 conj(kap)^2), c = <s, b> / <s, s> over the data portion,
F keeps |f| <= (1 + BETA) FS / SPS / 2 = 0.675 MHz. Named input: s a unit tone at 200 kHz, b = c0 s + d_in + d_out
with d_in a tone inside the band and d_out one outside. All tones are multiples of 10 kHz, so each sits on an FFT
bin of the 6500-sample burst and the three are orthogonal over the 5000-sample data portion: c = c0, F keeps d_in
exactly and removes d_out exactly.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import synth_dataset as sd

N = sd.BURST_LEN
n = np.arange(N)
COEF = {"co": (-0.5, 0.15), "ctr": (-0.25, 0.1), "co2": (4.5, -3.0), "ctr2": (8.5, -2.5)}
KAP = 0.047 * np.exp(0.7j)


def tone(f_hz, amp=1.0):
    return amp * np.exp(2j * np.pi * f_hz * n / sd.FS)


def multiplier(coef, kap):
    a1, b1, a2, b2 = (complex(*coef[k]) for k in ("co", "ctr", "co2", "ctr2"))
    return a1 * kap + b1 * np.conj(kap) + a2 * kap ** 2 + b2 * np.conj(kap) ** 2


def test_band_edge_value():
    # (1 + BETA) x symbol rate / 2: 1.35 x 1 MHz / 2
    assert sd.STATIC_SWING_BAND_HZ == pytest.approx(675e3, abs=1e-6)


def test_closed_form_tones():
    s = tone(200e3)
    d_in, d_out = tone(450e3, 0.1 + 0.05j), tone(1.2e6, 0.08)
    b = (1.7 - 0.4j) * s + d_in + d_out
    w = sd._static_swing(b, s, KAP, COEF)
    # w = d_in x (a1 kap + b1 conj kap + a2 kap^2 + b2 conj kap^2); atol: float64 FFT round trip on 6500 points, ~1e-15
    np.testing.assert_allclose(w, d_in * multiplier(COEF, KAP), rtol=0, atol=1e-13)


@pytest.mark.parametrize("f_hz, kept", [(670e3, True), (680e3, False), (-670e3, True), (-680e3, False)])
def test_band_edge(f_hz, kept):
    s = tone(200e3)
    d = tone(f_hz, 0.1)
    w = sd._static_swing(s + d, s, KAP, COEF)
    # inside the band w = d x multiplier, outside w = 0; atol as above
    np.testing.assert_allclose(w, d * multiplier(COEF, KAP) if kept else 0 * d, rtol=0, atol=1e-13)


def test_gain_fitted_on_data_portion_only():
    # a deviation that is zero on the data portion and in band does not move c: w = F[dev] x multiplier
    s = tone(200e3)
    dev = np.zeros(N, complex)
    dev[:sd.DATA_START] = 0.3                      # preamble-only offset: outside the data portion
    w = sd._static_swing(2.0 * s + dev, s, KAP, COEF)
    keep = np.abs(np.fft.fftfreq(N, 1 / sd.FS)) <= 675e3
    want = np.fft.ifft(np.fft.fft(dev) * keep) * multiplier(COEF, KAP)
    np.testing.assert_allclose(w, want, rtol=0, atol=1e-13)


def test_off_by_default():
    prof, _ = sd.profile_from_log("30BF779", "89_433", match_captures=False)
    assert "static_swing" not in prof


def test_on_reads_the_data_file():
    prof, _ = sd.profile_from_log("30BF779", "89_433", static_swing=True, match_captures=False)
    assert set(prof["static_swing"]) == {"co", "ctr", "co2", "ctr2"}


@pytest.mark.parametrize("kw", [{"iq_path_cubic": False}, {"pa_mod_full": True}, {"pa_mod": False}])
def test_stops_without_the_iq_path_block(kw):
    with pytest.raises(SystemExit, match="--static-swing needs the I/Q-path block"):
        sd.profile_from_log("30BF779", "89_433", static_swing=True, **kw, match_captures=False)


def test_stops_where_not_measured():
    with pytest.raises(SystemExit, match="--static-swing"):
        sd.profile_from_log("30BF779", "89_2400", static_swing=True, match_captures=False)
