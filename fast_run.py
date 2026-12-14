"""One capture run at once (2026-12-12): synth_dataset.synth_run's chain for examples/multi_session_bursts.py, built
from a few run waveforms instead of burst by burst. A 764-burst run in 0.38 to 0.50 s on one core, against 1.7 to 3.0 s
for synth_run (one performance core of an i9-14900, numpy 2.1.3); the bytes differ. About 150 ms of it is the noise:
about 20 million Gaussian draws (the noise before the receive filter and the floor after it, independent) and one
inverse FFT over the capture.

The model is synth_run's on the blocks of that chain (check() names any other block and stops). It rests on one fact:
the PA is memoryless and turns with its input's phase, A(x e^(j phi)) = A(x) e^(j phi), so every burst of a run is the
run's one PA output times its phase-noise phasor. The gain-89 terms (the I/Q-path term at 89_433, the cubic swing and
the data gain step at 89_915) and the leak's PA cross terms are run waveforms with per-burst coefficients.
  - The main waveforms (the PA output, as harmonics of the 89_915 swing, and the 89_433 I/Q-path term) are built per
    burst as synth_run orders it: the burst's source times its own phase noise, then the ISI, ripple, clock delay and
    receive filter, one FFT each way per burst. The edge truncations of synth_run's per-burst 'same' convolutions come
    from the tables below.
  - The small waveforms (the tap swing, the data step, the leak's PA cross terms) go once through the ISI and ripple
    (synth_run's own operations), the clock delay and the receive filter, and take the phase noise as a phasor after
    them.
  - The carrier offset is exact (the delay and receive filter are shifted by it); the spur is one phasor per sample.

Where the result differs from synth_run beyond rounding (tests/test_fast_run.py measures each against synth_run; the
largest, the delay table, -78 to -80 dB of the burst in the worst burst on the four configs):
  - the clock delay from N_DELAYS + 1 delays, linear between neighbours
  - the receiver spur's phase after the receive filter, not before it
  - the small waveforms' phase noise after the filters (above): at the profiles' phase noise it moves the median
    difference by 0.5 dB at most; with 10 dB more phase noise by 2.7 dB at 89_915, 0.6 dB at the other three
  - the leak's PA cross terms to first order in the leak (the second order is about the leak squared, -110 dBc)
  - the 89_915 cubic swing as harmonics |k| <= HARMONICS of its phasor
  - the leak and the receiver DC through the receive filter as steady tones (with the spur)
  - the noise: one stationary process with the receive filter's power response (circulant), scaled per slot; the
    post-filter floor gated by the run's first burst's envelope; both from an SFC64 stream seeded from the run's
    substream "fast_noise" (synth_dataset._RNG_TAGS), so the run's own stream does not move
  - the phase-noise process at scipy.fft.next_fast_len of synth_run's length (exact_pn_length: synth_run's length,
    the same realisation; for the tests)
The run's parameters are drawn in synth_run's order from the same stream, so p is synth_run's p for the same rng.
"""
import functools
import warnings

import numpy as np
import scipy.fft as sfft
import scipy.signal

import rx_spur
import synth_dataset as sd

N_DELAYS = 16               # clock-delay table: N_DELAYS + 1 delays over -0.5 .. 0.5 sample
HARMONICS = 2               # 89_915 cubic swing: harmonics -2 .. 2 of its phasor
SWING_ANGLES = 16           # the swing sampled at this many phasor angles for its harmonics
PRUNE = 1e-5                # a run waveform below this (-100 dB of the burst) at every burst is left out
BLOCK = 8192                # FFT size of a burst's block
OFF = 845                   # block samples before the burst (a multiple of SPS, past every filter's reach)
USE = 8190                  # block samples kept: 1638 whole symbols
CLOCK_TAPS = 25             # synth_run's clock delay: add_symbol_clock_phase(method="fir", N_taps=25)

OFF_KEYS = ("hw_image", "hw_swing", "hw_frame", "leak_lattice", "inburst_leak", "static_swing", "pa_mod_inband",
            "pa_mod_shaped", "pa_mod_broadband", "settling_shape", "channel", "pn_sample_rate", "leak_pn",
            "rx_noise_fir", "gap_zero", "leak_tail_cal", "iq_before_pa", "iq_after_pa", "leak_after_pa")


def check(prof: dict, var: dict) -> None:
    """Stop on a block this module does not build."""
    bad = [k for k in OFF_KEYS if prof.get(k)]
    if prof.get("pn_far_db") is not None:
        bad.append("pn_far_db")
    if prof.get("pa_kind") != "cubic":
        bad.append(f"pa_kind {prof.get('pa_kind')!r}")
    if not prof.get("pn_continuous") or not prof.get("pn_curve"):
        bad.append("phase noise drawn per burst")
    if prof.get("pn_radial_pct", 0) > 0 or var.get("pn_radial_pct", {}).get("kind", "fixed") != "fixed":
        bad.append("radial filler")
    if var.get("isi_taps", {}).get("kind") in ("gauss", "pool"):
        bad.append("drawn ISI taps")
    if bad:
        raise ValueError("fast_run builds the chain of examples/multi_session_bursts.py only; not: " + ", ".join(bad))


def _lop(x: np.ndarray, taps: list, lags: list, rip: np.ndarray | None) -> np.ndarray:
    """The transmit-side linear blocks after the PA, as synth_run applies them: ISI, then the ripple FIR ('same')."""
    y = sd._isi_wave(x, taps, lags)
    return np.convolve(y, rip, mode="same") if rip is not None else y


def _shifted(h: np.ndarray, w: float) -> np.ndarray:
    """Taps h ('same' alignment), each times exp(-j w (k - centre)): h applied to x e^(j w n) is e^(j w n) times
    these taps applied to x."""
    c = (len(h) - 1) // 2
    return h * np.exp(-1j * w * (np.arange(len(h)) - c))


def _centred_fft(h: np.ndarray, w: float) -> np.ndarray:
    """FFT over BLOCK of _shifted(h, w) placed with its centre tap at index 0."""
    c = (len(h) - 1) // 2
    hp = np.zeros(BLOCK, complex)
    hp[(np.arange(len(h)) - c) % BLOCK] = _shifted(h, w)
    return np.fft.fft(hp)


def _clock_taps(d: float) -> np.ndarray:
    """add_symbol_clock_phase's windowed sinc for a fractional delay d (identity at 0)."""
    if d == 0:
        out = np.zeros(CLOCK_TAPS)
        out[CLOCK_TAPS // 2] = 1.0
        return out
    n = np.arange(-(CLOCK_TAPS - 1) // 2, CLOCK_TAPS // 2 + 1)
    h = np.sinc(n - d) * np.hamming(CLOCK_TAPS)
    return h / np.sum(h)


@functools.lru_cache(maxsize=8)
def _noise_shape(n: int, rx_key: str) -> np.ndarray:
    """|H| of the receive filter at the n frequencies of the n-point circle, float32 (computed once per n)."""
    h = np.asarray(sd._setting(rx_key), float)
    c = (len(h) - 1) // 2
    hp = np.zeros(n)
    hp[(np.arange(len(h)) - c) % n] = h
    return np.abs(sfft.fft(hp, workers=1)).astype(np.float32)


_WS: dict = {}


def _buf(name: str, shape: tuple, dtype) -> np.ndarray:
    """A work array kept between runs of one process (a fresh 40 MB array costs its page faults every run)."""
    a = _WS.get(name)
    if a is None or a.shape != shape or a.dtype != dtype:
        a = _WS[name] = np.empty(shape, dtype)
    return a


@functools.lru_cache(maxsize=4)
def _pn_amplitude(curve: tuple, n: int, fs: float) -> np.ndarray:
    """synth_dataset._pn_amplitude, kept per curve and length (a cell's runs share them)."""
    return sd._pn_amplitude([list(x) for x in curve], n, fs)


@functools.lru_cache(maxsize=4)
def _spur_stream(amps: tuple, phases: tuple, size: int) -> np.ndarray:
    """The receiver spur's phasor over a capture of size samples, complex64 (one per cell's spur)."""
    per = rx_spur.RX_SPUR_PERIOD
    one = np.exp(1j * rx_spur.rx_spur_phase(np.arange(per), list(amps), list(phases))).astype(np.complex64)
    return np.tile(one, -(-size // per))[:size]


def _rx_key(prof: dict) -> str:
    return {"flat-passband": "RX_FIR_FLAT", "tail": "RX_FIR_TAIL"}.get(str(prof.get("rx_fir")), "RX_FIR")


def synth_run_fast(prof: dict, var: dict, rng: np.random.Generator, state: dict, n_bursts: int,
                   data_symbols: np.ndarray | None = None, first_burst: int = 0, exact_pn_length: bool = False,
                   rx_out: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """One run, as synth_dataset.synth_run gives it for this chain (module docstring): (tx, rx, p).
    tx: (BURST_LEN,) complex64, the run's transmitted burst at unit data rms (every burst of the run carries it).
    rx: (n_bursts x BURST_SPACING,) complex64 at FS, the capture in the units of synth_run's rx (the data portion of a
    burst at about unit rms); burst j starts near sample j x BURST_SPACING, moved by the sampling clock.
    p: the run's drawn parameters, synth_run's keys and values for the same rng (truth_fields reads them).
    rx_out: a complex64 array of that shape to write rx into (a caller that copies what it keeps can pass the same
    one every run). exact_pn_length: draw the phase noise at synth_run's length (its realisation; slower)."""
    check(prof, var)
    S, L, DS, DE, FS, SPS = sd.BURST_SPACING, sd.BURST_LEN, sd.DATA_START, sd.DATA_END, sd.FS, sd.SPS
    fb = first_burst
    # ---- the run's draws, in synth_run's order
    p = {}
    for k, spec in var.items():
        if k in ("isi_taps", "pa_mod_phase_rad"):
            continue
        p[k], state[k] = sd.draw(spec, prof.get(k, 0.0), rng, state.get(k))
    p["cp0_samp"] = (p["cp0_samp"] + 0.5) % 1.0 - 0.5
    cfo_hz = p["ref_ppm"] * 1e-6 * prof["fc_hz"]
    if var.get("clock_mismatch_ppm", {}).get("kind", "derived") == "derived":
        mismatch = p["ref_ppm"] + prof["clock_offset_ppm"]
    else:
        mismatch = p["clock_mismatch_ppm"]
    p["clock_mismatch_ppm"] = mismatch
    advance = -mismatch * 1e-6 * S
    lags = prof["isi_taps"]["lags"]
    taps = [complex(a, b) for a, b in prof["isi_taps"]["c"]]
    if prof.get("isi_base") is not None:
        taps = list(sd._isi_taps_from_shift([complex(a, b) for a, b in prof["isi_base"]],
                                            p.get("isi_shift_khz", prof.get("isi_shift_khz", 0.0))))
    if prof.get("no_rx_dc"):
        p["rx_dc_frac"] = 0.0
    dc = p["rx_dc_frac"]
    data = sd.IDEAL[rng.integers(0, 4, sd.N_DATA)]
    if data_symbols is not None:
        data = np.asarray(data_symbols, complex)
        assert data.shape == (sd.N_DATA,), f"data_symbols must have {sd.N_DATA} symbols"
    grid = np.concatenate([sd.PREAMBLE, data, np.zeros(sd.N_TAIL, complex)])
    base = scipy.signal.upfirdn(sd.SRRC, grid, up=SPS)[sd.MF_DELAY:sd.MF_DELAY + L]
    tx = (base / np.sqrt(np.mean(np.abs(base[DS:DE]) ** 2))).astype(np.complex64)
    b_run = complex(p["pa_b_re"], p["pa_b_im"])
    b5_run = complex(prof.get("pa_b5_re", 0.0), prof.get("pa_b5_im", 0.0))
    bends = b_run != 0 or b5_run != 0
    base0 = base
    if bends and (prof.get("iq_inverse_cal") or not prof.get("iq_at_modulator")):
        mu, nu = sd._iq_mu_nu(sd.IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
        rho = sd._iq_inverse(nu / mu, base, b_run, b5_run)
        if rho is None:
            warnings.warn(f"{prof.get('radio')}/{prof.get('config')}: the PA (b {b_run:.4f}, b5 {b5_run:.4f}) "
                          f"bends too far for the inverse IQ calibration (image gain over {sd.IQ_INVERSE_MAX_GAIN:g}); "
                          "the stored image is applied as given at the modulator", stacklevel=2)
            rho = nu / mu
        p["iq_mod_image_re"], p["iq_mod_image_im"] = float(rho.real), float(rho.imag)
        base = mu * base + (mu * rho) * np.conj(base)
    else:
        base = sd.add_iq_imbalance(base, sd.IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
    t = np.arange(L, dtype=float) / L
    sets = [complex(a, b_) for a, b_ in prof.get("settling", [])]
    if prof.get("transient_shape") is not None:
        lv = p.get("transient_level_deg", prof.get("transient_level_deg", 0.0))
        sets = [lv * complex(a, b_) for a, b_ in prof["transient_shape"]]
    rip = (np.array([complex(a, b_) for a, b_ in prof["ripple_fir"]], dtype=np.complex128)
           if prof.get("ripple_fir") else None)
    ph_t = None
    if sets:
        g = 1.0 + sum(c * t ** (m + 1) for m, c in enumerate(sets))
        if prof.get("preamble_transient"):
            g = sd._splice_preamble(g, t, prof["preamble_transient"])
        base, base0, ph_t = base * g, base0 * g, np.angle(g)
    base = base / np.sqrt(np.mean(np.abs(base[DS:DE]) ** 2))
    base0 = base0 / np.sqrt(np.mean(np.abs(base0[DS:DE]) ** 2))
    pa_mod_phase = None
    if prof.get("pa_mod_enabled"):
        crng = sd._child_rng(rng, "pa_mod_phase")
        if var.get("pa_mod_phase_rad"):
            pa_mod_phase = sd.draw(var["pa_mod_phase_rad"], prof["pa_mod_phase_rad"], crng)[0]
        else:
            pa_mod_phase = float(crng.uniform(0, 2 * np.pi))
        p["pa_mod_phase_rad"] = pa_mod_phase
    mod_amp = None
    if pa_mod_phase is not None:
        mod_amp = prof["pa_mod"]["amp"]
        if prof.get("pa_mod_per_b"):
            absb = abs(b_run - complex(*prof.get("pa_b_quintic_shift", (0.0, 0.0))))
            if "amp" in prof["pa_mod"]["per_b"]:
                mod_amp = prof["pa_mod"]["per_b"]["amp"] * absb
            p["pa_mod_amp"] = mod_amp
    iqc = prof.get("iq_path_cubic") if pa_mod_phase is not None else None
    if iqc is not None:
        assert pa_mod_phase is not None and mod_amp is not None
        iqK = iqc["k3_per_amp"] * mod_amp
        iq0 = -iqK * np.exp(1j * pa_mod_phase)
        p["iq_path_c3_re"], p["iq_path_c3_im"] = float(iq0.real), float(iq0.imag)
        p["iq_path_s5_re"], p["iq_path_s5_im"] = iqc["s5"]
        p["iq_path_s5_env_re"], p["iq_path_s5_env_im"] = iqc.get("s5_env", (0.0, 0.0))
    slot, n_sym = S // SPS, sd.N_PRE + sd.N_DATA + sd.N_TAIL
    n_run = (n_bursts - 1) * slot + n_sym
    n_pn = n_run if exact_pn_length else sfft.next_fast_len(n_run, real=True)
    full = tuple((float(f), float(lv) + p["pn_level_db"]) for f, lv in prof["pn_curve"])
    pn_run = sd._pn_draw(_pn_amplitude(full, n_pn, FS / SPS), n_pn, sd._child_rng(rng, "pn_run"),
                         bool(prof.get("pn_nyquist_half")))[:n_run]
    leak_dbc, rx_key = p["lo_leak_dbc"], _rx_key(prof)
    h_rx = np.asarray(sd._setting(rx_key), float)
    retain = 0.8734 if rx_key == "RX_FIR" else float(np.sum(h_rx ** 2))
    # the noise's own substream (synth_dataset._RNG_TAGS "fast_noise"): the run's stream stays where it is
    noise_rng = np.random.Generator(np.random.SFC64(int(sd._child_rng(rng, "fast_noise").integers(2 ** 63))))

    # ---- run waveforms (burst coordinates, length L) and their per-burst coefficients
    pa_par = {"kind": "cubic", "b_re": p["pa_b_re"], "b_im": p["pa_b_im"], "b5": b5_run,
              "A": prof.get("pa_A", 1e6), "p": 3.0}
    P0 = sd._pa(base, pa_par)
    j_all = np.arange(n_bursts)
    rot = (np.exp(1j * (2 * np.pi * prof["pa_mod"]["freq_hz"] * (j_all + fb) * S / FS + pa_mod_phase))
           if pa_mod_phase is not None else None)
    U = (np.arange(L) >= DS).astype(float)                               # the data portion and after
    swing = rot is not None and "b" in sd._PA_MOD_MODE and iqc is None
    if swing:                               # Q(theta) of _swing_chain's cubic swing, as harmonics of theta
        db0 = (complex(*prof["pa_mod"]["b_swing"]) if prof.get("pa_mod_swing") else prof["pa_mod"]["b_amp"])
        db0 = complex(*db0) if isinstance(db0, (list, tuple)) else complex(db0)
        ang = 2 * np.pi * np.arange(SWING_ANGLES) / SWING_ANGLES
        Qs = []
        for a in ang:
            db = db0 * np.exp(1j * a)
            bm = sd._pa(base, dict(pa_par, b_re=pa_par["b_re"] + db.real, b_im=pa_par["b_im"] + db.imag))[DS:]
            q = P0.copy()
            q[DS:] = bm * (np.vdot(bm, P0[DS:]) / np.vdot(bm, bm))
            Qs.append(q)
        F = np.fft.fft(np.array(Qs), axis=0) / SWING_ANGLES          # F[k] = mean Q(a) e^(-j k a)
        kV = list(range(-HARMONICS, HARMONICS + 1))
        Fs = [F[k % SWING_ANGLES] for k in kV]
    else:
        Fs, kV = [P0], [0]
    V = [_lop(f, taps, lags, rip) for f in Fs]
    n_main = len(V)                         # the main waveforms: each burst built from them with its own phase noise
    if rot is not None and prof.get("pa_mod_swing") and "taps" in sd._PA_MOD_MODE:
        # _swing_chain's tap swing: the data portion through taps + s_d rot, i.e. rot U sum_d s_d shift(b, d) more
        sw = dict(zip(prof["pa_mod"]["tap_swing_lags"], prof["pa_mod"]["tap_swing"]))
        for f, k in zip(list(Fs), list(kV)):
            tsw = sum(complex(*sw.get(int(d), (0.0, 0.0))) * sd._shift_lin(f, -int(d) * SPS) for d in lags) * U
            V.append(np.convolve(tsw, rip, mode="same") if rip is not None else tsw)
            kV.append(k + 1)
    cV = (np.exp(1j * np.outer(np.angle(rot), kV)) if rot is not None
          else np.ones((n_bursts, 1)))                                  # (n, len(kV)): e^(j k theta_j)
    Vm = np.array(V)
    G = (Vm[:, DS:DE] @ Vm[:, DS:DE].conj().T) / (DE - DS)              # Gram over the data
    n_b = np.sqrt(np.einsum("jk,kl,jl->j", cV, G, cV.conj()).real)      # each burst's data rms (synth_run's _n)
    wave, coef = list(V), [cV / n_b[:, None]]
    main, src_m = list(range(n_main)), list(Fs)      # the main waveforms: their places in wave, their sources
    if iqc is not None:                     # the I/Q-path term (_iq_path_wave) with the LO phase taken out
        s0 = base0 * np.exp(-1j * ph_t) if ph_t is not None else base0
        a2s, c3w = np.abs(s0) ** 2, np.conj(s0) ** 3
        a2 = np.abs(base[DS:DE]) ** 2
        raw = base[DS:DE] * (1 + b_run * a2 + b5_run * a2 ** 2)
        gpa = np.sqrt(np.mean(a2) / np.mean(np.abs(raw) ** 2))
        rt = (np.exp(1j * ph_t) if ph_t is not None else 1.0) * gpa
        A = (complex(*iqc["c3"]) * c3w + complex(*iqc["c3_env"]) * a2s * c3w) * rt
        B = (complex(*iqc["s5"]) + complex(*iqc.get("s5_env", (0.0, 0.0))) * a2s) * s0 ** 5 * rt
        kap = -iqK * rot
        main += [len(wave), len(wave) + 1]
        src_m += [A, B]
        wave += [_lop(A, taps, lags, rip), _lop(B, taps, lags, rip)]
        coef += [(kap / n_b)[:, None], (np.conj(kap) / n_b)[:, None]]
    A_L = 10 ** (leak_dbc / 20.0)
    w_L = 2 * np.pi * prof.get("lo_leak_offset_hz", 0.0) / FS
    T = A_L * np.exp(1j * (p["leak_phase_rad"] + w_L * (j_all + fb) * S))     # the leak at each burst's start
    phbar = np.array([pn_run[j * slot:j * slot + n_sym].mean() for j in range(n_bursts)])
    if bends:                               # the leak's PA cross terms (_pa_leak_terms), first order in the leak
        u2 = np.abs(base) ** 2
        Cg = (1 + sum(taps)) * (np.sum(rip) if rip is not None else 1.0)
        e = np.exp(1j * w_L * np.arange(L))
        wave += [_lop((2 * b_run * u2 + 3 * b5_run * u2 ** 2) * e, taps, lags, rip),
                 _lop((b_run + 2 * b5_run * u2) * base ** 2 * np.conj(e), taps, lags, rip)]
        coef += [(T * np.exp(-1j * phbar) / Cg)[:, None], (np.conj(T) * np.exp(1j * phbar) / Cg)[:, None]]
    if rot is not None and "data" in sd._PA_MOD_MODE and iqc is None:    # the data gain step (_after_ripple)
        step = mod_amp * rot
        wave += [w * U for w in wave]
        coef += [c * step[:, None] for c in coef]
    X = np.array(wave)                                                  # (M, L)
    C = np.concatenate(coef, axis=1)                                    # (n, M)

    # ---- the noise budget (synth_run's), per burst from the Gram of all waveforms over the data
    snr = p["snr_db"]
    tot = 10 ** (-snr / 10.0) / retain
    eff = tot - 10 ** (leak_dbc / 10.0) - dc ** 2
    if eff < tot * 1e-3 and snr < sd.NOISE_FREE_SNR_DB:
        warnings.warn(f"{prof.get('radio')}/{prof.get('config')}: the leak ({leak_dbc:.1f} dBc) and receiver DC "
                      f"fill the null-tail SNR budget (snr_db {snr:.1f} dB), so the noise is cut to 1/1000 "
                      "of the budget. snr_db is the whole null tail (noise, leak and DC): lower it, or set it from "
                      "the noise and leak you want (examples/multi_session_bursts.py, tail_snr_db)", stacklevel=2)
    GX = (X[:, DS:DE] @ X[:, DS:DE].conj().T) / (DE - DS)
    p_data = np.einsum("jm,mn,jn->j", C, GX, C.conj()).real + A_L ** 2 + dc ** 2
    sig2 = p_data * max(eff, tot * 1e-3)                                # each slot's noise power before the filter
    # waveforms whose largest part in this run is below PRUNE of the burst's unit data rms are left out of the bursts
    keep = np.max(np.abs(C), axis=0) * np.sqrt(np.mean(np.abs(X) ** 2, axis=1)) >= PRUNE
    keep[main] = True
    cm = C[:, main].astype(np.complex64)
    main = (np.cumsum(keep) - 1)[main]
    X, C = X[keep], C[:, keep]

    # ---- clock: each burst's place and fractional delay
    tot_c = p["cp0_samp"] + advance * j_all
    frac = (tot_c + 0.5) % 1.0 - 0.5
    shift = np.rint(tot_c - frac).astype(int)
    pos = j_all * S + shift
    size = n_bursts * S
    if pos.min() < 0 or pos.max() >= size:
        j = int(np.flatnonzero((pos < 0) | (pos >= size))[0])
        raise SystemExit(f"burst {j} would start at sample {pos[j]}, outside the capture (0..{size - 1}): the clock "
                         f"offset has drifted the bursts by {shift[j]} samples. Use fewer bursts per run or a smaller "
                         "clock offset.")

    # ---- run waveforms through the receive filter and the clock delay, both shifted by the carrier offset (exact)
    w_c = 2 * np.pi * cfo_hz / FS
    Hrx = _centred_fft(h_rx, w_c)
    grid_d = -0.5 + np.arange(N_DELAYS + 1) / N_DELAYS
    Hd = np.array([_centred_fft(_clock_taps(d), w_c) for d in grid_d])  # (N_DELAYS + 1, BLOCK)
    Xp = np.zeros((len(X), BLOCK), complex)
    Xp[:, OFF:OFF + L] = X
    FX = np.fft.fft(Xp, axis=1) * Hrx                                   # (M, BLOCK)
    Y = np.ascontiguousarray(sfft.ifft((FX[None, :, :] * Hd[:, None, :]).astype(np.complex64), axis=2,
                                       workers=1)[:, :, :USE])
    # synth_run delays each burst on its own ('same'), dropping the delay's spill beyond the burst's 6500 samples:
    # take that spill (from the first and last CLOCK_TAPS // 2 samples) through the receive filter back out
    e_, R = CLOCK_TAPS // 2, (len(h_rx) - 1) // 2
    hd_all = np.array([_shifted(_clock_taps(d), w_c) for d in grid_d])          # (N_DELAYS + 1, 25)
    ii, tt = np.meshgrid(np.arange(e_), np.arange(e_), indexing="ij")
    Tb = np.where(tt >= ii, hd_all[:, np.clip(tt - ii, 0, CLOCK_TAPS - 1)], 0)  # spill at -12 .. -1 from X[:12]
    Ta = np.where(tt + 2 * e_ - ii <= CLOCK_TAPS - 1,
                  hd_all[:, np.clip(tt + 2 * e_ - ii, 0, CLOCK_TAPS - 1)], 0)  # at L .. L + 11 from X[L - 12:]
    Hb = np.zeros((e_, e_ + len(h_rx) - 1), complex)
    for i_ in range(e_):
        Hb[i_, i_:i_ + len(h_rx)] = _shifted(h_rx, w_c)
    Y[:, :, OFF - e_ - R:OFF - e_ - R + Hb.shape[1]] -= (np.einsum("mi,dit->dmt", X[:, :e_], Tb) @ Hb
                                                         ).astype(np.complex64)
    Y[:, :, OFF + L - R:OFF + L - R + Hb.shape[1]] -= (np.einsum("mi,dit->dmt", X[:, L - e_:], Ta) @ Hb
                                                       ).astype(np.complex64)
    # ---- the main waveforms burst by burst, as synth_run orders it: the burst's source times its own phase noise,
    # then the ISI, the ripple, the delay and the receive filter (one FFT each way); their edge truncations, which
    # synth_run's per-burst 'same' convolutions make, from the tables (main table less the same chain untruncated)
    Hbase = _centred_fft(rip, 0.0) if rip is not None else np.ones(BLOCK, complex)
    isi_k = np.zeros(BLOCK, complex)
    isi_k[0] = 1.0
    for c, d in zip(taps, lags):
        isi_k[(int(d) * SPS) % BLOCK] += c
    Hbase = Hbase * np.fft.fft(isi_k) * Hrx
    Fp = np.zeros((len(src_m), BLOCK), complex)
    Fp[:, OFF:OFF + L] = np.array(src_m)
    FF = np.fft.fft(Fp, axis=1) * Hbase
    Y[:, main] -= sfft.ifft((FF[None, :, :] * Hd[:, None, :]).astype(np.complex64), axis=2, workers=1)[:, :, :USE]
    # each burst's delay: linear between the two tabulated delays around it (the tables and the main path alike)
    fi = (frac + 0.5) * N_DELAYS
    i0 = np.minimum(fi.astype(int), N_DELAYS - 1)
    a = (fi - i0)[:, None]
    M_ = len(X)
    Cc = np.concatenate([C * (1 - a), C * a], axis=1).astype(np.complex64)     # (n, 2M)
    out = _buf("out", (n_bursts, USE), np.complex64)
    for i in np.unique(i0):
        js = np.flatnonzero(i0 == i)
        out[js] = Cc[js] @ Y[i:i + 2].reshape(2 * M_, USE)
    # the phase noise per sample of the burst (linear between symbols, the last value held), and over the block with
    # its edge values held outside the burst: the tables' waveforms take it as a phasor after the filters
    pk = pn_run[j_all[:, None] * slot + np.arange(n_sym)[None, :]]                # (n, 1300) at the symbols
    dpk = np.zeros(pk.shape, np.float32)
    dpk[:, :-1] = np.diff(pk, axis=1) / SPS
    pk = (pk - (2 * np.pi) * np.floor(pk * (1 / (2 * np.pi)))).astype(np.float32)
    ph5 = _buf("ph5", (n_bursts, SPS, n_sym), np.float32)                     # sample r of every symbol
    for r in range(SPS):
        np.multiply(dpk, np.float32(r), out=ph5[:, r])
        ph5[:, r] += pk
    e_pn = _buf("e_pn", (n_bursts, L), np.complex64)
    e_pn.real = np.cos(ph5, out=_buf("cs5", ph5.shape, np.float32)).transpose(0, 2, 1).reshape(n_bursts, L)
    e_pn.imag = np.sin(ph5, out=_buf("cs5", ph5.shape, np.float32)).transpose(0, 2, 1).reshape(n_bursts, L)
    w_pn = _buf("w_pn", (n_bursts, USE), np.complex64)
    w_pn[:, OFF:OFF + L] = e_pn
    w_pn[:, :OFF] = e_pn[:, :1]
    w_pn[:, OFF + L:] = e_pn[:, -1:]
    out *= w_pn
    src = _buf("src", (n_bursts, BLOCK), np.complex64)
    src[:, :OFF] = 0
    src[:, OFF + L:] = 0
    body = src[:, OFF:OFF + L]
    for k_, f in enumerate(src_m):          # one outer product per main waveform (a product with inner size 1 is slow)
        if k_ == 0:
            np.multiply(cm[:, :1], f.astype(np.complex64)[None, :], out=body)
        else:
            body += cm[:, k_:k_ + 1] * f.astype(np.complex64)[None, :]
    body *= e_pn
    S_ = sfft.fft(src, axis=1, workers=1, overwrite_x=True)
    Hb64 = (Hbase[None, :] * Hd).astype(np.complex64)                       # (N_DELAYS + 1, BLOCK)
    for i in np.unique(i0):
        js = np.flatnonzero(i0 == i)
        S_[js] *= (1 - a[js]).astype(np.float32) * Hb64[i] + a[js].astype(np.float32) * Hb64[i + 1]
    out += sfft.ifft(S_, axis=1, workers=1, overwrite_x=True)[:, :USE]

    # ---- carrier offset (exact: the filters above were shifted by it) and receiver spur, one phasor per sample
    out *= np.exp(1j * (p["phi0_rad"] + w_c * ((j_all + fb) * S - OFF))).astype(np.complex64)[:, None]
    out *= np.exp(1j * w_c * np.arange(USE)).astype(np.complex64)[None, :]
    if prof.get("rx_spur_enabled"):
        per = rx_spur.RX_SPUR_PERIOD
        sp = _spur_stream(tuple(prof["rx_spur"]["amps_rad"]), tuple(prof["rx_spur"]["phases_rad"]), USE + per)
        out *= np.lib.stride_tricks.sliding_window_view(sp, USE)[(pos - OFF) % per]   # each burst's window

    # ---- the stream: leak and receiver DC (steady tones through the filter), the bursts, the noise, the floor
    w_lc = w_L + w_c
    k = np.arange(len(h_rx)) - (len(h_rx) - 1) // 2
    H_L = complex(np.sum(h_rx * np.exp(-1j * w_lc * k)))
    # (the burst's clock delay turns the leak by -w frac; the gap after it is not delayed: 25 of 6525 samples)
    lead = (A_L * H_L * np.exp(1j * (p["leak_phase_rad"] + p["phi0_rad"]
                                     + w_lc * ((j_all + fb) * S - shift - frac)))).astype(np.complex64)
    rx = rx_out if rx_out is not None else np.empty(size, np.complex64)
    if rx.shape != (size,) or rx.dtype != np.complex64:
        raise ValueError(f"rx_out must be complex64 of shape ({size},)")
    np.multiply(lead[:, None], np.exp(1j * w_lc * np.arange(S)).astype(np.complex64)[None, :],
                out=rx.reshape(n_bursts, S))
    rx += np.complex64(dc * np.exp(1j * p["dc_phase_rad"]))
    if prof.get("rx_spur_enabled"):                                     # the spur on the leak and the DC too
        rx *= _spur_stream(tuple(prof["rx_spur"]["amps_rad"]), tuple(prof["rx_spur"]["phases_rad"]), size)
    for j in range(n_bursts):
        s0_, s1_ = pos[j] - OFF, pos[j] - OFF + USE
        a0, a1 = max(s0_, 0), min(s1_, size)
        rx[a0:a1] += out[j, a0 - s0_:a1 - s0_]
    # noise: white of power sig2 per slot through the receive filter. One stationary process with the filter's power
    # response on a circle longer than the capture (complex normals times |H|, one inverse FFT: E|x|^2 = 2 sum h^2 / n),
    # scaled per slot
    n_c = sfft.next_fast_len(size + len(h_rx))
    spec = noise_rng.standard_normal(out=_buf("spec", (2 * n_c,), np.float32), dtype=np.float32).view(np.complex64)
    spec *= _noise_shape(n_c, rx_key)
    xn = sfft.ifft(spec, workers=1, overwrite_x=True)[:size]
    xn.reshape(n_bursts, S)[:] *= np.sqrt(sig2 * n_c / 2.0).astype(np.float32)[:, None]
    rx += xn
    # the floor after the filter, gated by the transmit envelope (synth_run's gate, from the first burst)
    fl = 0.0 if prof.get("rx_floor_off") else 10 ** (-snr / 10.0) * 10 ** (sd.RX_FLOOR_DBC / 10.0)
    if fl > 0:
        b0 = X.T @ C[0] + A_L * np.exp(1j * (p["leak_phase_rad"] + w_L * (np.arange(L) + fb * S))) \
            + dc * np.exp(1j * p["dc_phase_rad"])
        env = np.convolve(np.abs(b0) ** 2, np.ones(SPS) / SPS, mode="same")
        gate0 = (np.sqrt(env / max(float(np.mean(env[DS:DE])), 1e-30)) * np.sqrt(fl / 2.0)).astype(np.float32)
        gate = _buf("gate", (size,), np.float32)
        gate.fill(0)
        for j in range(n_bursts):
            n_ = min(L, size - pos[j])
            gate[pos[j]:pos[j] + n_] = gate0[:n_]
        fz = noise_rng.standard_normal(out=_buf("fz", (2 * size,), np.float32), dtype=np.float32).view(np.complex64)
        fz *= gate
        rx += fz
    return tx, rx, p
