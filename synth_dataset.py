"""Multi-run synthetic capture generator: device profile + variation spec -> SigMF.

A profile holds one radio's measured impairments (from the characterisation log
and the fitted data files). A variation spec says how each parameter is redrawn
per run. The output uses the real capture layout, so the same analysis code
reads real and synthetic data.

Variation kinds (see draw()):

    {'kind': 'fixed'}                      hold at the profile value
    {'kind': 'gauss',   'sd': x}           Normal about it (or about 'mu')
    {'kind': 'uniform', 'lo': a, 'hi': b}  Uniform
    {'kind': 'ar1',     'sd': x, 'phi': p} Gaussian that wanders across runs
    mixture, quantile, scipy               see draw()

By default the spec is fingerprint-only: device-fixed impairments stay per
radio and the rest are drawn from the fleet (_fleet_nuisance).

Run:  python synth_dataset.py --radio 30BF7B6 --config 77_433 --runs 50
      python synth_dataset.py --radio 30BF7B6 --dry-run      # profile only
"""
from __future__ import annotations

import argparse
import contextlib
import functools as _ft
import hashlib
import io
import json
import os
import re
import sys
import warnings
import zlib
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.signal

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "PA_modelling_with_GMP"))
from cel_signal_gen_lib.core.filter_design import srrc_design
from cel_signal_gen_lib.impairments.hardware import (
    add_cfo, add_iq_imbalance, add_symbol_clock_phase,
    add_decimation_filter, add_pa_nonlinearity)
from cel_signal_gen_lib.impairments.channel import add_awgn_snr
import channel_bank as _chb                                         # NumPy only
from rx_spur import add_rx_spur

# ── waveform geometry (matches the capture campaign) ────────────────────────
FS, SPS, BETA, SPAN = 5e6, 5, 0.35, 10
N_PRE, N_DATA, N_TAIL = 100, 1000, 200
BURST_LEN = (N_PRE + N_DATA + N_TAIL) * SPS
BURST_SPACING = 6525
# Unused; kept for scripts that import them. The receive filter in use is RX_FIR.
RX_BANDWIDTH = 3.75e6
RX_STOP_DB = 80.0


def _flat_passband(h, fs=5e6, f_flat=0.9e6, nfft=1 << 16):
    """The filter with its passband magnitude divided out up to f_flat (held
    beyond), so the stopband is unchanged.

    For fits that already contain the filter's passband rise (+0.42 dB at 500
    kHz, the elliptic's own ripple): applying the full filter on top would count
    it twice. Beyond f_flat it keeps the elliptic's ripple (-0.9 dB at 1.3-1.5
    MHz), which the real regrowth does not show. Same definition as
    analysis_scripts/bb60_eq.py."""
    c = (len(h) - 1) // 2
    H = np.fft.fft(np.roll(np.r_[h, np.zeros(nfft - len(h))], -c))
    f = np.fft.fftfreq(nfft, 1 / fs)
    m = np.abs(H) / np.abs(H[0])
    edge = np.interp(f_flat, f[:nfft // 2], m[:nfft // 2])
    g = np.real(np.fft.ifft(H / np.where(np.abs(f) <= f_flat, m, edge)))
    return np.roll(g, c)[:len(h)]


# Additive Gaussian floor after the filter, dB relative to the in-band noise.
# An empirical constant that matches the real far-band level; not a quantiser
# model, and its mechanism is open.
RX_FLOOR_DBC = -45.0
CHUNK_SAMPLES = 250000       # the real BB60 writer's annotation chunk
DATA_START, DATA_END = N_PRE * SPS, (N_PRE + N_DATA) * SPS
IDEAL = np.exp(1j * (np.pi / 4 + np.pi / 2 * np.arange(4)))

# Zadoff-Chu preamble, as the real transmitter sends it: root 1 (the YAML's 25
# is not coprime with 100, so the TX code falls back to 1) and the even-length
# n^2 form. Correlates 0.997 with a real TX preamble.
_ZC_N, _ZC_ROOT = 100, 1
_zc_n = np.arange(_ZC_N)
PREAMBLE = np.exp(-1j * np.pi * _ZC_ROOT * _zc_n * _zc_n / _ZC_N)
SRRC = srrc_design(SPS, SPAN, BETA)
MF_DELAY = len(SRRC) // 2

# ── Data folder, file paths and receive filters, read at first use ──────────
# SG_DATA_DIR swaps the whole data folder (e.g. a refit on training sessions only), and each
# file's own SG_*_FILE override applies on top. They are read when used, not at import, so
# setting the environment after `import synth_dataset` takes effect, and the builder's worker
# processes, which inherit the environment, see the same values. A script may also assign one
# (sd.TAPS = path): an assigned value wins over the environment. Outside readers get each one
# as a module attribute (sd.TAPS, sd.LOG, sd.RX_FIR, ...), through __getattr__ below. The
# filters are cached per version of their file and handed out read-only.
def _data_path(env, name):
    return Path(os.environ.get(env, str(_setting("DATA") / name)))


def _file_key(path):
    """(path, mtime_ns, size), or (path, None, None) for a missing file."""
    path = Path(path)
    try:
        st = path.stat()
    except FileNotFoundError:
        return path, None, None
    return path, st.st_mtime_ns, st.st_size


@_ft.lru_cache(maxsize=None)
def _npy_at(path, mtime_ns, size):
    if mtime_ns is None:
        return None
    a = np.load(path)
    a.setflags(write=False)
    return a


@_ft.lru_cache(maxsize=None)
def _flat_at(path, mtime_ns, size):
    a = _flat_passband(_npy_at(path, mtime_ns, size))
    a.setflags(write=False)
    return a


def _rx_fir_key():
    k = _file_key(_setting("DATA") / "bb60_rx_fir_5msps_n10.npy")
    if k[1] is None:
        raise SystemExit(f"data file {k[0].name} is missing (looked in {k[0].parent}). The generator "
                         "needs it for the default signal chain; check SG_DATA_DIR.")
    return k


def _rx_fir_flat():
    g = globals()
    if "RX_FIR" in g:                       # a script's own RX_FIR
        return _flat_passband(g["RX_FIR"])
    return _flat_at(*_rx_fir_key())


_SETTINGS = {
    "DATA": lambda: Path(os.environ.get("SG_DATA_DIR", str(BASE / "data"))),
    "LOG": lambda: _setting("DATA") / "radio_characterisation.json",
    # ISI taps, PA and transient fits per radio/config; SG_TAPS_FILE points at another file
    # (the fitting scripts use it so a subset fit does not overwrite the shipped one)
    "TAPS": lambda: _data_path("SG_TAPS_FILE", "isi_taps.json"),
    # channel banks sit beside this script, not under SG_DATA_DIR, so an older data folder
    # still finds them
    "CHANNEL_DIR": lambda: Path(os.environ.get("SG_CHANNEL_DIR", str(BASE / "data" / "channels"))),
    # Measured settling shape (phase only, degrees, mean-removed over the data
    # portion), used only for the (radio, config) pairs listed in the file's
    # applies_to block; everywhere else the fitted cubic is used. Interpolated
    # linearly, end values held. SG_SHAPE_FILE overrides the path.
    "SHAPE_FILE": lambda: _data_path("SG_SHAPE_FILE", "srrc_settling_shape_for_generator.json"),
    "RIPPLE_FILE": lambda: _data_path("SG_RIPPLE_FILE", "srrc_ripple_per_config.json"),
    "PREAMBLE_FILE": lambda: _data_path("SG_PREAMBLE_FILE", "srrc_preamble_transient.json"),
    "PN_CURVES_FILE": lambda: _data_path("SG_PN_CURVES_FILE", "pn_curves.json"),
    # --pn-sample-rate: curves to the sample-rate Nyquist, drawn at the sample rate (fit_pn_curve.py)
    "PN_CURVES_FS_FILE": lambda: _data_path("SG_PN_CURVES_FS_FILE", "pn_curves_fs.json"),
    "RX_SPUR_FILE": lambda: _data_path("SG_RX_SPUR_FILE", "rx_spur.json"),
    "PA_MOD_FILE": lambda: _data_path("SG_PA_MOD_FILE", "pa_gain_mod.json"),
    "LEAK_FILE": lambda: _data_path("SG_LEAK_FILE", "lo_leakage.json"),
    # BB60 receive (anti-alias) filter: an order-10 elliptic fitted to the measured
    # response (the receiver's quiet-region PSD), realised as a 601-tap zero-phase
    # FIR and applied once. The elliptic keeps the flat ~-75 dB stopband shelf the
    # real receiver shows; zero phase adds no in-band distortion the ISI taps would
    # have to explain. Fit: rms 1.97 dB across bands. Its passband rise (+0.42 dB at
    # 500 kHz) is the elliptic's 1 dB equal ripple: real null-tail noise is flat
    # there. Used for the signal only by data fitted with the passband divided out
    # ("_bb60_equalised") or with --bb60-passband; the shipped data use RX_FIR_TAIL.
    "RX_FIR": lambda: _npy_at(*_rx_fir_key()),
    # RX_FIR with its passband divided out (_flat_passband), for fits that already hold it
    "RX_FIR_FLAT": _rx_fir_flat,
    # --rx-tail-fir: the filter the AWGN goes through, a zero-phase 601-tap FIR with the real null-tail
    # noise spectrum of the July captures (flat to 1.7 MHz, -1.7 dB at 1.80, -8.4 at 1.90, -24.8 at 2.00,
    # -63 at 2.10 MHz; the four gain-89 / gain-77 configs agree within 0.3 dB), RX_FIR's stopband beyond
    # 2.15 MHz. Through RX_FIR the noise sits 0.9 dB high at 0.8-1.0 MHz and cuts off ~0.15 MHz late
    # against the real tails. The signal goes through whichever filter the ripple file says its fits
    # were made with ("_fit_rx": "tail" -> this one, signal and noise alike).
    # None if its file is missing.
    "RX_FIR_TAIL": lambda: _npy_at(*_file_key(_setting("DATA") / "bb60_rx_fir_tail_5msps.npy")),
    "SG_SUBSET": lambda: _sg_subset(),
}


def _setting(name):
    """One of _SETTINGS: a value a script assigned to the module, else read now."""
    g = globals()
    return g[name] if name in g else _SETTINGS[name]()


def __getattr__(name):                      # sd.TAPS etc. for outside readers (PEP 562)
    if name in _SETTINGS:
        return _SETTINGS[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_SETTINGS))



def _sg_subset():
    """SG_RUN_SUBSET (shared with the fitting scripts): a JSON file listing run numbers, so
    only those real runs are used; None without it."""
    p = os.environ.get("SG_RUN_SUBSET")
    if not p:
        return None
    return {f"run_{int(n):03d}" for n in json.loads(Path(p).read_text())}



def _load_versioned(path, fmt, key="format_version", why="", optional=False):
    """A versioned JSON data file, parsed once per version of the file (a script that
    rewrites it and reads it back in the same process gets the new content). A missing
    file raises, since the generator would otherwise run an older chain without saying
    so; optional=True (files read only by an opt-in) returns None instead. A different
    format version raises (`why` is appended)."""
    path = Path(path)
    if not path.exists():
        if optional:
            return None
        raise SystemExit(f"data file {path.name} is missing (looked in {path.parent}). The generator "
                         "needs it for the default signal chain; check SG_DATA_DIR or the SG_*_FILE "
                         "override that points here.")
    st = path.stat()
    return _load_versioned_at(path, st.st_mtime_ns, st.st_size, fmt, key, why)


@_ft.lru_cache(maxsize=None)
def _load_versioned_at(path, mtime_ns, size, fmt, key, why):
    d = json.loads(path.read_text())
    if d.get(key) != fmt:
        raise SystemExit(f"{path.name}: format_version is {d.get(key)!r}, this generator "
                         f"expects {fmt}.{(' ' + why) if why else ''}")
    return d


# --channel: propagation channel tap banks (channel_bank.py / make_channel_bank.py, Sionna TDL at the
# capture rate). Looked up beside this script, not under SG_DATA_DIR, so an older data folder still
# finds them. A name is either a path or the short form "tdla_300ns" -> chan_tdla_300ns_5msps.npz.


@_ft.lru_cache(maxsize=None)
def _channel_bank(name):
    """The tap bank for a --channel name (cached)."""
    cand = [Path(name), _setting("CHANNEL_DIR") / name, _setting("CHANNEL_DIR") / f"chan_{name}_5msps.npz"]
    path = next((c for c in cand if c.is_file()), None)
    if path is None:
        have = sorted(p.stem for p in _setting("CHANNEL_DIR").glob("chan_*.npz"))
        raise SystemExit(f"--channel {name}: no such bank in {_setting('CHANNEL_DIR')} (have: {', '.join(have)})")
    bank = _chb.load_bank(path)
    if abs(float(bank["fs"]) - FS) > 1e-6 * FS:
        raise SystemExit(f"--channel {name}: bank is at {bank['fs'] / 1e6:g} MS/s, the generator at {FS / 1e6:g}")
    # the resolved file, recorded in the profile so a run traces to its bank (SG_CHANNEL_DIR)
    # (relative to the repository when it is the shipped one, so profiles carry no local path)
    _rp = path.resolve()
    bank["path"] = (_rp.relative_to(BASE.resolve()).as_posix()
                    if _rp.is_relative_to(BASE.resolve()) else str(_rp))
    return bank


def _as_bool(x):
    """A flag given as a bool, a number or a string ('0'/'1', 'true'/'false', 'yes'/'no')."""
    if isinstance(x, str):
        s = x.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off", ""):
            return False
        raise ValueError(f"not a boolean: {x!r}")
    return bool(x)


def _opt_in_json(name, flag):
    """An opt-in's data file. A missing file raises: a silent fallback would leave the
    flag doing nothing."""
    path = _setting("DATA") / name
    if not path.exists():
        raise SystemExit(f"{flag}: data/{name} is missing (data folder {_setting('DATA')})")
    return json.loads(path.read_text())


# Bump only after re-reading the file and re-checking the routing: a format
# change otherwise fails silently (falls back to the cubic).
SHAPE_FORMAT = 4

# ── Common-mode band ripple, per config ─────────────────────────────────────
# What taps + PA leave of the tx->rx response, pooled across radios
# (fit_ripple.py), so it carries no per-radio identity. It must be used with
# the taps fitted alongside it ('ripple_fit'); taps fitted without it already
# contain part of the band shape, so the generator raises if that block is
# missing.
RIPPLE_FORMAT = 1


# ── Burst transient over the preamble, per config ───────────────────────────
# The settling cubic is fitted on the data portion only; over the preamble the
# measured fleet profile is used instead (measure_preamble_transient.py),
# spliced in by _splice_preamble. --cubic-preamble extrapolates the cubic.
PREAMBLE_FORMAT = 1


def _preamble_transient(cfg_dir):
    """{"t", "phi_deg"} for this config, or None if the file has none for it."""
    d = _load_versioned(_setting("PREAMBLE_FILE"), PREAMBLE_FORMAT)
    c = d["configs"].get(cfg_dir)
    return None if c is None else {"t": d["t"], "phi_deg": c["phi_deg"]}


def _splice_preamble(g, t, pt, blend=100):
    """Replace the cubic's extrapolated preamble by the measured profile.

    Phase: the fleet profile, referenced to the data-portion mean of this
    burst's cubic (as measured), not rescaled per radio. The last `blend`
    preamble samples ramp onto the cubic, so there is no step. Magnitude: held
    at its value at the first data sample."""
    i0 = DATA_START
    phi = np.unwrap(np.angle(g))
    P = np.deg2rad(np.interp(t, np.asarray(pt["t"]), np.asarray(pt["phi_deg"])))
    new = np.mean(phi[DATA_START:DATA_END]) + P[:i0]
    w = np.clip((np.arange(i0) - (i0 - blend)) / blend, 0.0, 1.0)
    new = new + w * (phi[i0] - new[-1])
    out = g.copy()
    out[:i0] = np.abs(g[i0]) * np.exp(1j * new)
    return out


def _transient_basis():
    """Mean-removed cubic basis over the data portion, where the transient is
    fitted (the main tap absorbs a constant, so the mean is not identified)."""
    t = np.arange(DATA_START, DATA_END, dtype=float) / BURST_LEN
    P = np.stack([t, t ** 2, t ** 3], 1)
    return P - P.mean(0)


@_ft.lru_cache(maxsize=32)
def _transient_shape_cached(taps_path, cfg_dir, src):
    C = []
    for k, tp in json.loads(Path(taps_path).read_text()).items():
        b = tp.get(src) if src else tp
        if k.endswith(f"/{cfg_dir}") and isinstance(b, dict) and b.get("settling"):
            C.append([complex(a, c) for a, c in b["settling"]])
    if len(C) < 3:
        return None
    C = np.array(C)
    Pm = _transient_basis()
    _, R = np.linalg.qr(Pm)
    U, _, _ = np.linalg.svd(R @ C.T, full_matrices=False)
    s = np.linalg.solve(R, U[:, 0])
    s = s / np.sqrt(np.mean(np.abs(Pm @ s) ** 2)) * np.deg2rad(1.0)     # 1 deg rms
    A = (np.conj(Pm @ s) @ (Pm @ C.T)) / np.vdot(Pm @ s, Pm @ s)
    return tuple(s * np.exp(1j * np.angle(A.mean())))                   # fleet level real, > 0


def _transient_shape(cfg_dir, src):
    """Fleet shape of the burst transient for this config.

    The transient is g(t) = 1 + level_deg * s(t), t = sample / BURST_LEN, with
    s(t) a complex cubic shared by the fleet (normalised to 1 deg rms over the
    data portion) and level_deg the radio's size. Reproduces each radio's own
    cubic to a median 3-13 % of its size. Computed from the taps file in use.
    Returns 3 complex coefficients, or None (fewer than 3 radios).
    --full-transient uses each radio's own cubic instead."""
    return _transient_shape_cached(str(_setting("TAPS")), cfg_dir, src)


def _transient_level(settling, shape):
    """The radio's level: its fitted cubic projected onto the fleet shape (deg)."""
    Pm = _transient_basis()
    gs, gr = Pm @ np.asarray(shape), Pm @ np.array([complex(a, b) for a, b in settling])
    return float((np.vdot(gs, gr) / np.vdot(gs, gs)).real)


@_ft.lru_cache(maxsize=32)
def _transient_fleet_cached(taps_path, cfg_dir, src):
    shape = _transient_shape_cached(taps_path, cfg_dir, src)
    if shape is None:
        return None
    lv = []
    for k, tp in json.loads(Path(taps_path).read_text()).items():
        b = tp.get(src) if src else tp
        if k.endswith(f"/{cfg_dir}") and isinstance(b, dict) and b.get("settling"):
            lv.append(_transient_level(b["settling"], shape))
    return float(np.mean(lv)), float(np.std(lv, ddof=1))


def _transient_fleet(cfg_dir, src):
    """(mean, sd) of the transient level over the fleet (deg). The level does not
    follow the radio from one capture session to the next (r ~ 0 across sessions,
    generalisation_work/session_drift.py), so fingerprint-only draws it per run."""
    return _transient_fleet_cached(str(_setting("TAPS")), cfg_dir, src)


ISI_LAGS = [-1, 1]


@_ft.lru_cache(maxsize=32)
def _isi_base_cached(taps_path, cfg_dir, src):
    C, names = [], []
    for k, tp in sorted(json.loads(Path(taps_path).read_text()).items()):
        b = tp.get(src) if src else tp
        if (k.endswith(f"/{cfg_dir}") and isinstance(b, dict) and b.get("c_inject")
                and list(b.get("lags", tp.get("lags", []))) == ISI_LAGS):
            C.append([complex(a, c) for a, c in b["c_inject"]])
            names.append(k.split("/")[0])
    if len(C) < 3:
        return None
    C, k = np.array(C), np.array(ISI_LAGS)
    A = C.mean(0)
    grid = np.deg2rad(np.linspace(-90, 90, 3601))           # 0.05 deg steps
    E = np.exp(-1j * np.outer(grid, k))                     # (grid, lags)
    for _ in range(30):                                     # alternate: shifts, then A
        d = grid[np.argmin(np.abs(C[:, None, :] - A[None, None, :] * E[None]) ** 2 @ np.ones(len(k)), axis=1)]
        A = np.mean(C * np.exp(1j * np.outer(d, k)), 0)
    khz = -np.degrees(d) / 360.0 * (FS / SPS) / 1e3         # + = response moves UP
    off = khz.mean()                                        # centre the shifts on 0
    A = A * np.exp(1j * k * 2 * np.pi * off * 1e3 / (FS / SPS))   # A at shift = off
    return tuple(A), float(np.std(khz)), dict(zip(names, (khz - off).tolist()))


def _isi_base(cfg_dir, src):
    """The post-PA linear block as a fleet response slid in frequency.

    Two taps at -1, +1 symbol give a ripple with a 1 MHz period. Each radio's
    taps are one fleet pair A shifted in frequency: c_k = A_k exp(j k 2pi f/Rs),
    f = isi_shift_khz (positive moves the response up). This explains 94-99 %
    of the radio-to-radio variance; the shift follows the capture session.
    Computed from the taps file in use. Returns (A, fleet sd of the shift in
    kHz, {radio: shift}) or None. --raw-taps uses each radio's own taps."""
    return _isi_base_cached(str(_setting("TAPS")), cfg_dir, src)


def _isi_taps_from_shift(base, shift_khz):
    k = np.array(ISI_LAGS)
    return np.asarray(base) * np.exp(1j * k * 2 * np.pi * shift_khz * 1e3 / (FS / SPS))


def _ripple_fir(cfg_dir):
    """Complex FIR for this config's ripple, or None if the file has none for it."""
    d = _load_versioned(_setting("RIPPLE_FILE"), RIPPLE_FORMAT, key="_format_version",
                        why="The FIR convention or band may have changed; refusing to "
                            "inject a curve written for a different contract.")
    c = d["configs"].get(cfg_dir)
    if c is None:
        return None
    return np.array([complex(a, b) for a, b in c["fir"]], dtype=np.complex128)

# ── Phase noise: one curve per radio/config ────────────────────────────────
# S_phi(f), 1.5 Hz to 500 kHz, drawn as one continuous process per run, so
# bursts share the slow LO wander. Fitted (fit_pn_curve.py) to the in-burst
# symbol deviation (per radio) and the burst-to-burst preamble phase (fleet-
# common below ~200 Hz). --per-burst-pn: the older per-burst mask.
PN_CURVES_FORMAT = 1


def _pn_curves_file(fs=False):
    """pn_curves.json (drawn at the symbol rate, np.interp to the sample rate) or, with fs
    (--pn-sample-rate), pn_curves_fs.json (drawn at the sample rate, knots to FS/2). Each file
    carries its draw rate in 'drawn_at' (absent = symbol rate), so neither can stand in for the other."""
    key = "PN_CURVES_FS_FILE" if fs else "PN_CURVES_FILE"
    if fs and not _setting(key).exists():
        raise SystemExit(f"--pn-sample-rate: {_setting(key).name} is missing (looked in {_setting(key).parent}); "
                         "it holds the curves this option draws (fit_pn_curve.py). Without the option the "
                         "default curves in pn_curves.json are used.")
    d = _load_versioned(_setting(key), PN_CURVES_FORMAT,
                        why="Units or interpolation may have changed; refusing to inject "
                            "a curve written for a different contract.")
    want = "sample_rate" if fs else "symbol_rate"
    if d.get("drawn_at", "symbol_rate") != want:
        raise SystemExit(f"{_setting(key).name} holds curves drawn at the {d.get('drawn_at', 'symbol_rate')}, "
                         f"this run draws at the {want}"
                         + (" (--pn-sample-rate needs pn_curves_fs.json from fit_pn_curve.py)" if fs else ""))
    return d


def _pn_curve(radio, cfg_dir, fs=False):
    """[(f_hz, S_phi dB)] for this radio/config, or None if the file has none. radio=None returns
    every curve of the config, as a list. fs: the --pn-sample-rate curves."""
    d = _pn_curves_file(fs)
    if radio is None:
        return [[list(map(float, p)) for p in c["curve"]]
                for k, c in d.get("curves", {}).items() if k.endswith(f"/{cfg_dir}")]
    c = d.get("curves", {}).get(f"{radio}/{cfg_dir}")
    if c is None:
        return None
    return [list(map(float, p)) for p in c["curve"]]


def _pn_own_default(radio, cfg_dir, fs=False):
    """True if this radio keeps its own curve by default: listed for the config in pn_curves.json
    'own_curve_default' (since 2026-11-17, 89_2400: the five radios whose fast in-burst tail stands
    clear of the fit's spread in every run of two sessions)."""
    d = _pn_curves_file(fs)
    return radio in d.get("own_curve_default", {}).get(cfg_dir, ())


def _pn_fleet_curve(cfg_dir, fs=False):
    """The fleet's pointwise median phase-noise curve for this config. Fingerprint-only
    uses it for every radio except those in 'own_curve_default': below ~20 kHz the radios'
    in-burst phase is alike, and networks trained with per-radio curves and with this one
    score the same on real captures (2026-10-09). At 89_2400 five radios have a faster
    tail, and own curves for those five lift the networks (2026-11-17)."""
    curves = _pn_curve(None, cfg_dir, fs)
    if not curves:
        return None
    f = [p[0] for p in sorted(curves[0])]
    return [[fi, float(np.median([_curve_at(c, fi) for c in curves]))] for fi in f]


def _curve_at(curve, f):
    m = sorted(curve)
    return float(np.interp(np.log10(f), np.log10([p[0] for p in m]), [p[1] for p in m]))


def shift_pn_curve(curve, db, lo=200.0, hi=3200.0):
    """Shift the PER-RADIO (in-burst) part of a curve by db: fully at and
    above hi, not at all at or below lo (the fleet-common slow part), linear in
    log f between. Used where a per-radio level is replaced by the fleet's."""
    w = np.clip(np.log10(np.array([p[0] for p in curve]) / lo)
                / np.log10(hi / lo), 0.0, 1.0)
    return [[p[0], p[1] + db * wi] for p, wi in zip(curve, w)]

# ── Receiver phase spur (default at 433 / 2400 MHz on the command line; --rx-spur, --no-rx-spur) ──
# The BB60's phase modulation every 1168 samples (4280.82 Hz) plus its 2nd
# harmonic, phase fixed to the capture start (rx_spur.py). The fits used
# captures with it removed. The spur is added back, one fleet level and phase
# per config, before the receive filter; it uses no random numbers. It is added by
# default at the configs in RX_SPUR_DEFAULT: on the command line since 2026-11-18,
# and from Python (profile_from_log's rx_spur=None) since 2026-12-06. --rx-spur /
# rx_spur=True add it at any config, --no-rx-spur / rx_spur=False leave it out.
RX_SPUR_FORMAT = 1
RX_SPUR_DEFAULT = ("77_433", "89_433", "77_2400", "89_2400")


# ── gain-89 modulation (I/Q-path compression product, formerly PA modulation; default; --no-gain89-mod) ─────────────────────
# At 89_433 / 89_915 the data portion's complex gain rotates at a fixed rate
# seen at the burst rate (-2.15 / -2.38 Hz), about +-5 % / +-1.6 %:
# g_j = 1 + amp exp(j(2 pi f j / f_burst + phase)). Transmit-side and
# fleet-common: one entry per config, random phase per run.
PA_MOD_FORMAT = 1
# what the modulation acts on, '+'-joined: 'data' (the data portion's complex
# gain step) and/or 'b' (the cubic, data portion only). Default both.
_PA_MOD_MODE = set(os.environ.get("SG_PA_MOD_MODE", "data+b+taps").split("+"))
# Configs where the gain-89 modulation is the I/Q-path compression product by default (from
# 2026-11-17; pa_gain_mod.json 'iq_path_cubic'). Elsewhere the gain-step model stays.
IQ_PATH_DEFAULT = ("89_433",)

# --match-captures (match_captures=True): per config, the opt-ins that bring the twins closest to real captures, as
# profile_from_log keywords. The list of 2026-11-17 (docs/training_sets.md "Closest match to the real captures": burst
# features; 915 MHz had none; --per-radio-transient was tested at 89_2400 and left out) is kept for
# --old-match-captures. From 2026-12-09 the transmitter-frame options (TX_FRAME) join it, at the user's call: no_rx_dc,
# hw_frame and leak_pn at every config, the four that need --leak-lattice where it runs (not 77_2400). Where the lattice
# runs it sets the leak's level and angle, so leak_cal and leak_phase stay in the list only for where it cannot
# (_match_captures). A listed option the run cannot take with the options given is left out and named.
MATCH_CAPTURES_2026_11_17 = {
    "89_433": ("pa_quintic", "leak_cal", "leak_phase"),
    "89_2400": ("per_radio_pn", "pn_far", "leak_cal", "leak_phase"),
    "77_433": ("pa_77", "leak_cal", "leak_phase"),
    "77_2400": ("pa_77", "per_radio_pn", "pn_far", "leak_cal", "leak_phase"),
}
TX_FRAME = ("no_rx_dc", "leak_lattice", "hw_frame", "inburst_leak", "leak_pn", "hw_image", "hw_swing")
MATCH_CAPTURES = {
    "89_433": ("pa_quintic", "leak_cal", "leak_phase") + TX_FRAME,
    "89_915": TX_FRAME,
    "89_2400": ("per_radio_pn", "pn_far", "leak_cal", "leak_phase") + TX_FRAME,
    "77_433": ("pa_77", "leak_cal", "leak_phase") + TX_FRAME,
    "77_915": TX_FRAME,
    "77_2400": ("pa_77", "per_radio_pn", "pn_far", "leak_cal", "leak_phase", "no_rx_dc", "hw_frame", "leak_pn"),
}
# The default of profile_from_log and of the command line: True, the match set (2026-12-09, third update, at the user's
# call: a plain run, from Python and from the command line alike, is the match set). match_captures=False /
# --no-match-captures give the plain chain of 8b282b1, the default before.
MATCH_CAPTURES_BY_DEFAULT = True
MATCH_FLAGS = {"pa_quintic": "--pa-quintic", "pa_77": "--pa-gain77", "per_radio_pn": "--per-radio-pn",
               "pn_far": "--pn-far", "leak_cal": "--leak-tail-cal", "leak_phase": "--leak-phase",
               "no_rx_dc": "--no-rx-dc", "leak_lattice": "--leak-lattice", "hw_frame": "--hw-frame",
               "inburst_leak": "--inburst-leak", "leak_pn": "--leak-pn", "hw_image": "--hw-image",
               "hw_swing": "--hw-swing"}


def _match_captures(cfg_dir: str, radio: str, given: dict) -> tuple:
    """--match-captures: the config's list less what the run cannot take, as (on, left_out). given holds the
    profile_from_log arguments the stops of the transmitter-frame options look at. An option left out takes the ones
    that need it along (leak_lattice: inburst_leak, hw_image, hw_swing; hw_frame: hw_swing). The conditions are those
    of the stops in profile_from_log, _leak_lattice, _hw_frame, _inburst_leak, _hw_image and _hw_swing; --pa-mod-full
    leaves the lattice out at either gain, as it would stop it wherever the modulation data has its full parts. A table
    missing from the data folder (SG_DATA_DIR, e.g. an older refit) leaves its option out too."""
    mc = MATCH_CAPTURES.get(cfg_dir, ())
    g, out = given, {}

    def _miss(k, table, fleet=False):
        """Why the run has no entry in an option's table, or None; looked up only for a listed option."""
        if k not in mc:
            return None
        if not (_setting("DATA") / table).exists():
            return f"data/{table} not in the data folder"
        d = _opt_in_json(table, "--match-captures")
        if fleet:
            return None if cfg_dir in d.get("fleet", {}) else f"{cfg_dir} not in data/{table}"
        return None if radio in d["configs"].get(cfg_dir, {}) else f"{radio} not in data/{table}"

    def _drop(k, why):
        if k in mc and k not in out and not g.get(k):     # an option the user gave stays, and stops as before
            out[k] = why
    _pm = _pa_mod_params(cfg_dir)
    _pm_off = cfg_dir.startswith("89") and (not g["pa_mod"] or (g["no_pa_mod_2400"] and cfg_dir == "89_2400"))
    _iq = g["iq_after_pa"] or g["iq_before_pa"] or g["iq_at_modulator"] or g["per_radio_iq_phase"]
    for k, why in (
            ("leak_lattice", g["old_leakage"] and "not with --old-leakage"),
            ("leak_lattice", _pm_off and "not with --no-gain89-mod"),
            ("leak_lattice", (g["pa_mod_full"] or g["pa_mod_shaped"]) and "not with --pa-mod-full or --pa-mod-shaped"),
            ("leak_lattice", _miss("leak_lattice", "leak_lattice_table.json")),
            ("hw_frame", g["old_leakage"] and "not with --old-leakage"),
            ("hw_frame", (_pm is None or "phase_rad" not in _pm) and "no measured swing start for the config"),
            ("leak_pn", not g["continuous_pn"] and "not with --per-burst-pn"),
            ("inburst_leak", _miss("inburst_leak", "inburst_dc_table.json")),
            ("hw_image", _iq and "not with an IQ placement option"),
            ("hw_image", _miss("hw_image", "iq_image_table.json")),
            ("hw_swing", (g["pa_mod_full"] or g["pa_mod_shaped"] or g["static_swing"])
             and "not with --pa-mod-full, --pa-mod-shaped or --static-swing"),
            ("hw_swing", _miss("hw_swing", "swing_kap_table.json", fleet=True))):
        if why:
            _drop(k, why)
    if "leak_lattice" in out:
        for k in ("inburst_leak", "hw_image", "hw_swing"):
            _drop(k, "needs --leak-lattice")
    if "hw_frame" in out:
        _drop("hw_swing", "needs --hw-frame")
    on = tuple(k for k in mc if k not in out)
    if "leak_lattice" in on or g.get("leak_lattice"):        # the lattice sets the leak's level and angle
        on = tuple(k for k in on if k not in ("leak_cal", "leak_phase"))
    return on, out

# --leak-lattice: the configs where the leak's link to the swing passed (review/leakiq, table version 2, 2026-12-08).
# 77_2400 is measured but left out: its groups do not sit on the one-step lattice and its link is the weakest
LEAK_LATTICE_CONFIGS = ("89_433", "77_433", "89_915", "77_915", "89_2400")

# --hw-frame: UHD tunes the B2x0's AD9361 TX synthesiser by fractional-N (reference 80 MHz, modulus 8388593) and the
# FPGA's DUC shifts the samples by what the synthesiser misses, so the data sits on the requested frequency and the LO,
# with its leak, sits f_d below it (UHD ad9361_device.cpp _tune_helper; multi_usrp.cpp, dsp = actual_rf - requested).
# UHD up to 4.9 truncates the fraction, 4.10 and later round it (std::lround). The DUC's frequency is a 32-bit word at
# the tick rate, lround(f / tick 2^32) (dsp_core_utils.hpp); at 5 MS/s with one channel the tick is 5 MS/s x 2^3 =
# 40 MHz (ad936x_manager get_auto_tick_rate)
UHD_TX_FREF_HZ, UHD_TX_MODULUS, UHD_TICK_HZ = 80e6, 8388593, 40e6

# --inburst-leak: the window of each burst that carries the in-burst leak term, in burst samples: the whole non-zero
# burst, constant over [INBURST_EDGE, DATA_END), with raised-cosine edges of INBURST_EDGE samples over its first samples
# and over [DATA_END, DATA_END + INBURST_EDGE), so the DC changes where the signal starts and stops (review, 2026-12-09).
# Only the data portion is measured on real captures; the preamble's in-burst DC is not
INBURST_EDGE = 40
INBURST_GATE = (0, DATA_END + INBURST_EDGE)

# --hw-swing: eta per config where the swing follows the PA's compression, against the generator's own PA cubic:
# 3 x the median over the 24 radios of data/swing_kap_table.json of |kap| / |b + 1.5 b5 m4|, b and b5 from each
# radio's profile (2026-12-09; the table's own eta, against the review fit's cubic, is 0.688 and 0.473)
HW_SWING_ETA = {"89_433": 0.7396, "89_915": 0.3944}
# --hw-swing: the breathing of the compression curve, the 4x swing of the six-column fit's t|t|^2 and t|t|^4 columns
# (with conj(t)^3 in the fit), as ratios to the conj(t)^3 term: (size, angle deg) for each column, the vector mean over
# July's 24 radios of each radio's least-squares ratio over its runs (review/hwframe/swing_ratio2.out, from the runs of
# data/swing_kap_table.json; R 0.84-1.00 over the radios). Left out at 77_433, where it is not coherent (R 0.70, 0.53)
HW_SWING_BREATH = {"89_433": ((0.579, 175.1), (0.379, -3.0)), "89_915": ((0.457, 177.5), (0.111, -6.8)),
                   "89_2400": ((1.926, 43.9), (1.188, -138.0)), "77_915": ((0.539, 105.8), (0.346, -73.8)),
                   "77_2400": ((0.977, 19.5), (0.583, -160.3))}


def uhd_tx_shift_hz(fc_hz: float, rounding: str = "truncate", tick_hz: float | None = UHD_TICK_HZ) -> float:
    """f_d (Hz) for a B2x0 tuned to fc_hz: the shift the DUC applies to the samples against the LO, which is the
    synthesiser's remainder (requested - actual LO) on the DUC's 32-bit frequency word at tick_hz (None: the remainder
    itself). The leak, on the LO, sits at -f_d from the data. rounding 'truncate' = UHD up to 4.9, 'round' = UHD 4.10 and
    later. 433.92 / 915 / 2450 MHz, truncated, 40 MHz tick: +0.540167 / +0.596046 / +1.192093 Hz (words 58 / 64 / 128);
    the real leak offsets are -0.540112 / -0.596205 / -1.192507 Hz."""
    for i in range(7):
        div = 2 << i
        vco = fc_hz * div
        if 6e9 <= vco <= 12e9:
            break
    else:
        raise ValueError(f"uhd_tx_shift_hz: no VCO divider puts {fc_hz} Hz in 6-12 GHz")
    nint = int(vco / UHD_TX_FREF_HZ)
    x = (vco / UHD_TX_FREF_HZ - nint) * UHD_TX_MODULUS
    if rounding == "truncate":
        nfrac = int(x)
    elif rounding == "round":
        nfrac = int(np.floor(x + 0.5))
    else:
        raise ValueError(f"uhd_tx_shift_hz: rounding {rounding!r}, not 'truncate' or 'round'")
    rem = fc_hz - UHD_TX_FREF_HZ * (nint + nfrac / UHD_TX_MODULUS) / div
    if tick_hz is None:
        return rem
    w = rem / tick_hz * 2.0 ** 32                              # std::lround: half away from zero
    return float(np.sign(w) * np.floor(abs(w) + 0.5)) * tick_hz / 2.0 ** 32


# ── TX LO leakage and precise CFO, per run (default; --old-leakage) ──────────
# Re-measured leakage level and frequency (remeasure_lo_leakage.py): the tone
# sits at the CFO plus a fleet constant per band (offset_hz). The same file
# holds the precise per-run CFO, which replaces the log's x^4 values.
LEAK_FORMAT = 1


def _leak_table(radio, token, cfg_dir):
    """{'runs': {run: {'cfo_hz', 'leak_dbc'}}, 'offset_hz'} for one session, or None."""
    d = _load_versioned(_setting("LEAK_FILE"), LEAK_FORMAT)
    runs = d["sessions"].get(f"{radio}/{token}/{cfg_dir}")
    if not runs or sum(x["leak_dbc"] is not None for x in runs.values()) < 10:
        return None
    return {"runs": runs, "offset_hz": float(d["offset_hz"][cfg_dir.split("_")[1]])}


def _pa_mod_params(cfg_dir):
    """{'freq_hz', 'amp', 'b_amp'} for this config, or None if the file has none for it."""
    d = _load_versioned(_setting("PA_MOD_FILE"), PA_MOD_FORMAT)
    c = d["configs"].get(cfg_dir)
    if c is None:
        return None
    out = {"freq_hz": float(c["freq_hz"]), "amp": float(c["amp"]),
           "b_amp": float(c.get("b_amp", 0.0)),
           "opt_in": bool(c.get("opt_in", False))}      # used only with --pa-mod-full
    if "phase_rad" in c:             # measured start phase (measure_pa_mod_phase.py)
        out.update(phase_rad=float(c["phase_rad"]), phase_sd_rad=float(c["phase_sd_rad"]))
    if "tap_swing" in c:             # measured swing of the taps and the cubic (measure_pa_mod_cubic.py)
        out.update(tap_swing=c["tap_swing"]["c"], tap_swing_lags=c["tap_swing"]["lags"],
                   b_swing=c["tap_swing"]["b_swing_measured"],
                   depth_scale=float(c["tap_swing"].get("depth_scale", 1.0)))
    if "broadband" in c:             # multiplicative broadband part (swing_pattern.py)
        out["broadband"] = {k: float(c["broadband"][k]) for k in ("pre_rms", "data_rms")}
    if "per_b" in c:                 # strength per unit |b|, the radio's own cubic (feature_carry.py)
        out["per_b"] = {k: float(v) for k, v in c["per_b"].items() if k in ("amp", "bb_pre", "bb_data")}
    if "broadband_shape" in c:       # measured spectrum of the broadband part (--pa-mod-shaped)
        s = c["broadband_shape"]
        out["broadband_shape"] = {"f_hz": list(map(float, s["f_hz"])), "data_db": list(map(float, s["data_db"])),
                                  "pre_db": list(map(float, s["pre_db"])),
                                  "per_b": {k: float(v) for k, v in s["per_b"].items()},
                                  "rms": {"data": float(s["rms_data"]), "pre": float(s["rms_pre"])}}
        if "env_db" in s:
            out["broadband_shape"].update(data_db_pre=list(map(float, s["data_db_pre"])),
                                          env_abs=list(map(float, s["env_abs"])),
                                          env_db=list(map(float, s["env_db"])))
    if "inband" in c and "tap_swing" in c:   # in-band-only cubic swing (width_drive.py)
        out["inband_depth"] = float(c["inband"]["depth"])
        out["b_swing_measured"] = list(c["tap_swing"]["b_swing_measured"])
    return out


def _rx_spur_params(cfg_dir):
    """{'amps_rad': [...], 'phases_rad': [...]} for this config, or None."""
    d = _load_versioned(_setting("RX_SPUR_FILE"), RX_SPUR_FORMAT, optional=True,     # --rx-spur only
                        why="Refusing to inject a spur written for a different contract.")
    if d is None:
        return None
    c = d["configs"].get(cfg_dir)
    if c is None:
        return None
    return {"amps_rad": [float(v) for v in c["amps_rad"]],
            "phases_rad": [float(v) for v in c["phases_rad"]]}

# The settling-shape file's radial_* keys (format 4) are not used yet.


def _measured_shape(radio, cfg_dir):
    """(t, phi_deg) for this radio/config, or None if out of scope.

    Scope comes from the file's `applies_to` block. Anything unrecognised
    raises rather than returning None, so the only silent None is a genuinely
    out-of-scope pair."""
    if not _setting("SHAPE_FILE").exists():
        return None
    d = json.loads(_setting("SHAPE_FILE").read_text())
    _v = d.get("format_version")
    if _v != SHAPE_FORMAT:
        raise SystemExit(
            f"{_setting('SHAPE_FILE').name}: format_version is {_v!r}, this loader was "
            f"written for {SHAPE_FORMAT}. Refusing to load. A WELL-FORMED file "
            "in a changed format is the case that bit us -- the malformed check "
            "below would not catch it. Re-read the file, re-verify the routing "
            "actually selects MEASURED, then bump SHAPE_FORMAT.")
    ap = d.get("applies_to")
    if not isinstance(ap, dict) or "radio" not in ap or "config" not in ap:
        raise SystemExit(
            f"{_setting('SHAPE_FILE').name}: missing or malformed 'applies_to' block. "
            "Refusing to guess the scope -- an unrecognised format here would "
            "fall back to the fitted cubic SILENTLY and emit wrong output that "
            "still looks reasonable.")
    # applies_to.radio: one name or a list of names
    _ar = ap["radio"]
    if isinstance(_ar, str):
        _ar = [_ar]
    elif not (isinstance(_ar, list) and all(isinstance(x, str) for x in _ar)):
        raise SystemExit(
            f"{_setting('SHAPE_FILE').name}: applies_to.radio must be a string or a list "
            f"of strings, got {type(_ar).__name__}.")
    if radio not in _ar or cfg_dir != ap["config"]:
        return None                      # deliberately out of scope
    A = d.get("amplitude_deg_per_radio", {}).get(radio)
    if A is None:
        raise SystemExit(
            f"{_setting('SHAPE_FILE').name}: applies_to names {radio}/{cfg_dir} but "
            "amplitude_deg_per_radio has no entry for that radio.")
    t = np.asarray(d["t"], dtype=float)
    return t, float(A) * np.asarray(d["shape_unit_rms"], dtype=float)


# Minimum residual improvement (linear / cubic) for the PA cubic to be used;
# below it b is fit noise and set to zero.
PA_GAIN_MIN = 1.30
# configs where the clean PA refit overrides that gate
PA_GATE_EXEMPT = ("89_2400",)
# Fingerprint-only variation (_fleet_nuisance): fleet percentile of the
# hour-scale CFO drift, and how far below the fleet's p10 SNR the draw reaches
FP_CFO_DRIFT_PCT = 90
FP_SNR_DROP_DB = 10.0
# Minimum (cross-radio spread)/(run-to-run noise) for a per-radio phase-noise
# level; below it every radio gets the fleet mean.
PN_LEVEL_GAIN_MIN = 1.5


def pn_level_rule(levels: Sequence[float], sds: Sequence[float]) -> tuple[float, bool]:
    """The config's phase-noise level rule: ratio = sd of the radios' levels at 10 kHz (ddof 1) / median of their
    run-to-run sds. Below PN_LEVEL_GAIN_MIN the radios' levels are not resolved, and every radio gets the fleet mean.

    levels: (n_radios,) each radio's pn_level_db_10k, dB(rad^2/Hz) (10 log10). sds: (n_radios,) each radio's
    run-to-run sd of that level, dB. Returns (ratio, below): ratio dimensionless, below = ratio < PN_LEVEL_GAIN_MIN."""
    ratio = float(np.std(levels, ddof=1) / max(np.median(sds), 1e-9))
    return ratio, ratio < PN_LEVEL_GAIN_MIN

# add_iq_imbalance puts +gain on Q while the estimator reports
# 20log10(|col_I|/|col_Q|), so amplitude is negated on the way in (phase is not).
IQ_SIGN = -1.0


# ════════════════════════════════════════════════════════════════════════════
# variation spec
# ════════════════════════════════════════════════════════════════════════════
DEFAULT_VARIATION = {
    # ── state: varies run to run ────────────────────────────────────────────
    # One reference drives both the CFO and the sampling clock on these radios,
    # so the clock is derived; give it its own spec for hardware where it isn't.
    "ref_ppm":       {"kind": "ar1"},
    "clock_mismatch_ppm": {"kind": "derived"},   # or gauss / ar1 / uniform
    # receiver sampling grid and phases: measured uniform
    "cp0_samp":      {"kind": "uniform", "lo": -0.5, "hi": 0.5},
    "phi0_rad":      {"kind": "uniform", "lo": 0.0, "hi": 2 * np.pi},
    "leak_phase_rad": {"kind": "uniform", "lo": 0.0, "hi": 2 * np.pi},
    "dc_phase_rad":  {"kind": "uniform", "lo": 0.0, "hi": 2 * np.pi},
    "iq_amp_db":     {"kind": "gauss"},
    "iq_phase_deg":  {"kind": "gauss"},
    "snr_db":        {"kind": "gauss"},
    "lo_leak_dbc":   {"kind": "gauss"},

    # ── transfer function: fixed (their run-to-run scatter is below their
    # estimation error), but any can be given a spec and drawn per run.
    # pa_b_re (compression) and pa_b_im (AM/PM) are separate knobs because they
    # are measured with very different precision.
    "pa_b_re":            {"kind": "fixed"},
    "pa_b_im":            {"kind": "fixed"},
    "pn_level_db":        {"kind": "fixed"},   # dB offset on the phase-noise curve
    "pn_tangential_deg":  {"kind": "fixed"},   # diagnostic only, not injected
    "pn_radial_pct":      {"kind": "fixed"},
    "rx_dc_frac":         {"kind": "fixed"},
    # a vector: "gauss" takes a relative sd on every tap, e.g. {"kind": "gauss",
    # "rel_sd": 0.01}; "pool" picks one of a list of tap sets per run
    "isi_taps":           {"kind": "fixed"},
}


def draw(spec, centre, rng, state=None):
    """One run's value for a parameter. `state` carries AR(1) memory."""
    kind = spec.get("kind", "fixed")
    if kind in ("fixed", "derived"):
        return centre, state
    new_state = state
    if kind == "uniform":
        # lo/hi are the support here, not clamps
        v = rng.uniform(spec["lo"], spec["hi"])
    elif kind == "gauss":
        # optional "mu": an absolute centre (e.g. a fleet mean) instead of the profile value
        v = spec.get("mu", centre) + rng.normal(0.0, spec["sd"])
    elif kind == "gauss_u":
        # Gaussian from one uniform draw (inverse CDF): it takes the same one word of the
        # stream as "uniform", so swapping one for the other leaves every later draw alone.
        # "wrap": an angle, returned in [0, 2pi)
        from scipy.special import ndtri
        v = spec.get("mu", centre) + spec["sd"] * float(ndtri(min(max(rng.uniform(), 1e-12), 1 - 1e-12)))
        if spec.get("wrap"):
            v = float(np.mod(v, 2 * np.pi))
    elif kind == "ar1":
        phi, sd = spec.get("phi", 0.0), spec["sd"]
        if state is None:
            # start stationary, so run 1 has the same spread as the rest
            s = rng.normal(0.0, sd)
        else:
            s = phi * state + rng.normal(0.0, sd * np.sqrt(max(1 - phi ** 2, 1e-9)))
        new_state = s
        v = centre + s
    elif kind == "mixture":
        # Gaussian mixture; mu/sd are absolute unless "relative" is set
        w = np.asarray(spec["w"], float)
        w = w / w.sum()
        i = int(rng.choice(len(w), p=w))
        v = rng.normal(spec["mu"][i], spec["sd"][i])
        if spec.get("relative"):
            v = centre + v
    elif kind == "scipy":
        # any scipy.stats distribution, by name, so the spec stays JSON
        # (it is written to profile.json with every dataset)
        import scipy.stats as _st
        _d = getattr(_st, spec["dist"], None)
        if _d is None:
            raise ValueError(f"unknown scipy.stats distribution {spec['dist']!r}")
        v = _d.rvs(**spec.get("params", {}), random_state=rng)
        if spec.get("relative"):
            v = centre + v
    elif kind == "quantile":
        # empirical distribution as evenly spaced quantiles (min ... max),
        # sampled by inverse CDF, linear between quantiles
        q = np.asarray(spec["q"], float)
        v = float(np.interp(rng.uniform(), np.linspace(0.0, 1.0, q.size), q))
    else:
        raise ValueError(f"unknown variation kind {kind!r}")
    # optional physical bounds (e.g. the measured range of the leakage level)
    if kind != "uniform":
        if "lo" in spec:
            v = max(v, spec["lo"])
        if "hi" in spec:
            v = min(v, spec["hi"])
    return float(v), new_state


def fit_mixture_bic(x, dbic=-10.0, iters=400):
    """Two-component Gaussian mixture, returned only if BIC clearly prefers it
    (by at least -dbic), else None. Returns {"w", "mu", "sd"}."""
    x = np.asarray(x, float)
    n = x.size
    if n < 20:
        return None
    lo, hi = np.percentile(x, [15, 85])
    mu = np.array([lo, hi], float)
    sd = np.full(2, max(x.std(), 1e-9) / 2.0)
    w = np.array([0.5, 0.5])
    for _ in range(iters):
        r = w * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        r = r / np.maximum(r.sum(1, keepdims=True), 1e-300)
        nk = np.maximum(r.sum(0), 1e-12)
        w = nk / n
        mu = (r * x[:, None]).sum(0) / nk
        sd = np.maximum(np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / nk), 1e-6)
    ll2 = float(np.log(np.maximum(
        (w * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2)
         / (sd * np.sqrt(2 * np.pi))).sum(1), 1e-300)).sum())
    m1, s1 = x.mean(), x.std(ddof=1)
    if not np.isfinite(s1) or s1 <= 0:
        return None
    ll1 = float(np.log(np.exp(-0.5 * ((x - m1) / s1) ** 2)
                       / (s1 * np.sqrt(2 * np.pi))).sum())
    if (-2 * ll2 + 5 * np.log(n)) - (-2 * ll1 + 2 * np.log(n)) > dbic:
        return None
    # reject a component collapsed onto a point (EM's singularity: sd -> 0
    # makes BIC "prefer" it) or carrying too few points
    if float(np.min(w)) * n < 5.0 or float(np.min(sd)) < 0.01 * float(x.std()):
        return None
    o = np.argsort(mu)
    return {"w": [float(q) for q in w[o]], "mu": [float(q) for q in mu[o]],
            "sd": [float(q) for q in sd[o]]}


# ════════════════════════════════════════════════════════════════════════════
# profile
# ════════════════════════════════════════════════════════════════════════════
def iq_path_pair(config, radio=None):
    """--iq-path-cubic counter-rotating pair {s5, s5_env, pair}: the radio's own from
    pa_gain_mod.json 'pair_per_radio' where measured, else the fleet pair (radio=None for
    radios that do not exist, e.g. --population)."""
    q = _load_versioned(_setting("PA_MOD_FILE"), PA_MOD_FORMAT)["configs"][config.lstrip("g")].get("iq_path_cubic") or {}
    v = (q.get("pair_per_radio") or {}).get(radio)
    if v is not None:
        return dict(s5=[float(v[0]), float(v[1])], s5_env=[float(v[2]), float(v[3])], pair="radio")
    return dict(s5=[float(x) for x in q.get("s5", (0.0, 0.0))],
                s5_env=[float(x) for x in q.get("s5_env", (0.0, 0.0))], pair="fleet")


def _radio_configs() -> dict[str, list[str]]:
    """{radio serial: its configs as '<gain>_<band MHz>', by gain then band} from the characterisation log's
    run keys (TX<radio>_RX<receiver>_<session>/g<gain>_<band>/run_NNN). Radios in serial order."""
    found: dict[str, set[str]] = {}
    for k in json.loads(_setting("LOG").read_text()):
        parts = k.split("/")
        m = re.match(r"TX(\w+?)_RX", parts[0])
        if len(parts) == 3 and m:
            found.setdefault(m.group(1), set()).add(parts[1].lstrip("g"))
    return {r: sorted(c, key=lambda s: tuple(int(v) for v in s.split("_"))) for r, c in sorted(found.items())}


def profile_from_log(radio, config="77_433", radial_filler=False,
                     pa_gain_min=PA_GAIN_MIN,
                     pn_level_mode="auto", continuous_pn=True, rx_spur=None,
                     cubic_preamble=False, pa_clean=True, pa_mod=True,
                     old_leakage=False, fingerprint_only=True,
                     pa_gate_2400=False, snr_drop_db=None, full_transient=False,
                     raw_taps=False, bb60_passband=False, random_pa_mod_phase=False,
                     old_pa_mod_swing=False, old_pa_mod_depth=False, per_radio_transient=False,
                     per_radio_pn=None, no_pa_mod_2400=False, pa_mod_full=False,
                     fleet_pa_mod_size=False, pa_quintic=False, pa_mod_shaped=False,
                     pn_far=False, leak_cal=False, pa_77=False, rx_tail_fir=False,
                     leak_phase=False, channel=None, channel_per_burst=False,
                     channel_fade=False, iq_path_cubic=None, zero_gap=False, match_captures=None,
                     pn_sample_rate=False, pn_nyquist_half=False, static_swing=False,
                     per_radio_iq_phase=False, iq_before_pa=False, iq_at_modulator=False,
                     leak_before_pa=False, iq_after_pa=False, leak_after_pa=False, old_pn_level=False,
                     leak_lattice=False, no_rx_dc=False, hw_frame=False, inburst_leak=False, leak_pn=False,
                     hw_image=False, hw_swing=False, old_match_captures=False):
    """Device profile + variation spec for one radio/config.

    Run-level values come from the characterisation log, waveform-level fits
    (ISI, PA, transient, phase noise) from the data files. fingerprint_only
    (default): only device-fixed impairments stay per radio, the rest are
    drawn from the fleet (_fleet_nuisance). The other flags select earlier
    models; see the CLI help. rx_spur None (default): the receiver spur at the configs in RX_SPUR_DEFAULT, as on
    the command line; False gives the Python output from before 2026-12-06 there. match_captures None (default):
    MATCH_CAPTURES_BY_DEFAULT, the match set; False gives the plain chain, the default before 2026-12-09 (third update)."""
    cfg_dir = config.lstrip("g")
    cfg_key = f"g{cfg_dir}"
    if rx_spur is None:
        rx_spur = cfg_dir in RX_SPUR_DEFAULT
    if match_captures is None:
        match_captures = MATCH_CAPTURES_BY_DEFAULT
    if old_match_captures and not match_captures:
        raise SystemExit("--old-match-captures picks the 2026-11-17 list of the match set; not with --no-match-captures")
    _mc_left = {}
    if match_captures:              # this config's closest-match opt-ins, on top of any given explicitly
        if old_match_captures:      # --old-match-captures: the list of 2026-11-17, as before 2026-12-09
            _mc = MATCH_CAPTURES_2026_11_17.get(cfg_dir, ())
        else:
            _mc, _mc_left = _match_captures(cfg_dir, radio, dict(
                pa_mod=pa_mod, no_pa_mod_2400=no_pa_mod_2400, old_leakage=old_leakage, pa_mod_full=pa_mod_full,
                pa_mod_shaped=pa_mod_shaped, static_swing=static_swing, continuous_pn=continuous_pn,
                iq_after_pa=iq_after_pa, iq_before_pa=iq_before_pa, iq_at_modulator=iq_at_modulator,
                per_radio_iq_phase=per_radio_iq_phase, no_rx_dc=no_rx_dc, leak_lattice=leak_lattice,
                hw_frame=hw_frame, inburst_leak=inburst_leak, leak_pn=leak_pn, hw_image=hw_image, hw_swing=hw_swing))
        assert set(_mc) <= set(MATCH_FLAGS), _mc
        pa_quintic = pa_quintic or "pa_quintic" in _mc
        pa_77 = pa_77 or "pa_77" in _mc
        no_rx_dc = no_rx_dc or "no_rx_dc" in _mc
        leak_lattice = leak_lattice or "leak_lattice" in _mc
        hw_frame = hw_frame or "hw_frame" in _mc
        inburst_leak = inburst_leak or "inburst_leak" in _mc
        leak_pn = leak_pn or "leak_pn" in _mc
        hw_image = hw_image or "hw_image" in _mc
        hw_swing = hw_swing or "hw_swing" in _mc
        # under --pn-sample-rate the curve itself reaches past 500 kHz, so the list drops --pn-far
        _mc = tuple(k for k in _mc if not (pn_sample_rate and k == "pn_far"))
        pn_far = pn_far or "pn_far" in _mc
        leak_cal = leak_cal or "leak_cal" in _mc
        leak_phase = leak_phase or "leak_phase" in _mc
        if "per_radio_pn" in _mc and per_radio_pn is None:
            per_radio_pn = True
        print(f"  --match-captures at {cfg_dir}: "
              + (" ".join(MATCH_FLAGS[k] for k in _mc) if _mc else "none measured for this config"))
        if _mc_left:
            print("  --match-captures left out: " + "; ".join(f"{MATCH_FLAGS[k]} ({v})" for k, v in _mc_left.items()))
    log = json.loads(_setting("LOG").read_text())
    _subset = _setting("SG_SUBSET")
    rows = [v for k, v in log.items()
            if len(k.split("/")) == 3 and k.split("/")[1] == cfg_key
            and re.match(rf"TX{radio}_RX", k.split("/")[0])
            and (_subset is None or k.split("/")[2] in _subset)]
    if not rows:
        _known = _radio_configs()
        if radio not in _known:
            raise SystemExit(f"no radio {radio} in {_setting('LOG').name}. Radios ({len(_known)}): "
                             f"{', '.join(_known)}. python synth_dataset.py --list-radios lists each with its configs")
        if cfg_dir not in _known[radio]:
            raise SystemExit(f"no config {cfg_dir} for {radio}. Configs are <gain>_<band MHz>: "
                             f"{', '.join(_known[radio])}")
        raise SystemExit(f"no runs for {radio} / {cfg_key} in {_setting('LOG').name}")
    # ── one session, never a pool ───────────────────────────────────────────
    # Pooling a radio's sessions reads the between-session difference as
    # run-to-run spread (e.g. 38 vs 24 dB SNR on 30BF795/89_2400), and the
    # waveform fits come from one session anyway. Use SG_SESSION, else the
    # session on disk under New_captures/, else raise.
    _sess = {k.split("/")[0] for k in log
             if len(k.split("/")) == 3 and k.split("/")[1] == cfg_key
             and re.match(rf"TX{radio}_RX", k.split("/")[0])}
    if len(_sess) > 1:
        _want = os.environ.get("SG_SESSION")
        if not _want:
            _d = sorted((BASE / "New_captures").rglob(f"4QAM_{radio}_sweep_*"))
            _d = [x for x in _d if x.is_dir() and not x.name.endswith("_syn")]
            _want = _d[0].name.rsplit("_", 1)[-1] if _d else None
        _hit = sorted(x for x in _sess if _want and x.endswith(f"_{_want}"))
        if len(_hit) != 1:
            raise SystemExit(
                f"{radio}/{cfg_key} appears in {len(_sess)} capture sessions: "
                f"{sorted(_sess)}. Pooling them would read a between-session "
                f"difference as run-to-run variation. Set SG_SESSION to the "
                f"session token you want (e.g. SG_SESSION=104619).")
        rows = [v for k, v in log.items()
                if k.split("/")[0] == _hit[0] and k.split("/")[1] == cfg_key
                and (_subset is None or k.split("/")[2] in _subset)]
        print(f"  session: {_hit[0]}  ({len(rows)} runs; "
              f"{len(_sess)} sessions exist, NOT pooled)")
    fc = rows[0]["fc_hz"]
    col = lambda k: np.array([v[k] for v in rows if v.get(k) is not None], float)

    # re-measured leakage and precise CFO for this session (LEAK_FILE)
    _skey = (_hit[0] if len(_sess) > 1 else next(iter(_sess)))
    _leak = None if old_leakage else _leak_table(radio, _skey.rsplit("_", 1)[-1], cfg_dir)
    _cfo_rows = [v for v in rows if v.get("cfo_hz") is not None]
    cfo_ppm = np.array([v["cfo_hz"] for v in _cfo_rows], float) / (fc * 1e-6)
    if _leak is not None:
        # only if it covers every run, so two estimators are never mixed
        _by_run = {r: x["cfo_hz"] for r, x in _leak["runs"].items()}
        if all(v.get("run") in _by_run for v in _cfo_rows):
            cfo_ppm = np.array([_by_run[v["run"]] for v in _cfo_rows], float) / (fc * 1e-6)
            print(f"  CFO: precise per-run values for all {len(_cfo_rows)} runs (x^4 bias removed)")
        else:
            print(f"  CFO: precise values cover only {sum(v.get('run') in _by_run for v in _cfo_rows)}"
                  f"/{len(_cfo_rows)} runs -- keeping the log's x^4 CFO for all of them")
    elif not old_leakage:
        print(f"  LEAKAGE: no entry for {radio}/{_skey}/{cfg_dir} in {_setting('LEAK_FILE').name} -- "
              "using the log's leakage and x^4 CFO")
    clk_ppm = col("clock_mismatch_ppm")

    if _leak is not None:
        # re-measured levels; no tail rejection, since a gain-89 session's
        # second state sits 10-17 dB below the first
        lk = np.array([x["leak_dbc"] for x in _leak["runs"].values()
                       if x["leak_dbc"] is not None], float)
    else:
        # the log's levels: drop the long low tail of failed estimates. --old-leakage reads the
        # values read +-5 Hz around the x^4 CFO (lo_leakage_dbc_win5, as shipped before
        # 2026-11-12), so earlier output reproduces; the no-entry fallback reads the current ones
        _lkey = ("lo_leakage_dbc_win5" if old_leakage and any(v.get("lo_leakage_dbc_win5") is not None
                                                               for v in rows) else "lo_leakage_dbc")
        if old_leakage and _lkey == "lo_leakage_dbc":
            print("  LEAKAGE: --old-leakage but the log has no lo_leakage_dbc_win5 -- using the "
                  "current lo_leakage_dbc, so earlier output is NOT reproduced")
        lk = col(_lkey)
        q1, q3 = np.percentile(lk, [25, 75])
        lk = lk[lk > q1 - 3.0 * max(q3 - q1, 0.5)]

    x = cfo_ppm - cfo_ppm.mean()
    phi = float(np.clip(np.corrcoef(x[:-1], x[1:])[0, 1], 0.0, 0.98)) \
        if x.size > 2 and x.std() > 0 else 0.0

    # the taps file, parsed once per profile (fresh each call, so a caller that edits
    # a profile cannot reach the next radio's)
    _taps_all = json.loads(_setting("TAPS").read_text())
    if old_pn_level:
        # --old-pn-level: the phase-noise fields as shipped before 2026-12-06b, kept in the entry's "old_pn_level"
        # block (30ECB71/89_433, whose failed run-60 fit was in the level's mean), for the radio and the level rule
        _taps_all = {k: (dict(v, **{q: w for q, w in v["old_pn_level"].items() if q.startswith("pn_")})
                         if isinstance(v, dict) and "old_pn_level" in v else v) for k, v in _taps_all.items()}
    tp = _taps_all.get(f"{radio}/{cfg_dir}", {})
    # Settling route, resolved once in precedence order. Taps and settling must
    # come from the same fit, so each route checks its pairing and raises if
    # it is missing:
    #   ripple       ripple_fit's taps, PA and fitted settling cubic
    #   measured     measured settling shape + the 'hammerstein' taps/PA fitted
    #                with that shape divided out
    #   cubic        the joint fit's taps, PA and settling cubic
    _mshape = _measured_shape(radio, cfg_dir)
    _rip = _ripple_fir(cfg_dir)
    if _rip is not None:
        if not isinstance(tp.get("ripple_fit"), dict):
            raise SystemExit(
                f"{radio}/{cfg_dir}: a ripple curve is in scope for this config "
                "but no 'ripple_fit' block exists. Injecting it with taps fitted "
                "WITHOUT it double-counts the band shape (+30% residual, better "
                "on 0/40 fits). Run: python analysis_scripts/fit_with_ripple.py "
                f"{cfg_dir}")
        _mshape, _hamm, _htp = None, False, tp["ripple_fit"]
    else:
        _hamm = _mshape is not None and isinstance(tp.get("hammerstein"), dict)
        if _mshape is not None and not _hamm:
            raise SystemExit(
                f"{radio}/{cfg_dir}: a MEASURED settling shape is in scope but no "
                "'hammerstein' fit exists for it. Using j3's jointly-fitted taps "
                "with the measured profile would inject one settling against taps "
                "fitted for another. Run: "
                f"python analysis_scripts/fit_hammerstein.py {radio} {cfg_dir}")
        _htp = tp["hammerstein"] if _hamm else tp
    _pak = "cubic" if tp.get("pa_kind") == "cubic" else "rapp"
    # b comes from the route's own fit, chosen before the gate below
    _bsrc = _htp if (_hamm or _rip is not None) else tp
    # Clean PA refit (default; --no-pa-clean = ripple_fit): PA cubic and taps
    # refitted through the generator's own chain, settling held at ripple_fit's.
    # 2-6 dB closer, with the full gain-89 AM/PM span (refit_pa_clean_fleet.py).
    if pa_clean and not isinstance(tp.get("pa_clean"), dict):
        print(f"  PA: {radio}/{cfg_dir} has no 'pa_clean' block -- using ripple_fit "
              "(analysis_scripts/refit_pa_clean_fleet.py)")
        pa_clean = False
    if pa_clean:
        _bsrc = tp["pa_clean"]
        _htp = dict(_htp, lags=tp["pa_clean"]["lags"], c_inject=tp["pa_clean"]["c_inject"])
    _bre = float(_bsrc.get("pa_b_re", 0.0)); _bim = float(_bsrc.get("pa_b_im", 0.0))
    # Gate the PA on whether the cubic explains anything (residual ratio
    # linear / cubic, PA_GAIN_MIN), not on |b|: below compression b is fit
    # noise. The ratio splits cleanly: only 89_433 and 89_915 pass.
    _cg = (tp.get("pa_cubic_vs_linear", 0.0) / tp["pa_cubic_residual"]
           if tp.get("pa_cubic_residual") else 0.0)
    # Exception, 89_2400 with the clean refit (--gate-pa-2400 = gated): that
    # refit pins a small common cubic on every radio (+1.8 dB on held-out runs).
    _exempt = pa_clean and not pa_gate_2400 and cfg_dir in PA_GATE_EXEMPT
    if _pak == "cubic" and _cg < pa_gain_min and not _exempt:
        _bre = _bim = 0.0
    # Gain-77 cubic (--pa-77): small, but real per radio and carried across sessions. pa_77.json
    # holds the cubic that makes the burst-feature fit read as on the radio's real July runs
    # (real mean less what the twins read with b = 0). Off: gated to 0, as before.
    if pa_77 and _pak == "cubic" and cfg_dir.startswith("77_"):
        _w = _opt_in_json("pa_77.json", "--pa-gain77")["b"].get(f"{radio}/{cfg_dir}")
        if _w is None:
            print(f"  PA: no gain-77 cubic for {radio}/{cfg_dir} in pa_77.json -- b = 0")
        else:
            _bre, _bim = float(_w[0]), float(_w[1])
    # Per-radio quintic (--pa-quintic, 89_433 and 89_915): u + b u|u|^2 + b5 u|u|^4, the cubic shifted by
    # how much a joint cubic + quintic fit moves it (pa_quintic.json). Off: b5 = 0, as before.
    _b5, _bshift = 0j, 0j
    if pa_quintic and _pak == "cubic" and (_bre or _bim):
        _q = _opt_in_json("pa_quintic.json", "--pa-quintic").get(f"{radio}/{cfg_dir}")
        if _q is None:
            print(f"  PA: no quintic for {radio}/{cfg_dir} in pa_quintic.json -- cubic only")
        else:
            _bshift, _b5 = complex(*_q["b3_shift"]), complex(*_q["b5"])
            _bre += _bshift.real; _bim += _bshift.imag
    # ── phase-noise level: per radio only where resolvable ──────────────────
    # (pn_level_rule); otherwise every radio gets the fleet mean. With the
    # shipped data: per radio at 89_2400 only, the fleet mean at the other five configs.
    _pn_mask = [list(m) for m in tp["pn_mask"]] if tp.get("pn_mask") else None
    _pn_shared = False
    if _pn_mask is not None and pn_level_mode != "per_radio":
        _all = _taps_all
        _lv =[v["pn_level_db_10k"] for k, v in _all.items()
               if k.endswith(f"/{cfg_dir}") and v.get("pn_level_db_10k") is not None]
        _sd = [v["pn_level_sd_db"] for k, v in _all.items()
               if k.endswith(f"/{cfg_dir}") and v.get("pn_level_sd_db")]
        if len(_lv) >= 3 and _sd:
            _ratio, _below = pn_level_rule(_lv, _sd)
            if pn_level_mode == "fleet" or _below:
                _shift = float(np.mean(_lv) - tp["pn_level_db_10k"])
                _pn_mask = [[f, lv + _shift] for f, lv in _pn_mask]
                _pn_shared = True

    if "c_inject" not in tp:
        raise SystemExit(f"no ISI taps for {radio}/{cfg_dir} — run "
                         f"fit_pa.py then fit_isi_taps.py first")

    if pn_sample_rate and not continuous_pn:
        raise SystemExit("--pn-sample-rate draws the continuous process; --per-burst-pn keeps the older "
                         "per-burst mask at the symbol rate")
    if pn_sample_rate and pn_far:
        raise SystemExit("--pn-far adds a flat level above 500 kHz, which the --pn-sample-rate curves "
                         "already cover; use one of the two")
    _curve = _pn_curve(radio, cfg_dir, pn_sample_rate)
    if pn_sample_rate and _curve is not None and max(f for f, _ in _curve) < FS / 2:
        raise SystemExit(f"{_setting('PN_CURVES_FS_FILE').name}: the curve for {radio}/{cfg_dir} stops at "
                         f"{max(f for f, _ in _curve):g} Hz; --pn-sample-rate needs knots to {FS / 2:g} Hz")
    if continuous_pn and _curve is None:
        # refuse rather than silently fall back to another model
        raise SystemExit(f"no phase-noise curve for {radio}/{cfg_dir} in "
                         f"{_setting('PN_CURVES_FS_FILE' if pn_sample_rate else 'PN_CURVES_FILE').name} "
                         "(fit_pn_curve.py); "
                         + ("without --pn-sample-rate the curves in pn_curves.json are used" if pn_sample_rate
                            else "--per-burst-pn uses the older per-burst mask"))
    if _curve is not None and _pn_shared:
        # same rule for the curve: in-burst part at the fleet mean
        _curve = shift_pn_curve(_curve, float(np.mean(
            [_curve_at(c, 1e4) for c in _pn_curve(None, cfg_dir, pn_sample_rate)]))
            - _curve_at(_curve, 1e4))
    # Own curve or the fleet's: per_radio_pn True (--per-radio-pn) every radio its own; None (default)
    # only the radios in pn_curves.json 'own_curve_default'; False (--fleet-pn) none, as before 2026-11-17
    _own_pn = (_pn_own_default(radio, cfg_dir, pn_sample_rate) if per_radio_pn is None
               else bool(per_radio_pn))
    _curve_fitted = None
    if _curve is not None and fingerprint_only and not _own_pn:
        _curve_fitted, _curve = _curve, _pn_fleet_curve(cfg_dir, pn_sample_rate)
    # Phase noise above the symbol-rate Nyquist (--pn-far): the curve stops at 500 kHz and is drawn
    # at the symbol rate, so nothing sits further out. pn_far.json holds a flat level per radio for
    # 0.5-1.5 MHz, sized from the real burst-to-burst phase residual at 0.75-1.6 MHz; the fleet
    # median unless the curve is the radio's own too
    _pn_far_db = None
    if pn_far:
        _far = _opt_in_json("pn_far.json", "--pn-far").get("levels_db", {})
        _lvls = [v for k, v in _far.items() if k.endswith(f"/{cfg_dir}") and v is not None]
        if _lvls:
            _pn_far_db = (_far.get(f"{radio}/{cfg_dir}") if (_own_pn or not fingerprint_only)
                          else float(np.median(_lvls)))
        else:
            print(f"  PN FAR: no levels for {cfg_dir} in pn_far.json -- none added")
    _rx_spur = _rx_spur_params(cfg_dir)
    _pa_mod = _pa_mod_params(cfg_dir)
    pa_mod_full = pa_mod_full or pa_mod_shaped        # the shaped broadband part is a variant of the full model
    if no_pa_mod_2400 and cfg_dir == "89_2400":
        _pa_mod = None
    if _pa_mod is not None and _pa_mod["opt_in"] and not pa_mod_full:
        _pa_mod = None
    # swing depth (measure_pa_mod_depth.py): the measured direction scaled to the size of
    # the whole real swing; --old-pa-mod-depth = the direction's own size
    if _pa_mod is not None and "tap_swing" in _pa_mod:
        if old_pa_mod_depth:
            _pa_mod["depth_scale"] = 1.0
        _k = _pa_mod["depth_scale"]
        if _k != 1.0:
            _pa_mod["b_swing"] = [v * _k for v in _pa_mod["b_swing"]]
            _pa_mod["tap_swing"] = [[v * _k for v in c] for c in _pa_mod["tap_swing"]]
    if rx_spur and _rx_spur is None:
        raise SystemExit(f"receiver spur requested (--rx-spur, or the command-line default at 433 / 2400 MHz) "
                         f"but {_setting('RX_SPUR_FILE').name} "
                         + ("has no entry for " + cfg_dir if _setting("RX_SPUR_FILE").exists()
                            else f"is missing (looked in {_setting('RX_SPUR_FILE').parent})")
                         + "; --no-rx-spur leaves the spur out")

    prof = {
        "radio": radio, "config": cfg_dir, "fc_hz": fc, "n_real_runs": len(rows),
        "ref_ppm": float(cfo_ppm.mean()),
        # the clock and CFO estimators sit a fixed distance apart
        "clock_offset_ppm": float(np.median(clk_ppm - cfo_ppm)),
        "cp0_samp": 0.0, "phi0_rad": 0.0,
        "leak_phase_rad": 0.0, "dc_phase_rad": 0.0,
        "iq_amp_db": float(col("iq_amp_db").mean()),
        "iq_phase_deg": float(col("iq_phase_deg").mean()),
        "snr_db": float(col("snr_mean_db").mean()),
        "lo_leak_dbc": float(np.median(lk)),
        # the leakage tone's frequency relative to the CFO (fleet constant per band)
        "lo_leak_offset_hz": _leak["offset_hz"] if _leak is not None else 0.0,
        "leak_source": "measured (lo_leakage.json)" if _leak is not None else "log",
        "rx_dc_frac": float(np.median(col("rx_dc_frac"))),
        # post-PA ISI taps (symbol-spaced), from the route chosen above
        "isi_taps": {"lags": _htp["lags"],
                     "c": [[c[0], c[1]] for c in _htp["c_inject"]]},
        # Burst transient (LO settling): g(t) = 1 + sum c_k t^k, k = 1..3, c
        # complex, fitted on the data portion and folded into the per-run base
        # waveform. The PA is y = x + b x|x|^2 with b complex (real part:
        # compression, imaginary: AM/PM), as separate scalar knobs.
        "settling": [list(v) for v in _htp.get("settling",
                                               tp.get("settling", []))],
        "ripple_fir": (None if _rip is None else
                       [[v.real, v.imag] for v in _rip]),
        # measured preamble part of the transient (None: --cubic-preamble, the
        # measured-shape route, or no file)
        "preamble_transient": (None if (cubic_preamble or _mshape is not None)
                               else _preamble_transient(cfg_dir)),
        "settling_shape": (None if _mshape is None else
                           {"t": _mshape[0].tolist(),
                            "phi_deg": _mshape[1].tolist()}),
        "pa_kind": _pak, "pa_cubic_gain": _cg,
        "pa_b_re": _bre, "pa_b_im": _bim,
        "pa_b5_re": _b5.real, "pa_b5_im": _b5.imag,
        # the cubic's shift under --pa-quintic, so the per-|b| modulation strength keeps using the
        # cubic-only |b| it was calibrated on
        "pa_b_quintic_shift": [_bshift.real, _bshift.imag],
        "pa_A": float(tp.get("pa_A", 1e6)),
        # Phase noise: pn_mask is the older per-burst model (--per-burst-pn);
        # pn_tangential_deg and pn_radial_pct_fitted are diagnostics of what
        # the ISI taps leave, not injected (pn_radial_pct only with
        # --radial-filler). pn_level_db shifts whichever model is in use.
        "pn_mask": _pn_mask,
        "pn_level_shared": _pn_shared,
        "pn_level_db": 0.0,
        "pn_slope_db_dec": float(tp.get("pn_slope_db_dec", 0.0)),
        "pn_tangential_deg": float(tp.get("extra_phase_deg", 0.0)),
        "pn_radial_pct": (float(tp.get("extra_radial_pct", 0.0))
                          if radial_filler else 0.0),
        "pn_radial_pct_fitted": float(tp.get("extra_radial_pct", 0.0)),
        # the default model: one continuous curve per run (PN_CURVES_FILE)
        "pn_curve": _curve,
        "pn_curve_fitted": _curve_fitted,      # the radio's own curve, when the fleet curve is in use
        "pn_continuous": bool(continuous_pn),
        # --pn-sample-rate: the run's process drawn at the sample rate from pn_curves_fs.json
        # (the key is written only when on, so profile.json without the option stays as before)
        **({"pn_sample_rate": True} if pn_sample_rate else {}),
        "pn_far_db": _pn_far_db,
        "leak_tail_cal": (_opt_in_json("leak_tail_cal.json", "--leak-tail-cal").get("configs", {}).get(cfg_dir)
                          if leak_cal else None),
        # receiver spur: loaded so --dry-run shows it, applied only if enabled
        "rx_spur": _rx_spur,
        "rx_spur_enabled": bool(rx_spur),
        # gain-89 PA modulation; pa_clean records which PA coefficients are in use
        "pa_mod": _pa_mod,
        "pa_mod_enabled": bool(pa_mod) and _pa_mod is not None,
        "pa_mod_broadband": (bool(pa_mod) and bool(pa_mod_full) and _pa_mod is not None
                             and "broadband" in _pa_mod),
        "pa_mod_per_b": (bool(pa_mod) and _pa_mod is not None and "per_b" in _pa_mod
                         and not fleet_pa_mod_size),
        # the broadband part with its measured spectrum, additive, in place of the white pattern
        "pa_mod_shaped": (bool(pa_mod) and bool(pa_mod_full) and bool(pa_mod_shaped)
                          and _pa_mod is not None and "broadband_shape" in _pa_mod),
        "pa_mod_inband": (bool(pa_mod) and bool(pa_mod_full) and _pa_mod is not None
                          and "inband_depth" in _pa_mod and not old_pa_mod_swing),
        # the modulation also swings the ISI taps, and the cubic swing has its
        # measured direction (--old-pa-mod-swing: cubic only, in phase)
        "pa_mod_swing": (bool(pa_mod) and _pa_mod is not None and "tap_swing" in _pa_mod
                         and not old_pa_mod_swing),
        "pa_clean": bool(pa_clean),
        # centre for the case where the clock is not derived from ref_ppm
        "clock_mismatch_ppm": float(clk_ppm.mean()),
    }

    # The modulation as one I/Q-path compression product, in place of all the pa_mod pieces
    # above. iq_path_cubic None (default): on at IQ_PATH_DEFAULT, unless pa_mod_full /
    # pa_mod_shaped ask for the earlier model; False (--gain-step-mod): the gain-step model;
    # True: on wherever pa_gain_mod.json has it. Keys absent when off.
    _iq_on = (cfg_dir in IQ_PATH_DEFAULT and not pa_mod_full) if iq_path_cubic is None else _as_bool(iq_path_cubic)
    if iq_path_cubic is None and pa_mod_full and cfg_dir in IQ_PATH_DEFAULT and prof["pa_mod_enabled"]:
        print(f"  --pa-mod-full / --pa-mod-shaped: the earlier gain-step model at {cfg_dir}, "
              f"in place of the I/Q-path default")
    _q = (_load_versioned(_setting("PA_MOD_FILE"), PA_MOD_FORMAT)["configs"][cfg_dir].get("iq_path_cubic")
          if _iq_on and prof["pa_mod_enabled"] else None)
    if _q is None and _iq_on and prof["pa_mod_enabled"] and iq_path_cubic is None:
        raise SystemExit(f"{_setting('PA_MOD_FILE')} has no 'iq_path_cubic' block for {cfg_dir}, which the "
                         f"default model at {cfg_dir} needs (from 2026-11-17). Use the generator's own data "
                         f"folder, copy the block into this one, or pass --gain-step-mod (iq_path_cubic=False) "
                         f"for the earlier model.")
    if _q is not None:
        prof["iq_path_cubic"] = {k: (float(v) if k == "k3_per_amp" else [float(v[0]), float(v[1])])
                                 for k, v in _q.items() if k in ("k3_per_amp", "c3", "c3_env", "s5", "s5_env")}
        prof["iq_path_cubic"].update(iq_path_pair(cfg_dir, radio))   # the radio's own pair where measured
        for _k in ("pa_mod_broadband", "pa_mod_shaped", "pa_mod_inband", "pa_mod_swing"):
            prof[_k] = False
    elif _iq_on and iq_path_cubic is not None:       # asked for by name, quiet under the default
        print(f"  --iq-path-cubic: not measured for {cfg_dir} (or --no-gain89-mod) -- existing model kept")
    # --static-swing: the burst's static distortion swings in band with the I/Q-path phasor
    # (data/static_swing.json). Key absent when off.
    if static_swing:
        if "iq_path_cubic" not in prof:
            raise SystemExit("--static-swing needs the I/Q-path block of the gain-89 modulation (the default at "
                             "89_433); --gain-step-mod, --pa-mod-full, --pa-mod-shaped and --no-gain89-mod turn it off")
        _sw = _opt_in_json("static_swing.json", "--static-swing")["configs"].get(cfg_dir)
        if _sw is None:
            raise SystemExit(f"--static-swing: data/static_swing.json has no entry for {cfg_dir}")
        prof["static_swing"] = {k: [float(_sw[k][0]), float(_sw[k][1])] for k in ("co", "ctr", "co2", "ctr2")}

    # Burst transient as fleet shape x level (cubic route only, _transient_shape);
    # the radio's own coefficients are kept as settling_fitted.
    _ts = (None if (full_transient or _mshape is not None or not prof["settling"])
           else _transient_shape(cfg_dir, "ripple_fit" if _rip is not None else ""))
    if _ts is not None:
        prof["settling_fitted"] = prof["settling"]
        prof["transient_shape"] = [[c.real, c.imag] for c in _ts]
        prof["transient_level_deg"] = _transient_level(prof["settling"], _ts)
        prof["transient_fleet"] = _transient_fleet(cfg_dir, "ripple_fit" if _rip is not None else "")
        prof["settling"] = [[prof["transient_level_deg"] * c.real,
                             prof["transient_level_deg"] * c.imag] for c in _ts]

    # Post-PA response as fleet response x shift (_isi_base); the radio's own
    # taps are kept as isi_taps_fitted.
    _src_taps = ("pa_clean" if pa_clean else "ripple_fit" if _rip is not None
                 else "hammerstein" if _hamm else None)
    _ib = (None if raw_taps or list(prof["isi_taps"]["lags"]) != ISI_LAGS
           else _isi_base(cfg_dir, _src_taps))
    if _ib is not None:
        _own = np.array([complex(a, b) for a, b in prof["isi_taps"]["c"]])
        _A = np.asarray(_ib[0])
        # this radio's shift: least squares against its own taps
        _g = np.linspace(-500.0, 500.0, 20001)
        _T = _A[None, :] * np.exp(1j * np.outer(_g, ISI_LAGS) * 2 * np.pi * 1e3 / (FS / SPS))
        _sh = float(_g[np.argmin(np.sum(np.abs(_T - _own[None, :]) ** 2, axis=1))])
        prof["isi_taps_fitted"] = prof["isi_taps"]
        prof["isi_base"] = [[c.real, c.imag] for c in _A]
        prof["isi_shift_khz"] = _sh
        prof["isi_shift_fleet_sd_khz"] = _ib[1]
        prof["isi_taps"] = {"lags": list(ISI_LAGS),
                            "c": [[c.real, c.imag] for c in _isi_taps_from_shift(_A, _sh)]}

    # RECEIVE FILTER: the measured BB60 response where the fits saw captures
    # with its passband divided out (the ripple file records it), else the
    # flat-passband version so the passband the fits absorbed is not applied
    # twice (_flat_passband). --bb60-passband = the measured filter regardless.
    # A ripple file with "_fit_rx": "tail" was fitted with RX_FIR_TAIL as the
    # receive filter, so the signal goes through RX_FIR_TAIL.
    _rd = _load_versioned(_setting("RIPPLE_FILE"), RIPPLE_FORMAT, key="_format_version")
    if bb60_passband or _rd.get("_bb60_equalised"):
        prof["rx_fir"] = "measured"
    elif _rd.get("_fit_rx") == "tail":
        if _setting("RX_FIR_TAIL") is None:
            raise SystemExit("the ripple file was fitted with the null-tail receive filter, "
                             "and data/bb60_rx_fir_tail_5msps.npy is missing")
        prof["rx_fir"] = "tail"
    else:
        prof["rx_fir"] = "flat-passband"
    if rx_tail_fir and _setting("RX_FIR_TAIL") is None:
        raise SystemExit("--rx-tail-fir: data/bb60_rx_fir_tail_5msps.npy is missing")
    prof["rx_noise_fir"] = "tail" if rx_tail_fir else None
    if zero_gap:                     # --zero-gap: gaps between bursts at exact zeros (before 2026-11-16)
        prof["gap_zero"] = True
    if pn_nyquist_half:              # --pn-nyquist-half: last bin of even-length PN draws at half power (before 2026-11-21)
        prof["pn_nyquist_half"] = True
    if leak_cal and prof["leak_tail_cal"] is None:
        print(f"  LEAK CAL: no entry for {cfg_dir} in leak_tail_cal.json -- the table's level")

    var = {k: dict(v) for k, v in DEFAULT_VARIATION.items()}
    if _ts is not None:
        var["transient_level_deg"] = {"kind": "fixed"}
    if _ib is not None:
        var["isi_shift_khz"] = {"kind": "fixed"}
    # gain-89 PA modulation: start phase at the measured fleet value, drawn per run
    if prof["pa_mod_enabled"] and "phase_rad" in _pa_mod and not random_pa_mod_phase:
        prof["pa_mod_phase_rad"] = _pa_mod["phase_rad"]
        var["pa_mod_phase_rad"] = {"kind": "gauss", "sd": _pa_mod["phase_sd_rad"]}
    # oscillator spread from the clock mismatch, the less noisy of the two estimators
    var["ref_ppm"].update(sd=float(clk_ppm.std()), phi=phi)
    var["iq_amp_db"].update(sd=float(col("iq_amp_db").std()))
    var["iq_phase_deg"].update(sd=float(col("iq_phase_deg").std()))
    var["snr_db"].update(sd=float(col("snr_mean_db").std()))
    # leakage level: a mixture where BIC clearly prefers one (gain-89 sessions
    # with two states), else a robust Gaussian (median, IQR sd), within the
    # measured range
    _mix = fit_mixture_bic(lk)
    if _mix is not None:
        var["lo_leak_dbc"] = {"kind": "mixture", **_mix,
                              "lo": float(lk.min()), "hi": float(lk.max())}
    else:
        var["lo_leak_dbc"].update(sd=float((np.percentile(lk, 75)
                                            - np.percentile(lk, 25)) / 1.349),
                                  lo=float(lk.min()), hi=float(lk.max()))
    # sd ready in case clock_mismatch_ppm is switched to its own spec
    var["clock_mismatch_ppm"].setdefault("sd", float(clk_ppm.std()))
    # --leak-phase: the leakage angle relative to the signal is fixed per radio on real captures
    # (leak_phase.json: the radio's centre and run-to-run spread); off = uniform per run
    if leak_phase:
        _lp = _opt_in_json("leak_phase.json", "--leak-phase").get("configs", {}).get(cfg_dir, {}).get(radio)
        if _lp is None:
            print(f"  LEAK PHASE: no entry for {radio}/{cfg_dir} in leak_phase.json -- uniform per run")
        else:
            prof["leak_phase_rad"] = float(_lp[0])
            var["leak_phase_rad"] = {"kind": "gauss_u", "sd": float(_lp[1]), "wrap": True}
    # --channel: a propagation channel between the transmitter and the receiver (off = no key, so the
    # profile and the output are exactly as before)
    channel_per_burst, channel_fade = _as_bool(channel_per_burst), _as_bool(channel_fade)
    if (channel_per_burst or channel_fade) and not channel:
        raise ValueError("channel_per_burst / channel_fade need channel")
    if channel:
        _cb = _channel_bank(str(channel))                 # fail now, not at the first run
        prof["channel"] = {"bank": str(channel), "path": _cb["path"],
                           "per_burst": channel_per_burst, "fade": channel_fade}
    if fingerprint_only:
        _src = ("pa_clean" if pa_clean else "ripple_fit" if _rip is not None
                else "hammerstein" if _hamm else None)
        _fleet_nuisance(prof, var, log, cfg_dir, _src,
                        FP_SNR_DROP_DB if snr_drop_db is None else snr_drop_db,
                        per_radio_transient, taps_all=_taps_all)
    if sum(map(bool, (per_radio_iq_phase, iq_at_modulator, iq_before_pa, iq_after_pa))) > 1:
        raise SystemExit("--per-radio-iq-phase, --iq-at-modulator, --iq-before-pa and --iq-after-pa each place the "
                         "IQ block; use one")
    if leak_before_pa and leak_after_pa:
        raise SystemExit("--leak-before-pa and --leak-after-pa place the leak in two places; use one")
    # IQ / leak placement relative to the PA. Default (2026-12-06): the IQ block at the I/Q modulator, its image
    # inverse-calibrated so the stored values read at the output as they did with the block after the PA
    # (iq_inverse_cal), and the leak entering the PA with the burst (leak_before_pa). Both keys wherever the PA is
    # cubic; synth_run takes the bend from the run's own b and b5, so at b = b5 = 0 they change nothing. A profile
    # without placement keys gets the same. --iq-after-pa / --leak-after-pa give the earlier order and write their
    # own key. The opt-in placements apply the stored values as given.
    _cubic = prof["pa_kind"] == "cubic"
    if per_radio_iq_phase:
        _per_radio_iq_phase(prof, var, radio, cfg_dir)
    elif iq_before_pa:
        prof["iq_before_pa"] = True
    elif iq_after_pa:
        prof["iq_after_pa"] = True
    else:
        prof["iq_at_modulator"] = True
        if _cubic and not iq_at_modulator:
            prof["iq_inverse_cal"] = True
    if leak_after_pa:
        prof["leak_after_pa"] = True
    elif leak_before_pa and not _cubic:
        raise SystemExit(f"--leak-before-pa needs the cubic PA; {radio}/{cfg_dir} uses {prof['pa_kind']!r}")
    elif _cubic:
        prof["leak_before_pa"] = True
    if old_pn_level:
        prof["old_pn_level"] = True
    # --leak-lattice: the run's leak from the radio's measured groups, turned by the run's clock (_leak_lattice).
    # Key absent when off.
    if leak_lattice:
        prof["leak_lattice"] = _leak_lattice(radio, cfg_dir, prof, old_leakage)
        if leak_cal or leak_phase:
            print("  --leak-lattice sets each run's leak level and angle: --leak-tail-cal and --leak-phase have no effect")
    # --no-rx-dc: the real captures hold no receiver DC (433 MHz under -96 dB re the data, 915 and 2400 MHz under -77,
    # review/leakiq). The run's draw is kept, so no other draw moves. Key absent when off.
    if no_rx_dc:
        prof["no_rx_dc"] = True
        prof["rx_dc_frac"] = 0.0
    # --hw-frame: one clock for the terms fixed in the transmitter's I/Q frame (_hw_frame). Key absent when off.
    if hw_frame:
        prof["hw_frame"] = _hw_frame(prof, cfg_dir, random_pa_mod_phase, old_leakage)
    # --inburst-leak: the leak under the burst from its own per-radio table (_inburst_leak). Key absent when off.
    if inburst_leak:
        prof["inburst_leak"] = _inburst_leak(radio, cfg_dir, prof)
    # --leak-pn: the leak takes the burst's phase noise (it is the LO); the run's continuous process carries it through
    # the gaps. Key absent when off.
    if leak_pn:
        if not prof.get("pn_continuous"):
            raise SystemExit("--leak-pn takes the run's continuous phase noise into the gaps; not with --per-burst-pn")
        prof["leak_pn"] = True
    # --hw-image: the image at the modulator, turning at twice the leak's rate, from its own table (_hw_image), in place
    # of the carrier-frame IQ block. Key absent when off.
    if hw_image:
        if iq_after_pa or iq_before_pa or iq_at_modulator or per_radio_iq_phase:
            raise SystemExit("--hw-image replaces the IQ block; not with --iq-after-pa, --iq-before-pa, "
                             "--iq-at-modulator or --per-radio-iq-phase")
        prof["hw_image"] = _hw_image(radio, cfg_dir, prof)
    # --hw-swing: the swing in the transmitter's I/Q frame, a conj(s)^3 term (the PA's compression on a switched
    # mixer's output) and the breathing of the compression curve, with the run's clock (_hw_swing). Key absent when off.
    if hw_swing:
        if not hw_frame:
            raise SystemExit("--hw-swing turns the swing in the transmitter's I/Q frame; add --hw-frame")
        if pa_mod_full or pa_mod_shaped or static_swing:
            raise SystemExit("--hw-swing replaces the gain-89 modulation; not with --pa-mod-full, --pa-mod-shaped or "
                             "--static-swing")
        prof["hw_swing"] = _hw_swing(cfg_dir, prof)
    return prof, var


def _hw_swing(cfg_dir: str, prof: dict) -> dict:
    """--hw-swing: the gain-89 swing (and the gain-77 one) with the run's clock, in two measured parts (July, review
    2026-12-09), each as the six-column burst fit reads it at the run's first burst and turning at four times the
    leak's rate:
    - the conj(t)^3 term, size e^(j (angle + 4a)), a the --leak-lattice axis angle (data/swing_kap_table.json). Where
      the PA compresses (89_433, 89_915) size = eta / 3 x |b + 1.5 b5 m4| of the run's own PA (HW_SWING_ETA): the PA's
      squeeze on a switched mixer's output, which gives 1/3 for ideal square waves. Elsewhere the fleet's floor, which
      does not follow the cubic. At 89_433 the term keeps the I/Q-path block's waveform (envelope term and
      counter-turning pair); elsewhere conj(s)^3 alone.
    - a breathing of the compression curve, beta1 |s|^2 s + beta2 |s|^4 s, sized so the six-column fit's t|t|^2 and
      t|t|^4 columns swing at the measured ratios to the conj(t)^3 term (HW_SWING_BREATH), at every gain-89 config and
      77_915; on real captures the two swing in opposite directions. At 77_433 the real one is not coherent and is
      left out.
    At 89_433 the gain-89 modulation routes are off; at 89_915 and 89_2400 the gain-step route keeps its data gain step
    and tap swings, set with the term and the breathing by one joint solve at the first burst (what they leave of the
    measured values). Needs --leak-lattice and --hw-frame."""
    if "leak_lattice" not in prof:
        raise SystemExit("--hw-swing turns the swing with the run's --leak-lattice clock; add --leak-lattice")
    f = _opt_in_json("swing_kap_table.json", "--hw-swing")["fleet"][cfg_dir]
    out = {"angle": float(np.deg2rad(f["angle_deg"])), "no_route": cfg_dir == "89_433",
           "wave": prof.get("iq_path_cubic") or {"c3": [1.0, 0.0], "c3_env": [0.0, 0.0], "s5": [0.0, 0.0],
                                                 "s5_env": [0.0, 0.0]},
           "breath": ([[r, float(np.deg2rad(a))] for r, a in HW_SWING_BREATH[cfg_dir]]
                      if cfg_dir in HW_SWING_BREATH else None)}
    if cfg_dir in HW_SWING_ETA:
        out["eta"] = HW_SWING_ETA[cfg_dir]
    else:
        out["size"] = float(10 ** (f["median_db"] / 20))
    return out


def _hw_image(radio: str, cfg_dir: str, prof: dict) -> dict:
    """--hw-image: the run's IQ image as the burst fit reads it (the conj(t) column over c0; six columns at gain 89,
    four at gain 77), (re + j im) e^(j 2a) at the run's first burst plus a per-run scatter at sd_excess per axis
    (data/iq_image_table.json, July). a is the --leak-lattice axis angle, so the image turns with the run's clock at
    twice the leak's rate. Built at the modulator, before the LO's phases and the PA: the IQ imbalance is in the I/Q
    paths and the mixer. On real captures nothing of the image stays fixed against the carrier from run to run.
    Needs --leak-lattice."""
    if "leak_lattice" not in prof:
        raise SystemExit("--hw-image turns the image with the run's --leak-lattice clock; add --leak-lattice")
    d = _opt_in_json("iq_image_table.json", "--hw-image")
    if radio not in d["configs"].get(cfg_dir, {}):
        raise SystemExit(f"--hw-image: {radio} is not in data/iq_image_table.json for {cfg_dir} (the July radios only)")
    r = d["configs"][cfg_dir][radio]
    return {"z": [1e-3 * r["re"], 1e-3 * r["im"]], "sd": 1e-3 * r["sd_excess"]}


def _inburst_leak(radio: str, cfg_dir: str, prof: dict) -> dict:
    """--inburst-leak: the leak under the burst, as the burst fit over the data portion reads it (the constant column
    in units of the data rms, in the carrier's phase at the run start: the constant over c0 times |c0|, the units of
    the lattice table) = (K + slope z) e^(j a) + scatter, z and a the run's --leak-lattice draw
    (data/inburst_dc_table.json, July). K is per radio, the slope per config; the scatter is drawn per run, per axis, at
    the table's sd_excess (the spread with the fit's and the clock's noise taken off). The slope is a property of the
    runs (runs with a larger tail vector read a larger in-burst DC), not a stated mechanism. On real captures the
    in-burst leak moves 0.2-0.3 of the tail's converter step. The term is applied over the whole burst (INBURST_GATE);
    the data portion only is measured on real captures. Needs --leak-lattice."""
    if "leak_lattice" not in prof:
        raise SystemExit("--inburst-leak sets the leak under the burst from the run's --leak-lattice draw; add --leak-lattice")
    d = _opt_in_json("inburst_dc_table.json", "--inburst-leak")
    if radio not in d["configs"].get(cfg_dir, {}):
        raise SystemExit(f"--inburst-leak: {radio} is not in data/inburst_dc_table.json for {cfg_dir} (the July radios only)")
    r, s = d["configs"][cfg_dir][radio], d["slope"][cfg_dir]
    return {"K": [1e-3 * r["re"], 1e-3 * r["im"]], "slope": [s["re"], s["im"]], "sd": 1e-3 * r["sd_excess"],
            "six": cfg_dir.startswith("89")}


def _leak_lattice(radio: str, cfg_dir: str, prof: dict, old_leakage: bool) -> dict:
    """--leak-lattice: the radio's leak groups from data/leak_lattice_table.json (July). The run's leak in the carrier
    frame at the run start is z e^(j a): z = one group's centre (picked with its weight) plus its scatter inside the
    group, a = (P + q0) / 4, P the run's clock. At gain 89 P is the phase of the swing as the burst fit reads it
    (c1 / c0), taken within pi of the run's drawn start phase; at gain 77, which has no swing here, P is drawn around
    the fleet's start phase. Lengths in amplitude ratio to the data rms, angles in rad."""
    if cfg_dir not in LEAK_LATTICE_CONFIGS:
        raise SystemExit(f"--leak-lattice: passed at {', '.join(LEAK_LATTICE_CONFIGS)} only; not at {cfg_dir}")
    if old_leakage:
        raise SystemExit("--leak-lattice needs the leak tone at its offset from the carrier; not with --old-leakage")
    _full = prof["pa_mod_inband"] or prof["pa_mod_broadband"] or prof["pa_mod_shaped"]
    if cfg_dir.startswith("89") and (not prof["pa_mod_enabled"] or _full):
        raise SystemExit(f"--leak-lattice at {cfg_dir} takes the run's clock from the gain-89 swing; not with "
                         f"--no-gain89-mod, --pa-mod-full or --pa-mod-shaped")
    if cfg_dir.startswith("77") and prof["pa_mod_enabled"]:
        raise SystemExit(f"--leak-lattice at {cfg_dir}: not with --pa-mod-full or --pa-mod-shaped (the gain step "
                         f"there would turn the carrier after the leak is set)")
    d = _opt_in_json("leak_lattice_table.json", "--leak-lattice")
    e = d["configs"][cfg_dir].get(radio)
    if e is None:
        raise SystemExit(f"--leak-lattice: {radio} is not in data/leak_lattice_table.json "
                         f"({len(d['configs'][cfg_dir])} July radios at {cfg_dir})")
    w = np.array([g["w"] for g in e["groups"]], float)
    out = {"q0_rad": float(np.deg2rad(d["q0_deg"][cfg_dir])),
           "w": (w / w.sum()).tolist(),
           "centre": [[1e-3 * g["re"], 1e-3 * g["im"]] for g in e["groups"]],
           "sd": [[1e-3 * g["sd_along"], 1e-3 * g["sd_across"]] for g in e["groups"]]}
    if cfg_dir.startswith("89"):
        # the read swing sits near the run's drawn start phase, turned on the gain-step route by the cubic swing's
        # direction (b_swing); on the I/Q-path route by nothing
        bs = prof["pa_mod"].get("b_swing") if prof.get("pa_mod_swing") and "iq_path_cubic" not in prof else None
        out.update(clock=None, swing_h_rad=float(np.angle(complex(*bs))) if bs else 0.0)
    else:
        # the start phase is the capture's, not the radio's: drawn around the fleet's (the median over the table's
        # radios) with the run-to-run spread inside a session
        sp = np.deg2rad([v["swing_phase_deg"] for v in d["configs"][cfg_dir].values()])
        cm = np.angle(np.mean(np.exp(1j * sp)))
        out["clock"] = [float(cm + np.median(np.angle(np.exp(1j * (sp - cm))))),
                        float(np.deg2rad(d["p_sd_deg"][cfg_dir]))]
    return out


def _hw_frame(prof: dict, cfg_dir: str, random_pa_mod_phase: bool, old_leakage: bool) -> dict:
    """--hw-frame: the samples turn at +f_d against the transmitter's I/Q frame (uhd_tx_shift_hz), so every term fixed
    in that frame turns against the data from one clock: the leak at -f_d and the gain-89 swing at -4 f_d. The run's
    clock is its capture delay tau (seconds), drawn per run; the swing starts at swing_phase_rad - 8 pi f_d tau and, with
    --leak-lattice, the gain-77 clock at the table's median - 8 pi f_d tau. tau's spread is the config's measured
    swing start spread over 8 pi f_d (pa_gain_mod.json phase_sd_rad: about 31-36 ms at every config); uniform over
    one leak turn with --random-pa-mod-phase. Sets the leak offset and the swing rate from f_d."""
    if old_leakage:
        raise SystemExit("--hw-frame turns the leak at -f_d; not with --old-leakage")
    pm = _pa_mod_params(cfg_dir)
    if pm is None or "phase_rad" not in pm:
        raise SystemExit(f"--hw-frame: no measured swing start for {cfg_dir} in pa_gain_mod.json")
    f_d = uhd_tx_shift_hz(prof["fc_hz"])
    prof["lo_leak_offset_hz"] = -f_d
    if prof["pa_mod_enabled"]:
        prof["pa_mod"]["freq_hz"] = -4 * f_d
    return {"f_d_hz": f_d, "uhd_rounding": "truncate (UHD up to 4.9)", "swing_phase_rad": pm["phase_rad"],
            "tau_sd_s": pm["phase_sd_rad"] / (8 * np.pi * f_d), "tau_uniform": bool(random_pa_mod_phase)}


def _burst_fit_c0_dc(ys: np.ndarray, t: np.ndarray, six: bool) -> tuple[np.ndarray, np.ndarray]:
    """(c0, constant) of each row of ys (k, BURST_LEN) over the data portion, from the in-burst table's fit: at gain 89
    six columns t, t|t|^2, t|t|^4, t*, 1, t*^3; at gain 77 the four of _burst_ls (t, t|t|^2, t*, 1)."""
    s = t[DATA_START:DATA_END].astype(complex)
    a2 = np.abs(s) ** 2
    cols = ([s, s * a2, s * a2 ** 2, np.conj(s), np.ones(len(s)), np.conj(s) ** 3] if six
            else [s, s * a2, np.conj(s), np.ones(len(s))])
    c = np.linalg.lstsq(np.stack(cols, 1), np.asarray(ys)[:, DATA_START:DATA_END].T, rcond=None)[0]
    return c[0], c[4 if six else 3]


def _burst_fit_cols6(ys: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The six-column burst fit of each row of ys over the data portion: coefficients (6, k) of t, t|t|^2, t|t|^4,
    t*, 1, t*^3 (the fit of review/hwframe at gain 89, and of the swing table at every config)."""
    s = t[DATA_START:DATA_END].astype(complex)
    a2 = np.abs(s) ** 2
    X = np.stack([s, s * a2, s * a2 ** 2, np.conj(s), np.ones(len(s)), np.conj(s) ** 3], 1)
    return np.linalg.lstsq(X, np.asarray(ys)[:, DATA_START:DATA_END].T, rcond=None)[0]


def _inburst_delta(b: np.ndarray, u: np.ndarray, t: np.ndarray, target: complex, six: bool, s0: complex) -> complex:
    """The size delta of the unit term u that makes the turning part of _burst_fit_c0_dc's constant read target on
    b + delta u, in the tables' units (the constant over c0 times |c0|: units of the data rms, in the carrier's phase).
    s0 is the constant of the same burst without the leak (its carrier-fixed part, which does not turn). With kap, lam
    the fit's constant and c0 of u and C, c0 those of b: (C - s0) + delta kap = target (c0 + delta lam) / g,
    g = |c0 + delta lam|, solved with g fixed and g updated (lam, the unit term's c0, is small: a few passes reach
    rounding)."""
    (cn, lam), (C, kap) = _burst_fit_c0_dc(np.array([b, u]), t, six)
    g = abs(cn)
    for _ in range(4):
        d = (target * cn / g - (C - s0)) / (kap - target * lam / g)
        g = abs(cn + d * lam)
    return complex(d)


def _inburst_gate() -> np.ndarray:
    """INBURST_GATE as a (BURST_LEN,) weight with raised-cosine edges of INBURST_EDGE samples."""
    g = np.zeros(BURST_LEN)
    a, b = INBURST_GATE
    g[a:b] = 1.0
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(INBURST_EDGE) + 0.5) / INBURST_EDGE)
    g[a:a + INBURST_EDGE] = ramp
    g[b - INBURST_EDGE:b] = ramp[::-1]
    return g


def _burst_ls(ys: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Least-squares coefficients (c0, c1, c2, c3) of each row of ys (k, BURST_LEN) on c0 t + c1 t|t|^2 + c2 t* + c3
    over the data portion: the burst fit of review/leakiq/leak_joint.py, c0 the carrier gain. Returns (4, k)."""
    s = t[DATA_START:DATA_END].astype(complex)
    X = np.stack([s, s * np.abs(s) ** 2, np.conj(s), np.ones(len(s))], 1)
    return np.linalg.lstsq(X, np.asarray(ys)[:, DATA_START:DATA_END].T, rcond=None)[0]


def _iq_path_wave(kap, src, phi, iqc, pa_par, pa_in, taps, lags, set_phase, rip_fir, s5=True):
    """One burst's I/Q-path compression product (block 7 at 89_433), before the burst's normalisation: kap conj(s)^3
    (with its envelope term) and, unless s5 is False, the counter-rotating conj(kap) s^5 pair, carried through the
    same linear steps as the burst. The I/Q paths are at baseband, before the mixer, so the LO phase phi (phase noise
    and the burst transient's phase) multiplies the product and the signal alike: built from src without it, then
    rotated."""
    rpn = np.exp(1j * phi) if phi is not None else None
    s0 = src * np.conj(rpn) if rpn is not None else src
    a2s = np.abs(s0) ** 2
    c3 = s0.conj() ** 3
    v = kap * (complex(*iqc["c3"]) * c3 + complex(*iqc["c3_env"]) * a2s * c3)
    if s5:
        v = v + np.conj(kap) * (complex(*iqc["s5"]) + complex(*iqc.get("s5_env", (0.0, 0.0))) * a2s) * s0 ** 5
    if rpn is not None:
        v = v * rpn
    # the same output gain as the compressed burst: _pa rescales its output to the input's data power, i.e.
    # divides the raw compressed burst by its rms (~0.76 at |b| 0.19)
    if pa_par["kind"] == "cubic":
        a2 = np.abs(pa_in[DATA_START:DATA_END]) ** 2
        raw = pa_in[DATA_START:DATA_END] * (1 + complex(pa_par["b_re"], pa_par["b_im"]) * a2 + pa_par["b5"] * a2 ** 2)
        v = v * np.sqrt(np.mean(a2) / np.mean(np.abs(raw) ** 2))
    v = _isi_wave(v, taps, lags)
    if set_phase is not None:
        v = v * set_phase
    if rip_fir is not None:
        v = np.convolve(v, rip_fir, mode="same")
    return v


def _swing_chain(b, pa_in, pa_par, rot, prof, iq_route, inband, taps, lags, set_phase, rip_fir):
    """Blocks 7-10 on the PA output b, before the burst's normalisation: the gain-step route's swings at the
    modulation phasor rot (the cubic, the in-band swing of --pa-mod-full, the taps), then the ISI, settling and
    ripple. rot None or iq_route: the cubic does not swing here."""
    if rot is not None and "b" in _PA_MOD_MODE and not iq_route:
        # the cubic modulated per burst, on the data portion only (the real
        # preamble barely carries it), contributing only its shape: its mean
        # complex gain is projected out, since the gain step below already
        # carries the whole measured line
        _db = (complex(*prof["pa_mod"]["b_swing"]) if prof.get("pa_mod_swing")
               else prof["pa_mod"]["b_amp"]) * rot
        _bm = _pa(pa_in, dict(pa_par, b_re=pa_par["b_re"] + _db.real, b_im=pa_par["b_im"] + _db.imag))[DATA_START:]
        b = b.copy()
        b[DATA_START:] = _bm * (np.vdot(_bm, b[DATA_START:]) / np.vdot(_bm, _bm))
    if inband is not None:
        _v = np.zeros(BURST_LEN, complex)
        _v[DATA_START:DATA_END] = (pa_in * np.abs(pa_in) ** 2)[DATA_START:DATA_END]
        _v = np.fft.ifft(np.fft.fft(_v) * inband) * (
            prof["pa_mod"]["inband_depth"] * complex(*prof["pa_mod"]["b_swing_measured"]) * rot)
        # its mean complex gain projected out, as for the cubic swing: the gain step carries it
        _ds = slice(DATA_START, DATA_END)
        _v[_ds] -= np.vdot(b[_ds], _v[_ds]) / np.vdot(b[_ds], b[_ds]) * b[_ds]
        b = b + _v
    if rot is not None and prof.get("pa_mod_swing") and "taps" in _PA_MOD_MODE:
        # the taps swing with the modulation (data portion, like the cubic):
        # taps_j = taps + c * r_j, c measured per lag
        _sw = dict(zip(prof["pa_mod"]["tap_swing_lags"], prof["pa_mod"]["tap_swing"]))
        _tj = [c + complex(*_sw.get(int(d), (0.0, 0.0))) * rot for c, d in zip(taps, lags)]
        _bj = _isi_wave(b, _tj, lags)
        b = _isi_wave(b, taps, lags)
        b[DATA_START:] = _bj[DATA_START:]
    else:
        b = _isi_wave(b, taps, lags)
    # measured settling: after the ISI, as fit_hammerstein removed it
    if set_phase is not None:
        b = b * set_phase
    if rip_fir is not None:
        b = np.convolve(b, rip_fir, mode="same")
    return b


def _per_radio_iq_phase(prof: dict, var: dict, radio: str, cfg_dir: str) -> None:
    """--per-radio-iq-phase: the radio's measured IQ phase (deg, data/iq_phase.json: its July mean m and the
    config's run spread e beyond the estimator floor) in place of the run's iq_phase_deg draw, and the IQ block moved
    to the modulator, before the burst transient, phase noise, PA and ISI (profile key iq_at_modulator). The new draw
    takes the same one word of the run's stream as the one it replaces (quantile -> gauss_u, gauss -> gauss), so no
    other draw moves. Amplitude keeps its draw."""
    _d = _opt_in_json("iq_phase.json", "--per-radio-iq-phase")
    _c = _d.get("configs", {}).get(cfg_dir)
    if _c is None or radio not in _c["radios"]:
        raise SystemExit(f"--per-radio-iq-phase: no entry for {radio}/{cfg_dir} in data/iq_phase.json "
                         f"(configs {sorted(_d.get('configs', {}))})")
    same = {"quantile": "gauss_u", "uniform": "gauss_u", "gauss_u": "gauss_u", "gauss": "gauss"}
    kind = var["iq_phase_deg"].get("kind", "fixed")
    if kind not in same:
        raise ValueError(f"--per-radio-iq-phase: cannot replace an iq_phase_deg draw of kind {kind!r}")
    m = float(_c["radios"][radio]["mean_deg"])
    var["iq_phase_deg"] = {"kind": same[kind], "mu": m, "sd": float(_c["excess_run_sd_deg"])}
    prof["iq_phase_deg"] = m
    prof["iq_at_modulator"] = True


@_ft.lru_cache(maxsize=4)
def _cfo_drift_ppm_cached(log_path, leak_path):
    log = json.loads(Path(log_path).read_text())
    fc = {}                                   # radio/token/cfg -> that session's carrier
    for k, v in log.items():
        p = k.split("/")
        _r = re.match(r"TX(.+?)_RX", p[0]) if len(p) == 3 else None
        if _r and v.get("fc_hz"):
            # radio from the session key, as profile_from_log selects rows
            # (the shipped log's tx_serial field named the wrong radio for two radios until 2026-12-06)
            fc[f"{_r.group(1)}/{p[0].rsplit('_', 1)[-1]}/{p[1].lstrip('g')}"] = v["fc_hz"]
    d = _load_versioned(_setting("LEAK_FILE"), LEAK_FORMAT)
    by = {}
    for k, runs in d["sessions"].items():
        cf = [x["cfo_hz"] for x in runs.values() if x.get("cfo_hz") is not None]
        if k in fc and len(cf) >= 10:
            by.setdefault(k.rsplit("/", 1)[0], []).append(np.mean(cf) / fc[k] * 1e6)
    sd = [np.std(v, ddof=1) for v in by.values() if len(v) >= 4]
    return float(np.percentile(sd, FP_CFO_DRIFT_PCT)) if len(sd) >= 5 else None


def _cfo_drift_ppm(log):
    """The reference's drift over hours (ppm): the spread of a radio's
    config-mean CFO within one session (the six configs are captured in turn),
    at the fleet's FP_CFO_DRIFT_PCT percentile. From the data folder in use."""
    return _cfo_drift_ppm_cached(str(_setting("LOG")), str(_setting("LEAK_FILE")))


def _fleet_nuisance(prof, var, log, cfg_dir, taps_src, snr_drop_db, per_radio_transient=False,
                    taps_all=None):
    """Fingerprint-only variation (default; --per-radio-nuisance turns it off).

    Device-fixed impairments stay per radio: CFO / clock, TX LO leakage, PA
    cubic, phase-noise level. The rest are drawn from the whole fleet each
    run, so they cannot identify a radio:
      transient_level_deg  Gaussian at the fleet mean and spread (it follows the
                      capture session); --per-radio-transient keeps the radio's own
      isi_shift_khz   Gaussian at the fleet spread (it follows the capture
                      day); with --raw-taps, one of the fleet's tap sets
      iq_amp/phase    the fleet's per-run values (mostly run noise)
      rx_dc_frac      the fleet's per-run values (receiver)
      snr_db          uniform from snr_drop_db below the fleet's p10 to its p90
      ref_ppm         spread widened by the hour-scale drift (_cfo_drift_ppm),
                      runs independent
    The pools come from the data folder in use."""
    rows = [v for k, v in log.items()
            if len(k.split("/")) == 3 and k.split("/")[1] == f"g{cfg_dir}"]
    q = np.linspace(0, 100, 101)
    for k_var, k_log in (("iq_amp_db", "iq_amp_db"), ("iq_phase_deg", "iq_phase_deg"),
                         ("rx_dc_frac", "rx_dc_frac")):
        x = np.array([v[k_log] for v in rows if v.get(k_log) is not None], float)
        var[k_var] = {"kind": "quantile", "q": [float(z) for z in np.percentile(x, q)],
                      "source": f"fleet, {len(x)} runs"}
    s = np.array([v["snr_mean_db"] for v in rows if v.get("snr_mean_db") is not None], float)
    var["snr_db"] = {"kind": "uniform", "lo": float(np.percentile(s, 10) - snr_drop_db),
                     "hi": float(np.percentile(s, 90))}
    if prof.get("transient_fleet") and not per_radio_transient:
        m, sd = prof["transient_fleet"]
        var["transient_level_deg"] = {"kind": "gauss", "mu": m, "sd": sd, "lo": 0.0}
    _drift = _cfo_drift_ppm(log)
    if _drift is not None:
        var["ref_ppm"]["sd"] = float(np.hypot(var["ref_ppm"]["sd"], _drift))
        var["ref_ppm"]["drift_ppm"] = _drift
        # independent runs (at the measured phi a dataset would barely move)
        var["ref_ppm"]["phi"] = 0.0
    if prof.get("isi_base") is not None:
        # shifts are centred on 0 by construction
        var["isi_shift_khz"] = {"kind": "gauss", "mu": 0.0,
                                "sd": prof["isi_shift_fleet_sd_khz"]}
        return
    lags = prof["isi_taps"]["lags"]
    pool, names = [], []
    for k, tp in sorted((taps_all if taps_all is not None else json.loads(_setting("TAPS").read_text())).items()):
        if not k.endswith(f"/{cfg_dir}"):
            continue
        b = tp.get(taps_src) if taps_src else tp
        if isinstance(b, dict) and b.get("c_inject") is not None and \
                list(b.get("lags", tp.get("lags", []))) == list(lags):
            pool.append([[c[0], c[1]] for c in b["c_inject"]])
            names.append(k.split("/")[0])
    if len(pool) >= 2:
        var["isi_taps"] = {"kind": "pool", "pool": pool, "radios": names}


# ════════════════════════════════════════════════════════════════════════════
# synthesis
# ════════════════════════════════════════════════════════════════════════════
def _pn_amplitude(mask, n, fs):
    """The loop-invariant half of add_phase_noise: the shaped amplitude
    spectrum, computed once per run. Together with _pn_draw it reproduces
    add_phase_noise exactly for the same seed and the same nyquist_half."""
    m = sorted(mask, key=lambda x: x[0])
    mf = np.array([x[0] for x in m], float)
    ml = np.array([x[1] for x in m], float)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    psd = np.zeros(len(freqs))
    psd[1:] = np.interp(np.log10(freqs[1:]), np.log10(mf), ml)
    S = np.zeros(len(freqs))
    S[1:] = 10.0 ** (psd[1:] / 10.0)
    amp = np.sqrt(S * n * fs / 2.0)
    amp[0] = 0.0
    return amp


def _pn_draw(amp, n, rng, nyquist_half=False):
    """The per-burst half: one white draw, shaped, back to the time domain. For even n the
    last bin is real at full power; nyquist_half (--pn-nyquist-half) gives it half, as before
    2026-11-21 (docs/derivations/pn_nyquist_bin.md)."""
    noise = (rng.standard_normal(len(amp))
             + 1j * rng.standard_normal(len(amp))) / np.sqrt(2.0)
    noise[0] = 0.0
    if n % 2 == 0:
        noise[-1] = noise[-1].real if nyquist_half else noise[-1].real * np.sqrt(2.0)
    return np.fft.irfft(amp * noise, n=n)


def _hash_child(rng):
    """A deterministic Generator from rng's current state, without advancing rng."""
    h = hashlib.sha256(repr(rng.bit_generator.state).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:16], "little"))


# One substream per block, named by its tag. A substream leaves the run's generator where
# it is, so switching a block on or off cannot move the run's other draws, and the tag
# keeps two blocks off the same stream. A new block takes a new tag with a new integer;
# the existing tags reproduce the streams built before tags existed, bit for bit. Most
# streams are seeded [x, *salt, tag]; pn_run (0) and pa_mod_phase (4) are the two older
# constructions whose integer never enters a seed.
_RNG_TAGS = {"pn_run": 0, "pa_mod_bb": 1, "pn_far": 2, "channel": 3, "pa_mod_phase": 4,
             "gap_noise": 5, "leak_lattice": 6, "hw_clock": 7, "inburst_dc": 8, "hw_image": 9,
             "fast_noise": 10}          # fast_run.py's noise and floor (seeds its SFC64 stream)
assert len(set(_RNG_TAGS.values())) == len(_RNG_TAGS)


def _child_rng(rng, tag, *salt):
    """The substream of block `tag` (a key of _RNG_TAGS) from the run's generator rng;
    `salt` (integers) separates further, e.g. by radio and config."""
    if tag not in _RNG_TAGS:
        raise ValueError(f"_child_rng: unknown tag {tag!r}; add it to _RNG_TAGS with a new integer")
    c = _hash_child(rng)
    if tag == "pn_run":                     # the child itself
        return c
    x = int(c.integers(2**63))
    if tag == "pa_mod_phase":               # a child of a child
        return _hash_child(np.random.default_rng(x))
    if tag == "channel":                    # seeded through radio and config, then tagged
        return np.random.default_rng([_child_seed(rng, tag, *salt), _RNG_TAGS[tag]])
    return np.random.default_rng([x, *salt, _RNG_TAGS[tag]])


def _child_seed(rng, tag, *salt):
    """The integer seed under a substream, for a block that records it in the ground truth
    (below 2^53, so a float holds it exactly). Only "channel" has one."""
    if tag != "channel":
        raise ValueError(f"_child_seed: only the channel records its seed, not {tag!r}")
    x = int(_hash_child(rng).integers(2**63))
    return int(np.random.default_rng([x, *salt]).integers(2**53))


def _shift_lin(v, k):
    """v[n+k] with zero fill (a linear shift; np.roll would wrap)."""
    out = np.zeros_like(v)
    if k > 0:
        out[:-k] = v[k:]
    elif k < 0:
        out[-k:] = v[:k]
    else:
        out[:] = v
    return out


def _isi_wave(w, taps, lags):
    """Symbol-spaced ISI on the waveform, after the PA:
    out[n] = w[n] + sum_d c_d w[n - d*SPS] (delay convention, as in the fits).
    Zero-filled, not circular."""
    out = w.copy()
    for c, d in zip(taps, lags):
        out = out + c * _shift_lin(w, -int(d) * SPS)
    return out


def _pa(x, pa):
    """Memoryless PA (add_pa_nonlinearity 'cubic' / 'rapp'), normalised on the
    data portion as in the fit. A nonzero b5 (--pa-quintic) adds b5 u|u|^4 to the cubic."""
    if pa["kind"] not in ("rapp", "cubic"):
        return x
    b5 = pa.get("b5", 0j)
    if pa["kind"] == "cubic" and b5:
        sl = slice(DATA_START, DATA_END)
        s0 = np.sqrt(np.mean(np.abs(x[sl]) ** 2))
        u = x / s0
        a2 = np.abs(u) ** 2
        u = u * (1 + complex(pa.get("b_re", 0.0), pa.get("b_im", 0.0)) * a2 + b5 * a2 ** 2)
        return u * (s0 / np.sqrt(np.mean(np.abs(u[sl]) ** 2)))
    return add_pa_nonlinearity(x, model=pa["kind"],
                               b=complex(pa.get("b_re", 0.0), pa.get("b_im", 0.0)),
                               A=pa.get("A", 1e6), p=pa.get("p", 3.0),
                               norm_slice=slice(DATA_START, DATA_END))


def _breath_wave(beta, src, phi, pa_par, pa_in, taps, lags, set_phase, rip_fir, q=1):
    """--hw-swing: one burst's breathing term, beta |s|^(2q) s (q 1: the cubic's, q 2: the quintic's), built as
    _iq_path_wave builds its term (from src, which carries the LO phases, the PA output gain, then the same linear
    steps as the burst)."""
    v = beta * np.abs(src) ** (2 * q) * src
    if pa_par["kind"] == "cubic":
        a2 = np.abs(pa_in[DATA_START:DATA_END]) ** 2
        raw = pa_in[DATA_START:DATA_END] * (1 + complex(pa_par["b_re"], pa_par["b_im"]) * a2 + pa_par["b5"] * a2 ** 2)
        v = v * np.sqrt(np.mean(a2) / np.mean(np.abs(raw) ** 2))
    v = _isi_wave(v, taps, lags)
    if set_phase is not None:
        v = v * set_phase
    if rip_fir is not None:
        v = np.convolve(v, rip_fir, mode="same")
    return v


def _iq_mu_nu(a_db, phi_deg):
    """add_iq_imbalance(x, a_db, phi_deg) = mu x + nu conj(x): the two coefficients."""
    g_i, g_q, ph = 10 ** (-a_db / 40.0), 10 ** (a_db / 40.0), np.deg2rad(phi_deg)
    p = np.sqrt((g_i ** 2 + g_q ** 2) / 2.0)
    return (g_i + g_q * np.exp(1j * ph)) / (2 * p), (g_i - g_q * np.exp(-1j * ph)) / (2 * p)


# _iq_inverse: the largest image gain |rho_m| / |rho| it will apply (the shipped radios need at most 2.4)
IQ_INVERSE_MAX_GAIN = 4.0
NOISE_FREE_SNR_DB = 100.0       # snr_db at or above this asks for no noise: synth_run's noise-budget warning stays quiet


def _iq_inverse(rho, x, b, b5):
    """Default IQ placement: the image ratio rho_m = nu_m / mu at the modulator that reads as rho = nu / mu after the PA.

    A widely linear reader reports beta / conj(alpha), the output's projections on conj(t) and t (t the unit burst).
    With the IQ block after the PA it reads (mu / conj(mu)) rho. With x = mu (t + rho_m conj(t)) into the PA,
    A(w) = w + b|w|^2 w + b5|w|^4 w (phase-equivariant, input scale normalised), it reads, to first order in rho_m,
    (mu / conj(mu)) (P rho_m + Q conj(rho_m)) / conj(alpha0), with means over the data portion of the unit burst:
    P = <|t|^2 (1 + 2b|t|^2 + 3b5|t|^4)>, Q = <t^4 (b + 2b5|t|^2)>, alpha0 = <|t|^2 (1 + b|t|^2 + b5|t|^4)>.
    Returns the solution of P rho_m + Q conj(rho_m) = rho conj(alpha0). Cubic: P = 1 + 2b m4, Q = b mu4, alpha0 =
    1 + b m4. x: the shaped burst (any scale).

    Returns None where the solve is ill-conditioned: |rho_m| / |rho| reaches |alpha0| / ||P| - |Q|| at the worst image
    phase, and where |P| - |Q| <= |alpha0| / IQ_INVERSE_MAX_GAIN the caller applies the stored values as given. On SRRC
    QPSK bursts that is real b between about -0.25 and -0.68; the shipped radios reach at most 2.4."""
    w = np.asarray(x[DATA_START:DATA_END], complex)
    w = w / np.sqrt(np.mean(np.abs(w) ** 2))
    a2 = np.abs(w) ** 2
    P = np.mean(a2 * (1 + 2 * b * a2 + 3 * b5 * a2 ** 2))
    Q = np.mean(w ** 4 * (b + 2 * b5 * a2))
    a0 = np.mean(a2 * (1 + b * a2 + b5 * a2 ** 2))
    if abs(P) - abs(Q) <= abs(a0) / IQ_INVERSE_MAX_GAIN:
        return None
    c = rho * np.conj(a0)
    return (np.conj(P) * c - Q * np.conj(c)) / (abs(P) ** 2 - abs(Q) ** 2)


def _pa_leak_terms(x, pa, ell):
    """Leak before the PA (default where the PA bends; --leak-after-pa: off): what the cubic PA adds to a leak `ell` that enters with the burst `x`, beyond the leak itself.

    D = s0 g [A(u + l) - A(u) - A(l)], A(w) = w + b|w|^2 w + b5|w|^4 w, u = x / s0 (s0 the data rms, as _pa),
    g = 1 / rms_data(A(u)) (the burst's own rescale), l = ell / (s0 g). x, ell: (BURST_LEN,) complex, ell in the
    PA output's units. D = 0 wherever x = 0; to first order D = (2b|u|^2 + 3b5|u|^4) ell + (b u^2 + 2b5|u|^2 u^2) conj(ell)."""
    b = complex(pa.get("b_re", 0.0), pa.get("b_im", 0.0))
    b5 = pa.get("b5", 0j)
    if pa["kind"] != "cubic" or (b == 0 and b5 == 0):
        return np.zeros(len(x), complex)
    sl = slice(DATA_START, DATA_END)
    s0 = np.sqrt(np.mean(np.abs(x[sl]) ** 2))

    def _a(w):
        a2 = np.abs(w) ** 2
        return w + b * a2 * w + b5 * a2 ** 2 * w
    u = x / s0
    g = 1.0 / np.sqrt(np.mean(np.abs(_a(u)[sl]) ** 2))
    lh = ell / (s0 * g)
    return s0 * g * (_a(u + lh) - _a(u) - _a(lh))


# --static-swing: the band the swing is kept in, the SRRC pulse's band edge (0.675 MHz)
STATIC_SWING_BAND_HZ = (1 + BETA) * FS / SPS / 2


def _static_swing(b: np.ndarray, s: np.ndarray, kap: complex, coef: dict) -> np.ndarray:
    """--static-swing: the burst's static distortion, in band, times the modulation phasor.

    b, s: (BURST_LEN,) complex. b is the burst after the PA, ISI, settling and ripple; s is the PA input
    (times the measured settling where that route is used), so b - c s is what those blocks did, with
    c = <s, b> / <s, s> over the data portion. kap: this burst's I/Q-path coefficient, -K r_j (complex).
    coef: (re, im) pairs "co", "ctr" (per K) and "co2", "ctr2" (per K^2), as measured against the phasor.
    Returns (BURST_LEN,) complex w = F[b - c s] (co kap + ctr conj(kap) + co2 kap^2 + ctr2 conj(kap)^2),
    F keeping |f| <= STATIC_SWING_BAND_HZ (Hz), so the regrowth is left as it is.
    """
    sl = slice(DATA_START, DATA_END)
    c = np.vdot(s[sl], b[sl]) / np.vdot(s[sl], s[sl])
    keep = np.abs(np.fft.fftfreq(len(b), 1.0 / FS)) <= STATIC_SWING_BAND_HZ
    d = np.fft.ifft(np.fft.fft(b - c * s) * keep)
    a1, b1, a2, b2 = (complex(*coef[k]) for k in ("co", "ctr", "co2", "ctr2"))
    return d * (a1 * kap + b1 * np.conj(kap) + a2 * kap ** 2 + b2 * np.conj(kap) ** 2)


def synth_run(prof, var, rng, state, n_bursts, data_symbols=None, first_burst=0):
    """One run: draw its parameters, then build the burst train.

    first_burst (optional): generate bursts first_burst ... first_burst+n_bursts-1
    of a longer run, so the time-dependent parts (the gain-89 PA modulation, the
    CFO and leakage phase) are where they would be that far into the run; the
    sampling grid stays relative to the first generated burst. 0 = run start.

    data_symbols (optional): the run's N_DATA QPSK symbols, e.g. from a real
    TX file. The random draw still happens, so every other draw is unchanged.

    Impairment order:

      once per run   SRRC(ZC preamble + random QPSK) -> IQ (at the modulator, inverse-calibrated where the PA
                     bends)  [x settling, cubic route]
      once per run   one phase-noise process across all bursts [not with --per-burst-pn]
      per burst      phase noise (own draw, or the run's slice) -> PA (with the leak's cross terms) -> ISI
                     -> [settling, measured route]
                     -> [ripple FIR] -> TX leakage tone -> [channel, --channel]
                     -> CFO -> RX DC -> timing -> AWGN
      once per run   BB60 receive filter -> additive floor
      (--iq-after-pa --leak-after-pa, the order before 2026-12-06: IQ after the ripple FIR, no cross terms)

    Everything after the SRRC is at sample rate. PA before ISI: the PA is in
    the transmitter and the ISI is everything after it (the other order fits
    12x worse). Each settling route sits where its fit put it: the fitted cubic
    before the PA, the measured shape after the ISI. Leakage is added before
    the CFO so it lands at the CFO offset; RX DC after it, at 0 Hz.
    """
    p = {}
    for k, spec in var.items():
        if k in ("isi_taps", "pa_mod_phase_rad"):     # drawn below, from their own streams
            continue
        p[k], state[k] = draw(spec, prof.get(k, 0.0), rng, state.get(k))
    p["cp0_samp"] = (p["cp0_samp"] + 0.5) % 1.0 - 0.5      # cyclic

    cfo_hz = p["ref_ppm"] * 1e-6 * prof["fc_hz"]
    # 'derived' (default): the sampling clock shares the LO's reference;
    # any other kind draws it independently
    if var.get("clock_mismatch_ppm", {}).get("kind", "derived") == "derived":
        mismatch = p["ref_ppm"] + prof["clock_offset_ppm"]
    else:
        mismatch = p["clock_mismatch_ppm"]
    p["clock_mismatch_ppm"] = mismatch     # record what was used
    advance = -mismatch * 1e-6 * BURST_SPACING     # +ppm => falling ramp
    lags = prof["isi_taps"]["lags"]
    taps = [complex(a, b) for a, b in prof["isi_taps"]["c"]]
    _ts = var.get("isi_taps", {})
    if _ts.get("kind") == "gauss" and _ts.get("rel_sd", 0) > 0:
        r = _ts["rel_sd"]
        taps = [c + complex(rng.normal(0, r * abs(c)), rng.normal(0, r * abs(c)))
                for c in taps]
    elif prof.get("isi_base") is not None:
        # fleet response slid by this run's shift (a knob; 0 = the fleet centre)
        taps = list(_isi_taps_from_shift(
            [complex(a, b) for a, b in prof["isi_base"]],
            p.get("isi_shift_khz", prof.get("isi_shift_khz", 0.0))))
    elif _ts.get("kind") == "pool":
        # one fitted tap set per run; the index goes into the ground truth
        p["isi_taps_pool_index"] = int(rng.integers(len(_ts["pool"])))
        taps = [complex(a, b) for a, b in _ts["pool"][p["isi_taps_pool_index"]]]
    pn = {"tangential_deg": p["pn_tangential_deg"],
          "radial_pct": p["pn_radial_pct"]}
    # mask levels are dB, so the knob is an offset
    pn_mask = ([(f, lv + p["pn_level_db"]) for f, lv in prof["pn_mask"]]
               if prof.get("pn_mask") else None)
    if prof.get("no_rx_dc"):            # --no-rx-dc: the run's draw is kept, its value not used
        p["rx_dc_frac"] = 0.0
    dc = p["rx_dc_frac"]

    # the same preamble every burst, as on the real TX; data drawn per run
    pre = PREAMBLE
    data = IDEAL[rng.integers(0, 4, N_DATA)]
    if data_symbols is not None:            # a given sequence; the draw above keeps the stream
        data = np.asarray(data_symbols, complex)
        assert data.shape == (N_DATA,), f"data_symbols must have {N_DATA} symbols"
    # The whole burst grid (preamble, data, null tail), so the ISI later sees
    # each symbol's true neighbours and also filters the preamble. The TX
    # reference stays clean.
    grid = np.concatenate([pre, data, np.zeros(N_TAIL, complex)])
    # Pulse shaping once per run (identical for every burst); the TX reference is
    # this waveform at unit data power. Phase noise is applied per burst to the
    # waveform, as an oscillator does.
    base = scipy.signal.upfirdn(SRRC, grid, up=SPS)[MF_DELAY:MF_DELAY + BURST_LEN]
    tx = (base / np.sqrt(np.mean(np.abs(base[DATA_START:DATA_END]) ** 2))
          ).astype(np.complex64)
    # IQ and leak placement (profile_from_log writes the keys; a profile without them gets the default): the IQ block
    # at the modulator unless iq_after_pa or iq_before_pa; the leak entering the PA unless leak_after_pa. Whether the
    # PA bends is the run's own b and b5, so a b set or drawn after profile_from_log is followed
    if sum(bool(prof.get(k)) for k in ("iq_at_modulator", "iq_before_pa", "iq_after_pa")) > 1:
        raise ValueError("profile: iq_at_modulator, iq_before_pa and iq_after_pa each place the IQ block; set one")
    if prof.get("leak_before_pa") and prof.get("leak_after_pa"):
        raise ValueError("profile: leak_before_pa and leak_after_pa place the leak in two places; set one")
    _b_run = complex(p["pa_b_re"], p["pa_b_im"])
    _b5_run = complex(prof.get("pa_b5_re", 0.0), prof.get("pa_b5_im", 0.0))
    _bends = prof["pa_kind"] == "cubic" and (_b_run != 0 or _b5_run != 0)
    _base0 = None       # the image-free burst, for the I/Q-path term, when the IQ block comes first
    _bimg = None        # --hw-image: the image's source conj(burst), through the same transient and normalisation
    if prof.get("hw_image"):
        # --hw-image: the carrier-frame IQ block is replaced by an image at the modulator that turns at twice the leak's
        # rate, added per burst below; the run's IQ draws are kept and not used
        _base0 = base
        _bimg = np.conj(base)
    elif not (prof.get("iq_after_pa") or prof.get("iq_before_pa")):
        # the I/Q modulator first (default; --per-radio-iq-phase, --iq-at-modulator), before the LO's phases (burst
        # transient, phase noise), the PA and the linear response, so the image goes through all of them as the
        # signal does. Default where the PA bends: the image inverse-calibrated (_iq_inverse) so it reads at the PA
        # output as the stored values; the opt-ins (iq_at_modulator without iq_inverse_cal) apply them as given
        _base0 = base
        if _bends and (prof.get("iq_inverse_cal") or not prof.get("iq_at_modulator")):
            _mu, _nu = _iq_mu_nu(IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
            _rho_m = _iq_inverse(_nu / _mu, base, _b_run, _b5_run)
            if _rho_m is None:
                warnings.warn(f"{prof.get('radio')}/{prof.get('config')}: the PA (b {_b_run:.4f}, b5 {_b5_run:.4f}) "
                              f"bends too far for the inverse IQ calibration (image gain over {IQ_INVERSE_MAX_GAIN:g}); "
                              "the stored image is applied as given at the modulator", stacklevel=2)
                _rho_m = _nu / _mu
            p["iq_mod_image_re"], p["iq_mod_image_im"] = float(_rho_m.real), float(_rho_m.imag)
            base = _mu * base + (_mu * _rho_m) * np.conj(base)
        else:
            base = add_iq_imbalance(base, IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
    # Burst transient, applied once per run: the measured phase-only shape
    # where one exists (applied after the ISI, per burst, as fit_hammerstein
    # removed it), else the cubic (folded into `base` before the PA, as fitted,
    # with the measured preamble part spliced in).
    _t = np.arange(BURST_LEN, dtype=float) / BURST_LEN
    _shape = prof.get("settling_shape")
    _set = [complex(a, b_) for a, b_ in prof.get("settling", [])]
    if prof.get("transient_shape") is not None:
        # fleet shape x this run's level (0 = no transient)
        _lv = p.get("transient_level_deg", prof.get("transient_level_deg", 0.0))
        _set = [_lv * complex(a, b_) for a, b_ in prof["transient_shape"]]
    # band ripple, applied per burst after the ISI by linear convolution
    # (np.convolve "same"), exactly the operator its taps were fitted with
    _rip_fir = (np.array([complex(a, b_) for a, b_ in prof["ripple_fir"]],
                         dtype=np.complex128)
                if prof.get("ripple_fir") else None)
    _set_phase = (np.exp(1j * np.deg2rad(np.interp(
        _t, np.asarray(_shape["t"]), np.asarray(_shape["phi_deg"]))))
        if _shape else None)
    _ph_t = None        # the cubic route's transient phase, for the I/Q-path term (below)
    if _set_phase is None and _set:
        _g = 1.0 + sum(c * _t ** (m + 1) for m, c in enumerate(_set))
        if prof.get("preamble_transient"):
            _g = _splice_preamble(_g, _t, prof["preamble_transient"])
        base = base * _g
        _ph_t = np.angle(_g)
        if _base0 is not None:
            _base0 = _base0 * _g
        if _bimg is not None:
            _bimg = _bimg * _g
    _sc0 = np.sqrt(np.mean(np.abs(base[DATA_START:DATA_END]) ** 2))
    base = base / _sc0
    if _bimg is not None:
        _bimg = _bimg / _sc0
    if _base0 is not None:      # its own normalisation, as the default burst's
        _base0 = _base0 / np.sqrt(np.mean(np.abs(_base0[DATA_START:DATA_END]) ** 2))
    _n_sym = N_PRE + N_DATA + N_TAIL
    _nyq = bool(prof.get("pn_nyquist_half"))   # --pn-nyquist-half, for every _pn_draw below
    _x_sym = np.arange(_n_sym) * SPS           # symbol instants in sample index
    _x_samp = np.arange(BURST_LEN)
    _pn_amp = (_pn_amplitude(pn_mask, _n_sym, FS / SPS)
               if pn_mask is not None else None)
    # Continuous phase noise (default): one draw for the whole run at symbol
    # rate, from a child generator so no other draw moves.
    _pn_run = None
    # PA modulation phase at the run's first burst, one per run from a child
    # generator: the measured start phase (variation spec 'pa_mod_phase_rad'),
    # or uniform without it (--random-pa-mod-phase, or no measurement)
    _pa_mod_phase = None
    if prof.get("pa_mod_enabled"):
        _crng = _child_rng(rng, "pa_mod_phase")
        if var.get("pa_mod_phase_rad"):
            _pa_mod_phase = draw(var["pa_mod_phase_rad"], prof["pa_mod_phase_rad"], _crng)[0]
        else:
            _pa_mod_phase = float(_crng.uniform(0, 2 * np.pi))
        p["pa_mod_phase_rad"] = _pa_mod_phase
    # --hw-frame: the run's capture delay tau, from its own stream (the draw above stays, on its own stream); the swing
    # starts where tau puts it, turning at -4 f_d (_hw_frame)
    _hw = prof.get("hw_frame")
    _tau = None
    if _hw is not None:
        _hrng = _child_rng(rng, "hw_clock")
        _tau = (float(_hrng.uniform(0.0, 1.0 / _hw["f_d_hz"])) if _hw["tau_uniform"]
                else float(_hrng.normal(0.0, _hw["tau_sd_s"])))
        p["hw_tau_s"] = _tau
        if _pa_mod_phase is not None:
            _pa_mod_phase = _hw["swing_phase_rad"] - 8 * np.pi * _hw["f_d_hz"] * _tau
            p["pa_mod_phase_rad"] = _pa_mod_phase
    # Strength of the modulation: the fleet's gain step and broadband levels, or, where the data
    # file has them per unit |b| ("per_b", 89_433), this radio's own |b| times those constants: on
    # real captures a more compressed PA has a proportionally stronger modulation, and that
    # strength identifies a radio across capture sessions (--fleet-pa-mod-size = the fleet's)
    _mod_amp, _bb_lv = None, None
    if _pa_mod_phase is not None:
        _mod_amp = prof["pa_mod"]["amp"]
        _bb_lv = dict(prof["pa_mod"].get("broadband", {}))
        if prof.get("pa_mod_per_b"):
            _absb = abs(complex(p["pa_b_re"], p["pa_b_im"])
                        - complex(*prof.get("pa_b_quintic_shift", (0.0, 0.0))))
            _k = prof["pa_mod"]["per_b"]
            if "amp" in _k:
                _mod_amp = _k["amp"] * _absb
            for _key, _kk in (("pre_rms", "bb_pre"), ("data_rms", "bb_data")):
                if _kk in _k:
                    _bb_lv[_key] = _k[_kk] * _absb
            p["pa_mod_amp"] = _mod_amp                 # into the ground truth
    # --iq-path-cubic: I/Q-path compression product, K = k3_per_amp x the modulation strength;
    # truth = kap = -K r at the run's first burst (complex, re unit data power)
    _iqc = prof.get("iq_path_cubic") if _pa_mod_phase is not None else None
    # --hw-swing: one conj(s)^3 term in place of the gain-89 modulation routes (below); their start-phase draw stays
    _hs = prof.get("hw_swing")
    if _hs is not None:
        _iqc = None
    _ssw = prof.get("static_swing") if _iqc is not None else None    # --static-swing, with the I/Q-path term
    if _iqc is not None:
        _iqK = _iqc["k3_per_amp"] * _mod_amp
        _iq0 = -_iqK * np.exp(1j * _pa_mod_phase)
        p["iq_path_c3_re"], p["iq_path_c3_im"] = float(_iq0.real), float(_iq0.imag)
        p["iq_path_s5_re"], p["iq_path_s5_im"] = _iqc["s5"]            # the counter-rotating pair used
        p["iq_path_s5_env_re"], p["iq_path_s5_env_im"] = _iqc.get("s5_env", (0.0, 0.0))
    # --leak-lattice: the run's group, its scatter inside the group (along, across) and, at gain 77, its clock, from
    # their own stream; the vector is set at the first burst, where the carrier gain and the swing are known
    _ll = prof.get("leak_lattice")
    _ll_draw = None
    # --inburst-leak: the run's scatter of the in-burst leak, per axis, from its own stream; the term is sized at the
    # first burst (below), once the run's lattice vector is set
    _ib = prof.get("inburst_leak")
    _ib_sc, _ib_d, _ib_g = None, None, None
    if _ib is not None:
        _ib_sc = complex(*(_ib["sd"] * _child_rng(rng, "inburst_dc").standard_normal(2)))
        p["inburst_dc_scatter_re"], p["inburst_dc_scatter_im"] = _ib_sc.real, _ib_sc.imag
        _ib_g = _inburst_gate()
    if _ll is not None:
        _lrng = _child_rng(rng, "leak_lattice")
        _ll_draw = (int(_lrng.choice(len(_ll["w"]), p=_ll["w"])), _lrng.standard_normal(3))
    # --hw-image: the run's image as the burst fit reads it (conj(t) column over c0) at the first burst's data centre,
    # (re + j im) e^(j 2a) + scatter, set at the modulator through the PA's first-order gain for an image, P = <|t|^2
    # (1 + 2b|t|^2 + 3b5|t|^4)>: the fit's t|t|^2 column takes the PA's own compression, so c0 is the linear gain and
    # the image reads P rho (the table's f_img). The PA's counter-turning term comes out of the PA. The clock angle a is the run's drawn
    # one, P' = the drawn swing start + the cubic swing's direction at gain 89, since the image is set before the first
    # burst; the lattice then uses the same P'
    _img = prof.get("hw_image")
    _rho0 = _P_pre = None
    if _img is not None or _hs is not None:
        if _ll["clock"] is None:
            _P_pre = _pa_mod_phase + _ll["swing_h_rad"]
        else:
            _P_pre = (_ll["clock"][0] - 8 * np.pi * _hw["f_d_hz"] * _tau if _hw is not None
                      else _ll["clock"][0] + _ll["clock"][1] * _ll_draw[1][2])
    # --hw-swing: the run's conj(t)^3 term as the six-column burst fit reads it (its coefficient over c0) at the first
    # burst, size e^(j (angle + 4a)): at 89_433 and 89_915 size = eta / 3 x |b + 1.5 b5 m4| of the run's PA (the PA's
    # compression on a switched mixer's output), elsewhere the measured floor; angle the fleet's (data/
    # swing_kap_table.json); and the breathing's targets, the measured ratios times it (HW_SWING_BREATH). Sized at the
    # first burst (below); all turn at four times the leak's rate
    _hs_t = _hs_k0 = _hs_bt = _hs_b0 = None
    if _hs is not None:
        if "eta" in _hs:            # where the PA compresses: the run's own cubic and quintic
            _m4 = np.mean(np.abs(base[DATA_START:DATA_END]) ** 4)
            _hs_size = _hs["eta"] / 3 * abs(_b_run + 1.5 * _b5_run * _m4)
        else:
            _hs_size = _hs["size"]
        _hs_t = _hs_size * np.exp(1j * (_hs["angle"] + _P_pre + _ll["q0_rad"]))
        p.update(hw_swing_re=_hs_t.real, hw_swing_im=_hs_t.imag)
        if _hs["breath"] is not None:
            # targets of the t|t|^2 and t|t|^4 columns' swings: the measured ratios times the run's conj(t)^3 target
            _hs_bt = [r * np.exp(1j * a) * _hs_t for r, a in _hs["breath"]]
            p.update(hw_breath3_re=_hs_bt[0].real, hw_breath3_im=_hs_bt[0].imag,
                     hw_breath5_re=_hs_bt[1].real, hw_breath5_im=_hs_bt[1].imag)
    if _img is not None:
        _isc = complex(*(_img["sd"] * _child_rng(rng, "hw_image").standard_normal(2)))
        _zi = complex(*_img["z"]) * np.exp(0.5j * (_P_pre + _ll["q0_rad"])) + _isc
        _a2 = np.abs(base[DATA_START:DATA_END]) ** 2
        _Pg = np.mean(_a2 * (1 + 2 * _b_run * _a2 + 3 * _b5_run * _a2 ** 2)) if _bends else 1.0
        _rho0 = complex(_zi / _Pg)
        p.update(img_re=_zi.real, img_im=_zi.imag, img_scatter_re=_isc.real, img_scatter_im=_isc.imag,
                 img_rho0_re=_rho0.real, img_rho0_im=_rho0.imag)
    # In-band cubic swing (--pa-mod-full): the cubic swing's measured direction at its own depth,
    # band-limited by the SRRC pulse's spectrum, so it moves the symbols but not the regrowth
    _inband = None
    if _pa_mod_phase is not None and prof.get("pa_mod_inband"):
        _inband = np.abs(np.fft.fft(SRRC, BURST_LEN))
        _inband = _inband / _inband.max()
    # Broadband part of the PA modulation (--pa-mod-full): the burst times a fixed pattern
    # that rotates with the modulation phasor, b (1 + m[n] r_j). m is white over the sample band,
    # drawn once per run from its own stream (so no other draw moves) and repeated every burst,
    # at the measured rms over the preamble and the data (pa_gain_mod.json "broadband").
    # --pa-mod-shaped: instead an additive pattern b + e[n] r_j, e drawn with the measured spectrum
    # of the real broadband part (pa_gain_mod.json "broadband_shape"; data portion and preamble
    # each their own), at rms per_b x |b| (the radio's own cubic, as the gain step)
    _bb = None
    if _pa_mod_phase is not None and prof.get("pa_mod_shaped"):
        _brng = _child_rng(rng, "pa_mod_bb")
        _s = prof["pa_mod"]["broadband_shape"]
        _fq = np.fft.fftfreq(BURST_LEN, 1.0 / FS)
        _lvs = ({k: _s["per_b"][k] * _absb for k in ("data", "pre")} if prof.get("pa_mod_per_b")
                else dict(_s["rms"]))
        _bb = np.zeros(BURST_LEN, complex)
        for _key, _seg in (("pre", slice(0, DATA_START)), ("data", slice(DATA_START, DATA_END))):
            _w = (_brng.standard_normal(BURST_LEN) + 1j * _brng.standard_normal(BURST_LEN)) / np.sqrt(2)
            _env = _key == "data" and "env_db" in _s      # the data part scales with the envelope
            _h = np.sqrt(10 ** (np.interp(_fq, _s["f_hz"], _s["data_db_pre" if _env else f"{_key}_db"]) / 10.0))
            _e = np.fft.ifft(np.fft.fft(_w) * _h)
            if _env:
                _e = _e * np.sqrt(10 ** (np.interp(np.abs(tx), _s["env_abs"], _s["env_db"]) / 10.0))
            _bb[_seg] = _e[_seg] * (_lvs[_key] / np.sqrt(np.mean(np.abs(_e[_seg]) ** 2)))
    elif _pa_mod_phase is not None and prof.get("pa_mod_broadband"):
        _brng = _child_rng(rng, "pa_mod_bb")
        _bb = (_brng.standard_normal(BURST_LEN) + 1j * _brng.standard_normal(BURST_LEN)) / np.sqrt(2)
        _lv = np.zeros(BURST_LEN)
        _lv[:DATA_START] = _bb_lv["pre_rms"]
        _lv[DATA_START:DATA_END] = _bb_lv["data_rms"]
        _bb = _bb * _lv
    if prof.get("pn_continuous"):
        assert BURST_SPACING % SPS == 0, "burst slots must sit on the symbol grid"
        _slot = BURST_SPACING // SPS
        _n_run = (n_bursts - 1) * _slot + _n_sym
        _full = [(f, lv + p["pn_level_db"]) for f, lv in prof["pn_curve"]]
        if prof.get("pn_sample_rate"):
            # --pn-sample-rate: the whole run's process at the sample rate, no interpolation
            _pn_run = _pn_draw(_pn_amplitude(_full, _n_run * SPS, FS), _n_run * SPS,
                               _child_rng(rng, "pn_run"), _nyq)
        else:
            _pn_run = _pn_draw(_pn_amplitude(_full, _n_run, FS / SPS), _n_run,
                               _child_rng(rng, "pn_run"), _nyq)
    # far-out phase noise (--pn-far), fresh per burst at the sample rate, from its own stream
    _far_amp, _far_rng = None, None
    if prof.get("pn_far_db") is not None:
        _fl = float(prof["pn_far_db"])
        # flat 0.5-1.5 MHz: above 1.6 MHz the real phase residual already sits at the model's
        _far_amp = _pn_amplitude([(1.0, -300.0), (4.99e5, -300.0), (5.0e5, _fl), (1.5e6, _fl),
                                  (1.6e6, -300.0), (FS / 2, -300.0)], BURST_LEN, FS)
        _far_rng = _child_rng(rng, "pn_far")
    # The gap between bursts (BURST_SPACING - BURST_LEN samples, plus the clock drift): the
    # transmitter loops a 6525-sample file whose last samples are zeros, so the gap is more
    # null tail, i.e. the leak tone, the receiver DC and noise, as on real captures. Its noise
    # comes from its own stream, so the run's other draws are unchanged. prof "gap_zero"
    # (--zero-gap) leaves the gap at exact zeros, as before 2026-11-16.
    _gap_rng = None if prof.get("gap_zero") else _child_rng(rng, "gap_noise")
    # White noise through the receive filter keeps sum(h^2) of its power; the
    # AWGN is scaled by it so the in-band SNR lands on target after filtering.
    _RX_RETAIN = 0.8734                      # sum(h^2) of RX_FIR
    # --leak-cal: the level injected so the null-tail tone reads as on real captures, whose tail
    # tone is the leakage table's level times a small gain plus a fixed coherent part
    # (leak_tail_cal.json); the ground truth keeps the table's level
    _leak_dbc = p["lo_leak_dbc"]
    if prof.get("leak_tail_cal") and _ll is None:
        _lc = prof["leak_tail_cal"]
        _leak_dbc = 10 * np.log10(10 ** ((_leak_dbc + _lc["gain_db"]) / 10.0) + 10 ** (_lc["add_dbc"] / 10.0))
        p["lo_leak_dbc_injected"] = float(_leak_dbc)
    _rx_fir = _setting("RX_FIR")
    if prof.get("rx_fir") == "flat-passband":
        _rx_fir = _setting("RX_FIR_FLAT")
        _RX_RETAIN = float(np.sum(_setting("RX_FIR_FLAT") ** 2))
    elif prof.get("rx_fir") == "tail":
        _rx_fir = _setting("RX_FIR_TAIL")
        _RX_RETAIN = float(np.sum(_setting("RX_FIR_TAIL") ** 2))

    # --channel: one realisation per run (static channel) or one per burst (block fading), drawn on
    # their own substream (tag 3) so switching the channel on moves no other draw
    _ch = prof.get("channel")
    if _ch:
        _bank = _channel_bank(_ch["bank"])
        # seed below 2^53 so the float ground truth holds it exactly: per-burst indices are
        # default_rng([chan_seed, 3]) -> pick(bank, ., n_bursts). Radio and config go into the
        # seed: the main stream's state repeats across configs of a radio for one --seed, and
        # without them every config (band, gain) got the same realisation in every run.
        _salt = (zlib.crc32(str(prof.get("radio", "")).encode()),
                 zlib.crc32(str(prof.get("config", "")).encode()))
        _chseed = _child_seed(rng, "channel", *_salt)
        _chrng = _child_rng(rng, "channel", *_salt)
        # one index per burst; a static channel repeats the run's one draw
        _chidx = (_chb.pick(_bank, _chrng, size=n_bursts) if _ch["per_burst"]
                  else np.full(n_bursts, _chb.pick(_bank, _chrng)))
        p["chan_idx"] = float(_chidx[0]) if not _ch["per_burst"] else -1.0
        p["chan_seed"] = float(_chseed)
        _ix = _chidx if _ch["per_burst"] else _chidx[:1]      # the realisations used, each once
        # the bank's wideband gain (sum |h|^2); what the burst sees in band is chan_fade_db below
        p["chan_gain_db"] = float(10 * np.log10(np.mean(10 ** (np.asarray(_bank["gain_db"], float)[_ix] / 10))))
        _chratio = []
        p["chan_rms_delay_ns"] = float(np.mean(np.asarray(_bank["rms_delay_ns"], float)[_ix]))

    rx = np.zeros(n_bursts * BURST_SPACING, dtype=np.complex64)
    # --rx-tail-fir: the AWGN kept apart and filtered on its own (tail-shaped filter)
    _rxn = None
    if prof.get("rx_noise_fir") == "tail":
        _rxn = np.zeros(n_bursts * BURST_SPACING, dtype=np.complex64)
        _RX_RETAIN = float(np.sum(_setting("RX_FIR_TAIL") ** 2))
    # transmit-envelope gate for the post-filter floor, from the waveform
    # before AWGN so it reaches ~0 where the TX is idle
    gate = np.zeros(n_bursts * BURST_SPACING, dtype=np.float32)
    # --hw-swing where the gain-step route stays: its data gain step and tap swings, set at the first burst (below)
    _step_amp, _prof_route = _mod_amp, prof
    _noise_cut_warned = False               # the noise-budget warning below, once per run
    for j in range(n_bursts):
        b = base
        if _bimg is not None:
            # --hw-image: the image at the modulator, turning at twice the leak's rate, referred to the first burst's
            # data centre, before the LO's phases and the PA
            b = base + _rho0 * np.exp(2j * 2 * np.pi * prof.get("lo_leak_offset_hz", 0.0) / FS * (
                np.arange(BURST_LEN) + (j + first_burst) * BURST_SPACING - (DATA_START + DATA_END) / 2)) * _bimg
        # the image-free burst through the same steps up to the PA (I/Q-path term source; IQ block first only)
        _bq = _base0 if (_iqc is not None or _hs is not None) else None
        _phi = None     # I/Q-path term: the LO phases applied to b, kept (samples, rad)
        # phase noise at symbol rate, interpolated up to sample rate (the curve
        # is defined up to the symbol-rate Nyquist)
        _ph_s = None
        if _pn_run is not None:
            # this burst's slice of the run-long process, by its nominal slot
            if prof.get("pn_sample_rate"):
                _ph_s = _pn_run[j * _slot * SPS:j * _slot * SPS + BURST_LEN]
            else:
                ph = _pn_run[j * _slot:j * _slot + _n_sym]
                _ph_s = np.interp(_x_samp, _x_sym, ph)
            b = b * np.exp(1j * _ph_s)
            # advance the main stream as the per-burst draw would (and discard
            # it), so the two phase-noise models differ only in phase noise
            if _pn_amp is not None:
                _pn_draw(_pn_amp, _n_sym, rng, _nyq)
        elif pn_mask is not None:
            ph = _pn_draw(_pn_amp, _n_sym, rng, _nyq)
            _ph_s = np.interp(_x_samp, _x_sym, ph)
            b = b * np.exp(1j * _ph_s)
        elif pn["tangential_deg"] > 0:          # fallback: no mask fitted yet
            ph = np.deg2rad(rng.normal(0, pn["tangential_deg"], _n_sym))
            _ph_s = np.interp(_x_samp, _x_sym, ph)
            b = b * np.exp(1j * _ph_s)
        if _bq is not None and _ph_s is not None:
            _bq = _bq * np.exp(1j * _ph_s)
        if _iqc is not None or _hs is not None:
            _phi = _ph_s
            # the burst transient is an LO phase too (it follows the carrier, not the gain), and on
            # real 89_433 the conj(s)^3 term does not turn with it between preamble and data
            if _ph_t is not None:
                _phi = _ph_t if _phi is None else _phi + _ph_t
        if _far_amp is not None:
            _ph_f = _pn_draw(_far_amp, BURST_LEN, _far_rng, _nyq)
            b = b * np.exp(1j * _ph_f)
            if _bq is not None:
                _bq = _bq * np.exp(1j * _ph_f)
            if _iqc is not None or _hs is not None:
                _phi = _ph_f if _phi is None else _phi + _ph_f
        # --leak-pn: the leak is the LO, so it takes the burst's own phase (the run's continuous process and the far
        # part) as the data does; below for the tone, its PA cross terms and the --inburst-leak term
        _lpn = None
        if prof.get("leak_pn"):
            _pl = np.zeros(BURST_LEN)
            if _ph_s is not None:
                _pl = _pl + _ph_s
            if _far_amp is not None:
                _pl = _pl + _ph_f
            _lpn = np.exp(1j * _pl)
        # radial (AM) filler: off unless --radial-filler (0 in every profile)
        if pn["radial_pct"] > 0:
            am = rng.normal(0, pn["radial_pct"] / 100.0, _n_sym)
            b = b * (1 + np.interp(_x_samp, _x_sym, am))
            if _bq is not None:
                _bq = _bq * (1 + np.interp(_x_samp, _x_sym, am))
        b = b / np.sqrt(np.mean(np.abs(b[DATA_START:DATA_END]) ** 2))
        if _bq is not None:
            _bq = _bq / np.sqrt(np.mean(np.abs(_bq[DATA_START:DATA_END]) ** 2))
        # --iq-before-pa: the IQ block on the PA input; every normalisation after it sees the image. The I/Q-path
        # term keeps the image-free input (the baseband I/Q paths come before the modulator)
        if prof.get("iq_before_pa"):
            _bq = b
            b = add_iq_imbalance(b, IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
        # PA, then ISI. This burst's PA-modulation phasor, shared by both parts:
        # (--hw-swing at 89_433: no route; at 89_915 and 89_2400 the gain-step route keeps its data gain step and tap
        # swings, set by the joint solve below, and its cubic swing is replaced by the breathing term)
        _rot = (np.exp(1j * (2 * np.pi * prof["pa_mod"]["freq_hz"] * (j + first_burst) * BURST_SPACING / FS
                             + _pa_mod_phase))
                if _pa_mod_phase is not None and not (_hs is not None and _hs["no_route"]) else None)
        _pa_par = {"kind": prof["pa_kind"], "b_re": p["pa_b_re"], "b_im": p["pa_b_im"],
                   "b5": complex(prof.get("pa_b5_re", 0.0), prof.get("pa_b5_im", 0.0)),
                   "A": prof.get("pa_A", 1e6), "p": 3.0}
        _pa_in = b
        b = _b_pa = _pa(_pa_in, _pa_par)
        _v_iq = None
        if _iqc is not None:
            # carried through the same linear steps as b (taps, settling, ripple) and added after
            # the normalisation, which is taken from b alone, so its magnitude swing is kept
            _kap = -_iqK * _rot
            _src = _pa_in if _bq is None else _bq      # image-free when the IQ block sits before the PA
            _v_iq = _iq_path_wave(_kap, _src, _phi, _iqc, _pa_par, _pa_in, taps, lags, _set_phase, _rip_fir)
        b = _swing_chain(b, _pa_in, _pa_par, _rot, _prof_route, _iqc is not None or _hs is not None, _inband, taps,
                         lags, _set_phase, _rip_fir)
        # --static-swing: what the PA, ISI, settling and ripple did to this burst, in band, swinging with the
        # I/Q-path phasor; formed from the burst before the I/Q-path term is added (phase noise and the cubic
        # route's transient are in both b and _pa_in, so they are not part of it)
        _w_sw = (_static_swing(b, _pa_in if _set_phase is None else _pa_in * _set_phase, _kap, _ssw)
                 if _ssw is not None else None)
        _v_hs = None
        if _hs is not None:
            # --hw-swing: the conj(s)^3 term (with the 89_433 block's envelope and counter-turning pair there) and,
            # where measured, the breathing beta1 |s|^2 s + beta2 |s|^4 s, all built from the image-free PA input as
            # the I/Q-path term is and turning at four times the leak's rate. At the first burst each is solved from
            # small probes so that the run's line at that rate in the six-column fit reads its target: conj(t)^3 over
            # c0 for the term, t|t|^2 and t|t|^4 over c0 for the breathing
            _src = _pa_in if _bq is None else _bq
            # this burst's values bound as defaults (each helper below is used only in this loop pass)
            _wave = lambda k, _src=_src, _phi=_phi, _pa_par=_pa_par, _pa_in=_pa_in: _iq_path_wave(  # noqa: E731
                k, _src, _phi, _hs["wave"], _pa_par, _pa_in, taps, lags, _set_phase, _rip_fir)
            _bwave = lambda k, q, _src=_src, _phi=_phi, _pa_par=_pa_par, _pa_in=_pa_in: _breath_wave(  # noqa: E731
                k, _src, _phi, _pa_par, _pa_in, taps, lags, _set_phase, _rip_fir, q)
            if j == 0 and _rot is not None:
                # where the gain-step route stays (89_915, 89_2400): one joint solve. Unknowns: kap (the conj(s)^3
                # term), beta1, beta2 (the breathing), and the route's data gain step and its two tap swings, all per
                # unit of their phasor at this burst. Readings, each as it is measured on real captures: the six-column
                # fit through the receive filter (conj(t)^3, t|t|^2, t|t|^4 over c0); the symbol-spaced taps -1 and +1
                # over the main tap of the parallel Hammerstein fit (measure_pa_mod_cubic.py); the data portion's
                # complex gain against the burst without the swing, the burst's phase set on its preamble
                # (july_fleet_blocks.py pamod, pa_gain_mod.json amp). Targets: the term's and the breathing's, and the
                # route's measured gain line and tap swings, which on real captures hold the term's and the
                # breathing's projections, so the route keeps what they leave. Each response is the part that turns
                # with the line (A of A x + B conj(x), from probes x and j x)
                _eps = 1e-4
                _b0r = _swing_chain(_b_pa, _pa_in, _pa_par, 0.0, prof, True, _inband, taps, lags, _set_phase,
                                    _rip_fir)
                _y0 = np.convolve(_b0r, _rx_fir, mode="same")
                _uh = tx[:BURST_LEN].astype(complex)
                _uh = _uh / np.sqrt(np.mean(np.abs(_uh[DATA_START:DATA_END]) ** 2))
                _hc = [_shift_lin(c, -d * SPS) for c in (_uh, _uh * np.abs(_uh) ** 2) for d in (-1, 0, 1)]
                if _rip_fir is not None:
                    _hc = [np.convolve(c, _rip_fir, mode="same") for c in _hc]
                _sh_ = slice(DATA_START + 50, DATA_END - 50)
                _H = np.stack(_hc, 1)[_sh_]
                _ds, _ps = slice(DATA_START, DATA_END), slice(0, DATA_START)

                def _reads(y, _H=_H, _sh_=_sh_, _y0=_y0, _ds=_ds, _ps=_ps):
                    yr = np.convolve(y, _rx_fir, mode="same")
                    c = _burst_fit_cols6(np.array([yr]), tx)[:, 0]
                    h = np.linalg.lstsq(_H, y[_sh_], rcond=None)[0]
                    g = (np.vdot(_y0[_ds], yr[_ds]) / np.vdot(_y0[_ds], _y0[_ds])
                         * np.exp(-1j * (np.angle(np.vdot(_y0[_ps], yr[_ps])) - np.angle(np.vdot(_y0[_ps], _y0[_ps])))))
                    return np.array([c[5] / c[0], c[1] / c[0], c[2] / c[0], h[0] / h[1], h[2] / h[1], g])

                _r0 = _reads(_b0r)
                _sw0 = dict(zip(prof["pa_mod"]["tap_swing_lags"], prof["pa_mod"]["tap_swing"]))

                def _tap_probe(d, x, _b_pa=_b_pa, _pa_in=_pa_in, _pa_par=_pa_par):
                    q = dict(prof, pa_mod=dict(prof["pa_mod"], tap_swing=[[1.0, 0.0] if int(k) == d else [0.0, 0.0]
                                                                           for k in prof["pa_mod"]["tap_swing_lags"]]))
                    return _swing_chain(_b_pa, _pa_in, _pa_par, x, q, True, _inband, taps, lags, _set_phase, _rip_fir)

                def _step_probe(x, _b0r=_b0r):
                    y = _b0r.copy()
                    y[DATA_START:] = y[DATA_START:] * (1.0 + x)
                    return y

                _unk = [lambda x, _b0r=_b0r, _wave=_wave: _b0r + _wave(x)]
                _rows, _tgt = [0], [_hs_t]
                if _hs_bt is not None:
                    _unk += [lambda x, _b0r=_b0r, _bwave=_bwave: _b0r + _bwave(x, 1),
                             lambda x, _b0r=_b0r, _bwave=_bwave: _b0r + _bwave(x, 2)]
                    _rows += [1, 2]
                    _tgt += list(_hs_bt)
                _taps_on = bool(prof.get("pa_mod_swing")) and "taps" in _PA_MOD_MODE
                _step_on = "data" in _PA_MOD_MODE
                if _taps_on:
                    _unk += [lambda x: _tap_probe(-1, x), lambda x: _tap_probe(1, x)]
                    _rows += [3, 4]
                    _tgt += [complex(*_sw0[-1]) * _rot, complex(*_sw0[1]) * _rot]
                if _step_on:
                    _unk += [_step_probe]
                    _rows += [5]
                    _tgt += [_mod_amp * _rot]
                _M = np.array([[((_reads(f(_eps)) - _r0)[i] - 1j * (_reads(f(1j * _eps)) - _r0)[i]) / (2 * _eps)
                                for f in _unk] for i in _rows])
                _x = np.linalg.solve(_M, np.array(_tgt))
                _hs_k0 = complex(_x[0])
                if _hs_bt is not None:
                    _hs_b0 = _x[1:3]
                    p.update(hw_breath_beta3_re=_hs_b0[0].real, hw_breath_beta3_im=_hs_b0[0].imag,
                             hw_breath_beta5_re=_hs_b0[1].real, hw_breath_beta5_im=_hs_b0[1].imag)
                _rest = [complex(v) / _rot for v in _x[len(_x) - 2 * _taps_on - _step_on:]]
                _cm1, _cp1 = (_rest[0], _rest[1]) if _taps_on else (0j, 0j)
                if _step_on:
                    _step_amp = _rest[-1]
                if _taps_on:
                    _prof_route = dict(prof, pa_mod=dict(prof["pa_mod"], tap_swing=[
                        [_c.real, _c.imag] for _c in ([_cm1, _cp1] if int(prof["pa_mod"]["tap_swing_lags"][0]) == -1
                                                      else [_cp1, _cm1])]))
                b = _swing_chain(_b_pa, _pa_in, _pa_par, _rot, _prof_route, True, _inband, taps, lags, _set_phase,
                                 _rip_fir)
                p.update(hw_swing_kap0_re=_hs_k0.real, hw_swing_kap0_im=_hs_k0.imag,
                         hw_route_step_re=_step_amp.real, hw_route_step_im=_step_amp.imag,
                         hw_route_tap_m1_re=_cm1.real, hw_route_tap_m1_im=_cm1.imag,
                         hw_route_tap_p1_re=_cp1.real, hw_route_tap_p1_im=_cp1.imag)
            elif j == 0:
                _eps = 1e-4
                # the probes are read through the receive filter: it cuts the wideband terms' regrowth, which moves
                # their columns (0.78 of the unfiltered increment for |s|^2 s at 77_915, 0.85 for |s|^4 s)
                _pf = lambda ys: _burst_fit_cols6(np.array([np.convolve(y, _rx_fir, mode='same')  # noqa: E731
                                                            for y in ys]), tx)
                _b0r = b                            # no route here (89_433, gain 77)
                _cf = _pf([_b0r, b, b + _wave(_eps), b + _wave(1j * _eps)])
                _rd = _cf[5] / _cf[0]
                _r1, _rj = (_rd[2] - _rd[1]) / _eps, (_rd[3] - _rd[1]) / _eps
                _rA = (_r1 - 1j * _rj) / 2          # the kap part of the column5 response
                # the run's line at four times the leak's rate reads the kap part only (rA kap); the conj(kap) part
                # (the 89_433 block's counter-turning pair) turns the other way
                _t5 = _hs_t - (_rd[1] - _rd[0])
                _hs_k0 = complex(_t5 / _rA)
                p.update(hw_swing_kap0_re=_hs_k0.real, hw_swing_kap0_im=_hs_k0.imag)
                if _hs_bt is not None:
                    # the targets are the whole t|t|^2 and t|t|^4 swings: the conj(s)^3 term's own share of each,
                    # read as an increment over the burst without it, is taken off; then beta1 |s|^2 s + beta2 |s|^4 s
                    # from the 2 x 2 response of the two columns to the two terms
                    _b1 = b + _wave(_hs_k0)
                    _cf = _pf([_b0r, _b1, _b1 + _bwave(_eps, 1), _b1 + _bwave(_eps, 2), b, b + _wave(1j * _hs_k0)])
                    _rd = _cf[[1, 2]] / _cf[0]
                    _M = np.array([[_rd[0, 2] - _rd[0, 1], _rd[0, 3] - _rd[0, 1]],
                                   [_rd[1, 2] - _rd[1, 1], _rd[1, 3] - _rd[1, 1]]]) / _eps
                    # the route's share, and the kap part of the term's share (its line; the conj(kap) part turns
                    # the other way): with share(k) = A k + B conj(k), A k0 = (share(k0) - j share(j k0)) / 2
                    _sh = ((_rd[:, 1] - _rd[:, 4]) - 1j * (_rd[:, 5] - _rd[:, 4])) / 2
                    _hs_b0 = np.linalg.solve(_M, np.array(_hs_bt) - (_rd[:, 4] - _rd[:, 0]) - _sh)
                    p.update(hw_breath_beta3_re=_hs_b0[0].real, hw_breath_beta3_im=_hs_b0[0].imag,
                             hw_breath_beta5_re=_hs_b0[1].real, hw_breath_beta5_im=_hs_b0[1].imag)
            _r4 = np.exp(4j * 2 * np.pi * prof.get("lo_leak_offset_hz", 0.0) / FS * (j + first_burst) * BURST_SPACING)
            _v_hs = _wave(_hs_k0 * _r4)
            if _hs_b0 is not None:
                _v_hs = _v_hs + _bwave(_hs_b0[0] * _r4, 1) + _bwave(_hs_b0[1] * _r4, 2)
        _n = np.sqrt(np.mean(np.abs(b[DATA_START:DATA_END]) ** 2))
        _b_pre = b
        if _w_sw is not None:
            b = (b + _v_iq + _w_sw) / _n
        else:
            b = b / _n if _v_iq is None else (b + _v_iq) / _n
        if _v_hs is not None:
            b = b + _v_hs / _n
        if _ll_draw is not None and j == 0:
            # --leak-lattice: this run's leak z e^(j a) in the carrier frame of the burst fit (c0), a = (P + q0) / 4.
            # Gain 89: P = the phase of the swing in b_pa = c1 / c0 at the run start: the burst is formed at 8 phases
            # of the modulation phasor and the e^(j phi) harmonic of its b_pa taken (the fit's e^(-j theta b) term;
            # the s^5 pair is the other harmonic); c0 = the burst's carrier gain averaged over the phasor. The gain
            # step after the normalisation scales c0 and c1 alike, so it is left out. P is taken within pi of the
            # run's drawn start phase (turned by the cubic swing's direction), so it follows the draw without a
            # branch jump. Gain 77 (no swing): P drawn around the fleet's start phase, c0 of the burst. Set before
            # the leak is used
            if _ll["clock"] is None and _hs is not None:
                # --hw-swing at gain 89: the swing is set from the drawn clock (above), so P is that clock
                _c0 = complex(_burst_ls(np.array([b]), tx)[0, 0])
                _P = _P_pre
            elif _ll["clock"] is None:
                _ph = 2 * np.pi * np.arange(8) / 8
                _ys = []
                for _f in _ph:
                    if _iqc is not None:
                        _k = -_iqK * np.exp(1j * _f)
                        _y = _b_pre + _iq_path_wave(_k, _src, _phi, _iqc, _pa_par, _pa_in, taps, lags, _set_phase,
                                                    _rip_fir)
                        if _ssw is not None:
                            _y = _y + _static_swing(_b_pre, _pa_in if _set_phase is None else _pa_in * _set_phase,
                                                    _k, _ssw)
                    else:
                        _y = _swing_chain(_b_pa, _pa_in, _pa_par, np.exp(1j * _f), prof, False, _inband, taps, lags,
                                          _set_phase, _rip_fir)
                    _ys.append(_y / _n)
                _cf = _burst_ls(np.array(_ys), tx)
                _c0 = complex(np.mean(_cf[0]))
                _P = np.angle(np.mean(_cf[1] / _cf[0] * np.exp(-1j * _ph)) * np.exp(1j * _pa_mod_phase))
                _s = _pa_mod_phase + _ll["swing_h_rad"]
                _P = _s + float(np.angle(np.exp(1j * (_P - _s))))
            else:
                _c0 = complex(_burst_ls(np.array([b]), tx)[0, 0])
                _P = (_ll["clock"][0] - 8 * np.pi * _hw["f_d_hz"] * _tau if _hw is not None    # --hw-frame
                      else _ll["clock"][0] + _ll["clock"][1] * _ll_draw[1][2])
            if _img is not None or _hs is not None:     # --hw-image, --hw-swing: the drawn clock (above)
                _P = _P_pre
            _a = (_P + _ll["q0_rad"]) / 4
            _g, _nz = _ll_draw
            _zc = complex(*_ll["centre"][_g])
            _z = _zc + (_ll["sd"][_g][0] * _nz[0] + 1j * _ll["sd"][_g][1] * _nz[1]) * _zc / abs(_zc)
            _vt = _z * np.exp(1j * _a) * _c0 / abs(_c0)          # in the transmit frame, at the run start
            _leak_dbc = float(20 * np.log10(abs(_vt)))
            p.update(lo_leak_dbc=_leak_dbc, leak_phase_rad=float(np.angle(_vt) % (2 * np.pi)), leak_group=_g,
                     leak_clock_rad=_P, leak_axis_rad=_a, leak_axis_re=_z.real, leak_axis_im=_z.imag,
                     leak_carrier_rad=float(np.angle(_c0)))
        # --inburst-leak: the first burst without the leak (its tone and the tone's PA cross terms), taken through the
        # same steps as b, for the carrier-fixed part of the constant column (_inburst_delta)
        _bnl = b if (_ib is not None and j == 0) else None
        if _bends and not prof.get("leak_after_pa"):
            # the leak also enters the PA with the burst (default where the PA bends; --leak-after-pa: off). Its cross terms go through the same linear
            # blocks as the burst; the tone at the PA input is the output tone over G0, the DC gain of those blocks
            # and of the normalisation, so the tail reads as before and the in-burst DC is (1 + 2b) times the tone
            _tone = 10 ** (_leak_dbc / 20.0) * np.exp(1j * (
                p["leak_phase_rad"] + 2 * np.pi * prof.get("lo_leak_offset_hz", 0.0) / FS
                * (np.arange(len(b)) + (j + first_burst) * BURST_SPACING)))
            if _lpn is not None:
                _tone = _tone * _lpn
            _G0 = (1 + sum(taps)) * (np.sum(_rip_fir) if _rip_fir is not None else 1.0) / _n
            _dl = _isi_wave(_pa_leak_terms(_pa_in, _pa_par, _tone / _G0), taps, lags)
            if _set_phase is not None:
                _dl = _dl * _set_phase
            if _rip_fir is not None:
                _dl = np.convolve(_dl, _rip_fir, mode="same")
            b = b + _dl / _n
        def _after_ripple(x, _rot=_rot, _step_amp=_step_amp):     # this burst's phasor and step, bound here
            # PA gain modulation, after the normalisation (which would remove its
            # magnitude): a step in the data portion's complex gain at DATA_START
            if _rot is not None and "data" in _PA_MOD_MODE and _iqc is None:
                x = x.copy()
                x[DATA_START:] = x[DATA_START:] * (1.0 + _step_amp * _rot)
            if _bb is not None and prof.get("pa_mod_shaped"):
                x = x + _bb * _rot
            elif _bb is not None:
                x = x * (1.0 + _bb * _rot)
            if prof.get("iq_after_pa"):
                # --iq-after-pa: the IQ block here, after the ripple, as before 2026-12-06
                x = add_iq_imbalance(x, IQ_SIGN * p["iq_amp_db"], p["iq_phase_deg"])
            return x
        b = _after_ripple(b)
        if _bnl is not None:
            _bnl = _after_ripple(_bnl)
        # TX LO leakage: a tone lo_leak_offset_hz from the CFO (0 with
        # --old-leakage), phase continuous across bursts
        _lt = 10 ** (_leak_dbc / 20.0) * np.exp(1j * (
            p["leak_phase_rad"] + 2 * np.pi * prof.get("lo_leak_offset_hz", 0.0) / FS
            * (np.arange(len(b)) + (j + first_burst) * BURST_SPACING)))
        b = b + (_lt if _lpn is None else _lt * _lpn)
        _ibv = None
        if _ib is not None:
            # --inburst-leak: a DC over INBURST_GATE turning with the leak. Its size is solved at the first burst so
            # the turning part of the burst fit's constant (less that of the same burst without the leak, which stays
            # with the carrier), over c0 times |c0| as the tables hold it, reads (K + slope z) e^(j a) + scatter
            # (_inburst_delta). It goes
            # through the same linear steps as the burst (channel, CFO, clock) on its own and joins the burst after the
            # noise, so the noise level, the channel's power reference and the transmit gate are those of the burst
            # without it, and nothing outside the gates moves
            _u = _ib_g * np.exp(1j * 2 * np.pi * prof.get("lo_leak_offset_hz", 0.0) / FS
                                * (np.arange(len(b)) + (j + first_burst) * BURST_SPACING))
            if _lpn is not None:
                _u = _u * _lpn
            if j == 0:
                _tgt = (complex(*_ib["K"]) + complex(*_ib["slope"]) * _z) * np.exp(1j * _a) + _ib_sc
                _s0 = complex(_burst_fit_c0_dc(np.array([_bnl]), tx, _ib["six"])[1][0])
                _ib_d = _inburst_delta(b, _u, tx, _tgt, _ib["six"], _s0)
                _c0f = complex(_burst_fit_c0_dc(np.array([b + _ib_d * _u]), tx, _ib["six"])[0][0])
                _fx = _s0 / _c0f * abs(_c0f)            # in the same units as the target
                p.update(inburst_dc_re=_tgt.real, inburst_dc_im=_tgt.imag,
                         inburst_dc_delta_re=_ib_d.real, inburst_dc_delta_im=_ib_d.imag,
                         inburst_dc_fixed_re=_fx.real, inburst_dc_fixed_im=_fx.imag)
            _ibv = _ib_d * _u
        # --channel: everything transmitted (leakage included) goes through it; the receiver's CFO,
        # DC, clock and noise come after. Default: the data power is put back, so the SNR is as set.
        # --channel-fade: the noise stays referenced to the power before the channel, so the
        # burst's SNR moves with the channel gain.
        _fade_db = 0.0
        _b_tx, _ch_scale = b, 1.0           # the transmitted burst, for the gap below
        if _ch:
            _p0 = float(np.mean(np.abs(b[DATA_START:DATA_END]) ** 2))
            b = _chb.apply_taps(b, _bank["taps"][_chidx[j]],
                                _bank["l_min"])
            _p1 = float(np.mean(np.abs(b[DATA_START:DATA_END]) ** 2))
            _chratio.append(_p1 / _p0)
            if _ch["fade"]:
                _fade_db = 10 * np.log10(_p1 / _p0)
            else:
                _ch_scale = np.sqrt(_p0 / _p1)
                b = b * _ch_scale
            if _ibv is not None:
                _ibv = _chb.apply_taps(_ibv, _bank["taps"][_chidx[j]], _bank["l_min"]) * _ch_scale
        # one CFO per run, phase continuous across bursts; no per-burst dither
        # (the measured per-burst scatter is mostly the estimator's floor, and
        # the slow LO wander comes from the continuous phase noise)
        b = add_cfo(b, cfo_hz / FS,
                    phase_offset=p["phi0_rad"] + 2 * np.pi * cfo_hz / FS
                    * ((j + first_burst) * BURST_SPACING))
        if _ibv is not None:
            _ibv = add_cfo(_ibv, cfo_hz / FS,
                           phase_offset=p["phi0_rad"] + 2 * np.pi * cfo_hz / FS
                           * ((j + first_burst) * BURST_SPACING))
        b = b + dc * np.exp(1j * p["dc_phase_rad"])
        # Accumulated clock offset: the integer part moves the burst in the
        # capture (burst positions drift with the clock, as on real captures),
        # the fractional part is the symbol clock phase.
        tot = p["cp0_samp"] + advance * j
        frac = (tot + 0.5) % 1.0 - 0.5
        shift = int(round(tot - frac))
        b = add_symbol_clock_phase(b, frac, method="fir", N_taps=25)
        if _ibv is not None:
            _ibv = add_symbol_clock_phase(_ibv, frac, method="fir", N_taps=25)
        # AWGN last. Its budget is what remains after the leakage and DC (which
        # also sit in the null tail, where SNR is estimated), referenced to the
        # data-portion power, and raised by 1/sum(h^2) for the receive filter.
        tot = 10 ** (-p["snr_db"] / 10.0) / _RX_RETAIN
        eff = tot - 10 ** (_leak_dbc / 10.0) - dc ** 2
        if eff < tot * 1e-3 and p["snr_db"] < NOISE_FREE_SNR_DB and not _noise_cut_warned:
            # the leak and DC alone fill the budget, so the noise falls to its floor (1/1000 of the budget, below) and
            # the null tail holds more than snr_db states. The measured radios' profiles leave room; a hand-built or
            # drawn profile, with its leak and SNR set apart, can get here. A warning only: the output is unchanged.
            # An snr_db of NOISE_FREE_SNR_DB or more asks for no noise, where the floor is the point (no warning)
            warnings.warn(f"{prof.get('radio')}/{prof.get('config')}: the leak ({_leak_dbc:.1f} dBc) and receiver DC "
                          f"fill the null-tail SNR budget (snr_db {p['snr_db']:.1f} dB), so the noise is cut to 1/1000 "
                          "of the budget. snr_db is the whole null tail (noise, leak and DC): lower it, or set it from "
                          "the noise and leak you want (examples/multi_session_bursts.py, tail_snr_db)", stacklevel=2)
            _noise_cut_warned = True
        ratio = np.mean(np.abs(b) ** 2) / np.mean(
            np.abs(b[DATA_START:DATA_END]) ** 2)
        # gate from the clean envelope, smoothed over ~1 symbol
        _e = np.convolve(np.abs(b) ** 2, np.ones(SPS) / SPS, mode="same")
        _b0 = b
        _snr_arg = -10 * np.log10(max(eff, tot * 1e-3)) + 10 * np.log10(ratio) + _fade_db
        b = add_awgn_snr(b, _snr_arg, db=True, rng=rng)
        pos = j * BURST_SPACING + shift
        if pos < 0 or pos >= rx.size:
            # only a clock offset far outside any measured radio gets here (about 1300 ppm
            # over 762 bursts); skipping the burst would move every later random draw
            raise SystemExit(f"burst {j} would start at sample {pos}, outside the capture "
                             f"(0..{rx.size - 1}): the clock offset has drifted the bursts by {shift} "
                             "samples. Use fewer bursts per run or a smaller clock offset.")
        # a fast clock can push the last burst past the capture's end: keep what fits
        n = min(BURST_LEN, rx.size - pos)
        if _rxn is not None:
            _rxn[pos:pos + n] = (b - _b0)[:n].astype(np.complex64)
            b = _b0
        if _ibv is not None:                # --inburst-leak: joins after the noise (above)
            b = b + _ibv
        rx[pos:pos + n] = b[:n].astype(np.complex64)
        gate[pos:pos + n] = np.sqrt(
            _e[:n] / max(float(np.mean(_e[DATA_START:DATA_END])), 1e-30))
        # The gap after this burst, up to the next burst's start (or the capture's end): the
        # null tail continued on the same formulas (transmit sample k = BURST_LEN ...), i.e. the
        # leak tone through the channel, the CFO, the receiver DC, and noise at this burst's
        # level. The transmit gate stays 0 there (the post-filter floor is transmit-gated).
        if _gap_rng is not None:
            if j + 1 < n_bursts:
                _t1 = p["cp0_samp"] + advance * (j + 1)
                _end = (j + 1) * BURST_SPACING + int(round(_t1 - ((_t1 + 0.5) % 1.0 - 0.5)))
            else:
                _end = rx.size
            _g0 = pos + BURST_LEN
            _ng = min(_end, rx.size) - _g0
            if _ng > 0:
                _k = np.arange(BURST_LEN, BURST_LEN + _ng)
                _t0 = (j + first_burst) * BURST_SPACING
                _gl = 10 ** (_leak_dbc / 20.0) * np.exp(1j * (
                    p["leak_phase_rad"] + 2 * np.pi * prof.get("lo_leak_offset_hz", 0.0) / FS * (_k + _t0)))
                if prof.get("leak_pn"):
                    # --leak-pn: the run's continuous process continues through the gap (its far part is drawn per
                    # burst and has none here); past the process's end the last value holds
                    if prof.get("pn_sample_rate"):
                        _gp = _pn_run[np.minimum(j * _slot * SPS + _k, _pn_run.size - 1)]
                    else:
                        _gp = np.interp(j * _slot + _k / SPS, np.arange(_pn_run.size), _pn_run)
                    _gl = _gl * np.exp(1j * _gp)
                # the channel's output after the burst: the burst's spill + the leak. The burst
                # itself still sees silence around it, so the gap's leak does not reach back into
                # its last samples, or on into the next burst's first (the leak times a side tap,
                # over a few samples)
                if _ch:
                    _ext = np.concatenate([_b_tx, _gl])
                    _gl = _chb.apply_taps(_ext, _bank["taps"][_chidx[j]], _bank["l_min"])[BURST_LEN:] * _ch_scale
                _gl = _gl * np.exp(1j * (p["phi0_rad"] + 2 * np.pi * cfo_hz / FS * (_t0 + _k)))
                _gl = _gl + dc * np.exp(1j * p["dc_phase_rad"])
                # add_awgn_snr's level for this burst: its signal power over 10^(snr/10)
                _np = float(np.mean(np.abs(_b0) ** 2)) / 10 ** (_snr_arg / 10)
                _gn = np.sqrt(_np) * (_gap_rng.normal(0.0, np.sqrt(2) / 2, _ng)
                                      + 1j * _gap_rng.normal(0.0, np.sqrt(2) / 2, _ng))
                if _rxn is not None:
                    _rxn[_g0:_g0 + _ng] = _gn.astype(np.complex64)
                    rx[_g0:_g0 + _ng] = _gl.astype(np.complex64)
                else:
                    rx[_g0:_g0 + _ng] = (_gl + _gn).astype(np.complex64)

    if _ch and _chratio:
        # in-band power change through the channel, mean over the run's bursts: with --channel-fade
        # the SNR change, otherwise what the rescale undid
        p["chan_fade_db"] = float(10 * np.log10(np.mean(_chratio)))
        if _ch["per_burst"]:
            # each burst's own in-band change (its SNR shift with --channel-fade)
            p["chan_fade_db_burst"] = [float(10 * np.log10(r)) for r in _chratio]

    # Receiver: the spur (opt-in) acts on everything reaching the receiver,
    # indexed from the capture start; then the receive filter, once over the
    # whole stream as the BB60 filters continuously.
    if prof.get("rx_spur_enabled"):
        rx = add_rx_spur(rx, prof["rx_spur"]["amps_rad"], prof["rx_spur"]["phases_rad"])
        if _rxn is not None:
            _rxn = add_rx_spur(_rxn, prof["rx_spur"]["amps_rad"], prof["rx_spur"]["phases_rad"])
    rx = add_decimation_filter(rx, FS, fir=_rx_fir).astype(np.complex64)
    if _rxn is not None:
        rx = (rx + add_decimation_filter(_rxn, FS, fir=_setting("RX_FIR_TAIL"))).astype(np.complex64)
    # Post-filter floor, flat in frequency, relative to the in-band noise, and
    # gated by the transmit envelope: real captures show it only while
    # transmitting, and it is incoherent (it averages down across bursts).
    # Mechanism not established (receiver nonlinearity or ADC products fit).
    # (profile "rx_floor_off", set only by the builder's --strip floor: drawn as usual, so the
    # random stream is unchanged, and scaled to zero)
    _fl = 0.0 if prof.get("rx_floor_off") else 10 ** (-p["snr_db"] / 10.0) * 10 ** (RX_FLOOR_DBC / 10.0)
    rx = (rx + np.sqrt(_fl / 2.0) * gate
          * (rng.standard_normal(rx.size)
             + 1j * rng.standard_normal(rx.size))).astype(np.complex64)
    return tx, rx, p


def write_run(root, idx, tx, rx, prof, stamp):
    """Real SigMF layout, so radio_characterise.py reads it unchanged."""
    vd = root / f"run_{idx:03d}" / "valid"
    vd.mkdir(parents=True, exist_ok=True)
    ts = f"{stamp:%Y%m%dT%H%M%SZ}"
    tx.tofile(vd / f"4qam_srrc_syn_tx_{ts}.sigmf-data")
    rx.tofile(vd / f"capture_{ts}_combined.sigmf-data")
    gain = prof["config"].split("_")[0]
    meta = lambda hw_, sn: {
        "global": {"core:datatype": "cf32_le", "core:sample_rate": FS,
                   "core:version": "1.0.0", "core:hw": hw_,
                   "device:serial_number": sn,
                   "tx:frequency": prof["fc_hz"], "tx:gain": float(gain)},
        "captures": [{"core:sample_start": 0, "core:frequency": prof["fc_hz"],
                      "core:datetime": stamp.isoformat(),
                      "device:temperature": 40.0}],
        "annotations": []}
    (vd / f"4qam_srrc_syn_tx_{ts}.sigmf-meta").write_text(
        json.dumps(meta(f"USRP B210 SN:{prof['radio']}syn",
                        f"{prof['radio']}syn"), indent=2))
    mr = meta("BB60C SN:synthetic", "synthetic")
    mr["global"].update({"core:description": "capture chunk 0",
                         "device:name": "BB60C", "device:type": "BB60C",
                         "device:firmware_version": "8",
                         "device:temperature": 40.0,
                         "stream:sample_rate": FS,
                         "stream:center_freq": prof["fc_hz"],
                         "stream:bandwidth": 3.75e6})
    # as the real BB60 writer: one annotation of its chunk size, or of the whole file where that is shorter
    mr["annotations"] = [{"core:sample_start": 0,
                          "core:sample_count": int(min(rx.size, CHUNK_SAMPLES)),
                          "capture:bandwidth": 3.75e6,
                          "capture:firmware_version": "8",
                          "capture:temperature": 40.0}]
    (vd / f"capture_{ts}_combined.sigmf-meta").write_text(json.dumps(mr, indent=2))


def truth_fields(p, burst_idx=None):
    """A run's drawn parameters as ground-truth fields: scalars as floats, per-burst lists as
    lists (only the entries in burst_idx, in that order, when given)."""
    return {k: (float(v) if np.ndim(v) == 0
                else [float(v[i]) for i in (range(len(v)) if burst_idx is None else burst_idx)])
            for k, v in p.items()}


def generate(prof, var, n_runs, n_bursts, out, seed=0, verbose=True,
             write_data=True, radio_folder=True):
    """Write n_runs runs of n_bursts bursts to <out>/<radio>/<config>/ (run_NNN/valid/, profile.json,
    ground_truth.json) and return that folder. radio_folder=False gives the layout from before 2026-12-06
    (ninth update), <out>/<config>/. A relative out is taken from the working folder.
    write_data=False replays the parameter draws and writes ground truth WITHOUT the waveforms -- for
    recovering provenance of an existing set; a set written before the ninth update needs radio_folder=False."""
    # The run stream depends on seed only, so for one seed every config of a radio repeats the
    # same draws. Kept: salting it would change the default output. Callers that need distinct
    # streams salt the seed themselves (build_burst_dataset.py does, with crc32 of radio/config);
    # the channel substream mixes in radio and config on its own.
    rng = np.random.default_rng(seed)
    stamp = datetime.now(timezone.utc)
    root = Path(out)
    if not root.is_absolute():                    # the working folder, as for any command-line path
        root = Path.cwd() / root
    if radio_folder:                              # one --out holds a set of radios (2026-12-06, ninth update)
        if not prof.get("radio"):
            raise SystemExit("the profile has no 'radio', which names its folder under out: set profile['radio'] "
                             "or pass radio_folder=False")
        root = root / str(prof["radio"])
    root = root / prof["config"]
    # one set per folder: a second set (the same radio again, or another radio with radio_folder=False) would put its
    # run files beside the first's and overwrite profile.json and ground_truth.json. write_data=False replays one.
    if write_data and ((root / "profile.json").exists() or any(root.glob("run_[0-9][0-9][0-9]"))):
        try:
            _old = json.loads((root / "profile.json").read_text())
            _held = f"a set of {_old['profile'].get('radio', '?')} (seed {_old.get('seed', '?')})"
        except (OSError, ValueError, KeyError):
            _held = "run folders of an earlier set"
        _new = prof.get("radio", "this radio")
        if radio_folder:
            raise SystemExit(f"{root} already holds {_held}; writing it again would mix two sets. Choose another "
                             f"--out (out= in Python), or remove {root} first.")
        raise SystemExit(f"{root} already holds {_held}; writing {_new} there would mix two sets. Choose another "
                         f"output folder, for example --out {Path(out) / str(_new)} (out= in Python), or remove "
                         f"{root} first.")
    state, truth = {}, []
    for r in range(n_runs):
        tx, rx, p = synth_run(prof, var, rng, state, n_bursts)
        if write_data:
            write_run(root, r + 1, tx, rx, prof, stamp)
        truth.append(dict(run=r + 1, **truth_fields(p)))
        if verbose and ((r + 1) % 10 == 0 or r == 0 or r + 1 == n_runs):
            print(f"  run {r + 1}/{n_runs}  ({rx.nbytes / 2**20:.1f} MB)")
    root.mkdir(parents=True, exist_ok=True)
    (root / "profile.json").write_text(
        json.dumps({"profile": prof, "variation": var, "seed": seed}, indent=2))
    (root / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    return root


def describe(prof, var):
    print(f"\n{prof['radio']} / {prof['config']}   "
          # hand-built profiles have no n_real_runs
        f"({str(prof['n_real_runs']) + ' real runs' if 'n_real_runs' in prof else 'hand-built'}"
        f", fc {prof['fc_hz']/1e6:.2f} MHz)")
    print(f"  {'parameter':<18}{'value':>14}   variation")
    for k in ["ref_ppm", "clock_mismatch_ppm", "iq_amp_db", "iq_phase_deg",
              "snr_db", "lo_leak_dbc", "leak_phase_rad", "cp0_samp", "phi0_rad", "rx_dc_frac",
              "pa_b_re", "pa_b_im", "pn_level_db", "pn_radial_pct"]:
        s = var.get(k, {"kind": "fixed"})
        # if/elif, not a dict of f-strings: those would all be evaluated (and
        # fail on a mixture's list-valued sd)
        _k = s["kind"]
        if _k == "fixed":
            d = "held at the profile value"
        elif _k == "derived":
            d = "derived from ref_ppm (shared reference)"
        elif _k == "gauss":
            d = f"Gaussian sd={s.get('sd', 0):.5g}"
        elif _k == "gauss_u":
            d = f"Gaussian sd={s.get('sd', 0):.5g}" + (" (wrapped to [0, 2pi))" if s.get("wrap") else "")
        elif _k == "uniform":
            d = f"Uniform [{s.get('lo', 0):.4g}, {s.get('hi', 0):.4g}]"
        elif _k == "ar1":
            d = f"AR(1) sd={s.get('sd', 0):.5g} phi={s.get('phi', 0):.3f}"
        elif _k == "mixture":
            d = ("mixture " + ", ".join(
                f"{w:.2f}@{m:.4g}+/-{sd:.3g}"
                for w, m, sd in zip(s["w"], s["mu"], s["sd"])))
        elif _k == "scipy":
            d = f"scipy.stats.{s.get('dist')} {s.get('params', {})}"
        elif _k == "quantile":
            d = (f"empirical, p5..p95 [{s['q'][5]:.4g}, {s['q'][95]:.4g}]"
                 f"  ({s.get('source', '')})")
        else:
            d = _k
        if k == "lo_leak_dbc":
            d += (f"   [{prof.get('leak_source', 'log')}, tone at CFO "
                  f"{prof.get('lo_leak_offset_hz', 0.0):+.2f} Hz]")
        print(f"  {k:<18}{prof.get(k, 0.0):>14.5g}   {d}")
    if prof.get("ripple_fir"):
        _rf = np.array([complex(a, b) for a, b in prof["ripple_fir"]])
        _H = np.fft.fft(_rf, 5000)
        _f = np.fft.fftfreq(5000, 1.0 / 5e6)
        _m = np.abs(_f) <= 0.60e6
        _db = 20 * np.log10(np.abs(_H[_m]) / np.abs(_H[_m]).mean())
        print(f"  {'ripple':<18}{'':>14}   common-mode FIR, {len(_rf)} taps, "
              f"{_db.std():.4f} dB rms in band")
    t = prof["isi_taps"]
    _tv = var.get("isi_taps", {})
    if prof.get("isi_base") is not None:
        _sv = var.get("isi_shift_khz", {"kind": "fixed"})
        print(f"  {'isi_shift_khz':<18}{prof['isi_shift_khz']:>14.4g}   "
              + (f"Gaussian sd={_sv['sd']:.4g} about {_sv.get('mu', prof['isi_shift_khz']):.4g} (fleet)"
                 if _sv["kind"] == "gauss" else "held at the profile value")
              + "   post-PA response: fleet ripple slid by this; at 0 kHz:")
    elif _tv.get("kind") == "pool":
        print(f"  {'isi_taps':<18}{'':>14}   POOLED: one of {len(_tv['pool'])} radios' "
              f"fitted sets per run (fingerprint-only); this radio's own:")
    else:
        print(f"  {'isi_taps':<18}{'':>14}   fixed, {len(t['lags'])} complex taps")
    for k, c in zip(t["lags"], prof["isi_base"] if prof.get("isi_base") is not None else t["c"]):
        z = complex(c[0], c[1])
        print(f"      lag {k:+d}   {20*np.log10(max(abs(z),1e-12)):+7.2f} dBc"
              f"   {np.degrees(np.angle(z)):+7.1f} deg")
    if prof["pa_kind"] == "cubic":
        b = complex(prof["pa_b_re"], prof["pa_b_im"])
        print(f"  {'pa':<18}{'':>14}   cubic  b = {b.real:+.5f} {b.imag:+.5f}j"
              f"   |b| = {abs(b):.5f}")
        if prof.get("pa_b5_re") or prof.get("pa_b5_im"):
            print(f"  {'pa quintic':<18}{'':>14}   b5 = {prof['pa_b5_re']:+.5f} {prof['pa_b5_im']:+.5f}j"
                  f"   (--pa-quintic; cubic shifted by {complex(*prof['pa_b_quintic_shift']):.4f})")
    else:
        _A = prof.get("pa_A", 0)
        print(f"  {'pa':<18}{'':>14}   rapp"
              + (f", A={_A:.3g} (linear)" if _A > 100 else f", A={_A:.3g} p=3"))
    _rf = prof.get('pn_radial_pct_fitted', 0.0)
    if prof.get("settling_shape"):
        _p = np.asarray(prof["settling_shape"]["phi_deg"])
        print(f"  {'settling':<18}{'':>14}   MEASURED shape, phase only, "
              f"{_p.max() - _p.min():.2f} deg span, {len(_p)} pts  [this "
              f"radio/config only]")
    elif prof.get("transient_shape") is not None:
        print(f"  {'settling':<18}{prof['transient_level_deg']:>14.4g}   deg rms (transient_level_deg) "
              f"x fleet cubic shape on the data portion; preamble "
              + ("MEASURED profile (srrc_preamble_transient.json)"
                 if prof.get("preamble_transient")
                 else "data-portion cubic EXTRAPOLATED backwards"))
    elif prof.get("settling"):
        _s = [complex(a, b_) for a, b_ in prof["settling"]]
        print(f"  {'settling':<18}{'':>14}   fitted complex cubic, |profile| "
              f"span {abs(sum(_s)):.4f}  on the data portion; preamble "
              + ("MEASURED profile (srrc_preamble_transient.json)"
                 if prof.get("preamble_transient")
                 else "data-portion cubic EXTRAPOLATED backwards"))
    if prof.get("pa_mod"):
        print(f"  {'gain-89 mod':<18}{'':>14}   {100 * prof['pa_mod']['amp']:.2f} % at "
              f"{prof['pa_mod']['freq_hz']:+.2f} Hz (burst rate), fleet   "
              + ("INJECTED" if prof.get("pa_mod_enabled") else "off (--no-gain89-mod)"))
        if prof.get("pa_mod_enabled"):
            _ps = var.get("pa_mod_phase_rad")
            print(f"  {'pa mod phase':<18}{'':>14}   at the first burst: "
                  + (f"{np.degrees(prof['pa_mod_phase_rad']):+.1f} deg, Gaussian sd "
                     f"{np.degrees(_ps['sd']):.1f} deg (measured)" if _ps
                     else "uniform per run (not measured)"))
            if prof.get("iq_path_cubic"):
                _q = prof["iq_path_cubic"]
                print(f"  {'iq-path cubic':<18}{'':>14}   kap conj(s)^3 x ({_q['c3'][0]:+.3f}{_q['c3'][1]:+.3f}j"
                      f" + ({_q['c3_env'][0]:+.3f}{_q['c3_env'][1]:+.3f}j)|s|^2) + conj(kap) s^5 x "
                      f"({_q['s5'][0]:+.4f}{_q['s5'][1]:+.4f}j + ({_q.get('s5_env', (0, 0))[0]:+.4f}"
                      f"{_q.get('s5_env', (0, 0))[1]:+.4f}j)|s|^2) ({_q.get('pair', 'fleet')} pair), "
                      f"|kap| = {_q['k3_per_amp']:g} x strength; "
                      f"replaces the gain step, swings and broadband (default at 89_433; "
                      f"--gain-step-mod for the earlier model)")
                if prof.get("static_swing"):
                    _c = {k: complex(*v) for k, v in prof["static_swing"].items()}
                    print(f"  {'static swing':<18}{'':>14}   in-band static distortion x (co kap + ctr conj(kap) "
                          f"+ co2 kap^2 + ctr2 conj(kap)^2), co {_c['co']:.3f}, ctr {_c['ctr']:.3f}, "
                          f"co2 {_c['co2']:.2f}, ctr2 {_c['ctr2']:.2f} (--static-swing, data/static_swing.json)")
            else:
                print(f"  {'pa mod swing':<18}{'':>14}   "
                      + (f"cubic and ISI taps (measured, data portion), depth x{prof['pa_mod'].get('depth_scale', 1.0):g}" if prof.get("pa_mod_swing")
                         else "cubic only, in phase with the gain step"))
            if prof.get("pa_mod_per_b"):
                _k = prof["pa_mod"]["per_b"]
                _absb = abs(complex(prof["pa_b_re"], prof["pa_b_im"])
                            - complex(*prof.get("pa_b_quintic_shift", (0.0, 0.0))))
                print(f"  {'pa mod strength':<18}{'':>14}   per unit |b|: gain step {_k['amp']:.4f} x |b| "
                      f"= {100 * _k['amp'] * _absb:.2f} % for this radio (|b| {_absb:.4f}); "
                      f"fleet value {100 * prof['pa_mod']['amp']:.2f} %")
            if prof.get("pa_mod_inband"):
                print(f"  {'pa mod in-band':<18}{'':>14}   cubic swing band-limited to the signal band, "
                      f"depth x{prof['pa_mod']['inband_depth']:g} (--pa-mod-full)")
            if prof.get("pa_mod_shaped"):
                _s = prof["pa_mod"]["broadband_shape"]
                print(f"  {'pa mod broadband':<18}{'':>14}   burst + e r_j, e with the measured spectrum per run, "
                      f"rms {_s['per_b']['pre']:.3f} / {_s['per_b']['data']:.3f} x |b| preamble / data "
                      f"(--pa-mod-shaped)")
            elif prof.get("pa_mod_broadband"):
                _b = prof["pa_mod"]["broadband"]
                print(f"  {'pa mod broadband':<18}{'':>14}   burst x (1 + m r_j), m white per run, rms "
                      f"{_b['pre_rms']:.4f} preamble / {_b['data_rms']:.4f} data")
    if prof.get("pa_clean"):
        print(f"  {'pa coefficients':<18}{'':>14}   CLEAN refit (pa_clean block), "
              f"b {prof['pa_b_re']:+.4f}{prof['pa_b_im']:+.4f}j")
    else:
        print(f"  {'pa coefficients':<18}{'':>14}   ripple_fit (joint least squares)"
              f" (no pa_clean refit in use)")
    print(f"  {'rx filter':<18}{'':>14}   BB60 anti-alias, "
          + {"measured": "measured response",
             "tail": "real null-tail spectrum (flat to 1.7 MHz)"}.get(
                prof.get("rx_fir", "measured"),
                "passband flattened (the fits already contain the measured passband)")
          + ("; the noise through the real null-tail spectrum"
             if prof.get("rx_noise_fir") == "tail" else ""))
    if prof.get("rx_spur"):
        _a = np.degrees(prof["rx_spur"]["amps_rad"])
        print(f"  {'rx spur':<18}{'':>14}   receiver PM, 1168-sample period "
              f"(4280.8 Hz): {_a[0]:.3f} / {_a[1]:.3f} deg peak (fund. / 2nd), "
              f"fleet   " + ("INJECTED" if prof.get("rx_spur_enabled")
                             else "off (--rx-spur, or Python rx_spur=True, adds it)"))
    if prof.get("pn_mask") and not prof.get("pn_continuous"):
        print(f"  {'pn':<18}{'':>14}   1/f^a mask, per burst, slope "
              f"{prof.get('pn_slope_db_dec', 0):+.2f} dB/dec, level "
              f"{prof['pn_mask'][2][1]:.1f} dB @10 kHz"
              + ("   [FLEET MEAN -- per-radio level not resolvable]"
                 if prof.get("pn_level_shared") else "   [per-radio]"))
    if prof.get("pn_curve"):
        print(f"  {'pn curve':<18}{'':>14}   S_phi dB(rad^2/Hz), "
              + ("the fleet's median curve" if prof.get("pn_curve_fitted") is not None
                 else "slow part fleet, in-burst part "
                 + ("FLEET MEAN" if prof.get("pn_level_shared") else "this radio"))
              + ":   " + (("USED, one continuous draw per run at the sample rate (--pn-sample-rate)"
                           if prof.get("pn_sample_rate") else "USED, one continuous draw per run")
                          if prof.get("pn_continuous")
                          else "not used: the per-burst mask instead"))
        _c = prof["pn_curve"]
        for i in range(0, len(_c), 7):
            print(f"  {'':<18}{'':>14}   " + "  ".join(
                f"{f:g}Hz {lv:.1f}" for f, lv in _c[i:i + 7]))
    if prof.get("pn_far_db") is not None:
        print(f"  {'pn far':<18}{'':>14}   {prof['pn_far_db']:.1f} dB(rad^2/Hz) flat 0.5-1.5 MHz, "
              f"per burst at the sample rate (--pn-far)")
    if prof.get("channel"):
        _c = prof["channel"]
        print(f"  {'channel':<18}{'':>14}   {_chb.describe(_channel_bank(_c['bank']))}; "
              f"{'per burst' if _c['per_burst'] else 'per run'}, "
              f"{'SNR fades with the gain' if _c['fade'] else 'SNR as set'} (--channel)")
    if prof.get("leak_tail_cal"):
        _lc = prof["leak_tail_cal"]
        print(f"  {'leak cal':<18}{'':>14}   injected = table level {_lc['gain_db']:+.2f} dB "
              f"+ coherent {_lc['add_dbc']:.1f} dB (--leak-tail-cal)")
    print(f"  {'pn (diag)':<18}{'':>14}   {prof['pn_tangential_deg']:.3f} deg "
          f"tangential gap left by the ISI taps (NOT injected)")
    print(f"  {'':<18}{'':>14}   {prof['pn_radial_pct']:.3f} % radial injected"
          + (f"  [filler {_rf:.3f} % NOT injected]" if _rf > 0.001
             and prof['pn_radial_pct'] == 0.0 else ""))


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    ap = argparse.ArgumentParser(
        description="Generate a multi-run synthetic capture set from a measured "
                    "device profile plus a run-to-run variation spec.",
        epilog="First run? Only the basics are needed; the defaults give fingerprint-only variation. "
               "--help-advanced lists every option; docs/options.md describes each.")
    H = argparse.SUPPRESS
    adv = "--help-advanced" in args

    def A(text):                     # help of the twelve closer-match options: shown by --help-advanced only
        return text if adv else H

    def S(short, text):              # -h shows the one-line text, --help-advanced the full one
        return text if adv else short
    ap.add_argument("--help-advanced", action="store_true",
                    help="show every option, the closer-match options one by one included, and exit")
    g = ap.add_argument_group("basics")
    g.add_argument("--radio", default="30BF7B6",
                   help="serial of a measured radio (default 30BF7B6); --list-radios lists them")
    g.add_argument("--config", default="77_433", help="<gain>_<band MHz>, e.g. 89_433 (default 77_433)")
    g.add_argument("--runs", type=int, default=50, help="runs to write, one capture file each (default 50)")
    g.add_argument("--bursts", type=int, default=762, help="bursts per run (default 762, as in a real capture)")
    g.add_argument("--seed", type=int, default=0,
                   help="seed of the random draws (default 0). One seed gives every radio the same carrier phase, "
                        "sampling offset and SNR (with --no-match-captures also the leak angle and IQ imbalance), so "
                        "give each radio of a set its own seed")
    g.add_argument("--out", default=None,
                   help="output folder; the runs, profile.json and ground_truth.json go in <out>/<radio>/<config>/, "
                        "which must not hold a set already, so one --out holds a set of radios. A relative path is "
                        "taken from the folder the command is run from. Default: "
                        "New_captures/4QAM_<radio>syn_sweep_<UTC date>_<time>_syn/<config>/")
    g.add_argument("--dry-run", action="store_true",
                   help="print the profile and variation spec, write nothing")
    g.add_argument("--list-radios", action="store_true",
                   help="list the radios and the configs each has, then exit; other options are ignored")

    g = ap.add_argument_group("variation (what is per radio, what comes from the fleet)")
    g.add_argument("--per-radio-nuisance", action="store_true",
                   help=S("every impairment at this radio's own measured spread in place of the fleet's",
                     "every impairment at this radio's own measured spread in place of the fleet's (ISI shift, "
                        "IQ imbalance, receiver DC, SNR, carrier-offset spread), with the radio's own phase-noise "
                        "curve and burst-transient level. Default (fingerprint-only): those drawn from the fleet, SNR "
                        "extended lower, CFO spread widened by the drift measured over a session"))
    g.add_argument("--per-radio-pn", action="store_const", const=True, default=None,
                   help=S("this radio's own phase-noise curve in place of the fleet's median",
                     "this radio's own phase-noise curve. Default: the fleet's median curve for the config, "
                        "except at 89_2400 for the five radios with fast phase noise (pn_curves.json "
                        "'own_curve_default'), which keep their own"))
    g.add_argument("--per-radio-transient", action="store_true",
                   help=S("this radio's own burst-transient level in place of a fleet draw",
                     "this radio's own burst transient level, fixed. Default: drawn per run from the fleet's "
                        "levels, since the real level does not follow the radio between capture sessions"))
    g.add_argument("--snr-drop-db", type=float, default=None,
                   help=S(f"how far below the fleet's 10th-percentile SNR the draws reach (default {FP_SNR_DROP_DB:g} dB)",
                     f"fingerprint-only: how far below the fleet's p10 SNR the "
                        f"per-run draw reaches (default {FP_SNR_DROP_DB:g} dB)"))

    g = ap.add_argument_group("optional blocks")
    g.add_argument("--no-gain89-mod", dest="pa_mod", action="store_false", default=True,
                   help=S("leave out the gain-89 burst-to-burst modulation",
                     "leave out the gain-89 burst-to-burst modulation (formerly 'PA modulation'; "
                        "-2.15 / -2.39 / -4.77 Hz at 433 / 915 / 2400 MHz): at 89_433 the I/Q-path "
                        "compression product, kap conj(s)^3 with the counter-rotating s^5 pair, turning with "
                        "the modulation phasor (pa_gain_mod.json 'iq_path_cubic'); elsewhere the gain step"))
    g.add_argument("--rx-spur", dest="rx_spur", action="store_const", const=True, default=None,
                   help=S("the receiver's phase spur at 915 MHz too (on at 433 and 2400 MHz by default)",
                     "add the BB60 receiver's phase spur (1168-sample period, "
                        "phase fixed to the capture start) as real captures carry "
                        "it. Default: on at 433 and 2400 MHz, off at 915 MHz; this "
                        "option adds it at 915 MHz too (the fitted parameters exclude it)"))
    g.add_argument("--no-rx-spur", dest="rx_spur", action="store_const", const=False,
                   help=A("leave the receiver spur out at 433 and 2400 MHz too, the command line's default before "
                          "2026-11-18 (rx_spur=False from Python)"))
    g.add_argument("--channel", default=None,
                   help=S("a propagation channel from a bank shipped in data/channels, e.g. tdla_300ns or mix",
                     "a propagation channel from a tap bank shipped in data/channels (e.g. tdla_300ns, "
                        "tdld_30ns, mix; 3GPP TDL at 5 MS/s). One realisation per run; SNR as set. Off = no channel. "
                        "Sionna is needed only to make new banks (make_channel_bank.py)"))
    g.add_argument("--channel-per-burst", action="store_true",
                   help=S("with --channel: a new channel every burst",
                     "with --channel: a new realisation every burst (block fading)"))
    g.add_argument("--channel-fade", action="store_true",
                   help=S("with --channel: the SNR moves with the channel gain",
                     "with --channel: the noise referenced to the power before the channel, so the "
                        "SNR moves with the channel gain (default: data power restored, SNR as set)"))

    g = ap.add_argument_group("closer match to real captures (opt-in; docs/training_sets.md says what each "
                              "does to twin-trained nets)")
    g.add_argument("--match-captures", dest="match_captures", action="store_const", const=True, default=None,
                   help=S("on by default: this config's options that bring the twins closest to real captures",
                     "on by default (2026-12-09): this config's options below that bring the twins closest to real "
                        "captures: --no-rx-dc "
                        "--hw-frame --leak-pn everywhere; --leak-lattice --inburst-leak --hw-image --hw-swing "
                        "where the lattice runs (not 77_2400); 89_433 --pa-quintic; 89_2400 --per-radio-pn "
                        "--pn-far; 77_433 --pa-gain77; 77_2400 --pa-gain77 --per-radio-pn --pn-far "
                        "--leak-tail-cal --leak-phase. An option the run cannot take with the others given is "
                        "left out and named"))
    g.add_argument("--pa-quintic", action="store_true",
                   help=A("89_433, 89_915: add each radio's measured quintic, u + b u|u|^2 + b5 u|u|^4 "
                        "(pa_quintic.json). Off = the cubic alone"))
    g.add_argument("--per-radio-iq-phase", action="store_true",
                   help=A("each radio's measured IQ phase imbalance (iq_phase.json: July mean from the iq_time "
                        "estimator, plus the fleet's run spread beyond its floor) in place of the fleet draw, applied "
                        "as given at the modulator (no inverse calibration); configs in iq_phase.json only. Amplitude "
                        "keeps its draw. Off = the fleet draw"))
    g.add_argument("--iq-at-modulator", action="store_true",
                   help=A("the IQ block at the modulator, where the default puts it, with the stored values applied "
                        "as given: no inverse calibration through the PA. Off = calibrated"))
    g.add_argument("--iq-before-pa", action="store_true",
                   help=A("the IQ block on the PA input, after phase noise and the burst transient, with the stored "
                        "values as given. Off = at the modulator"))
    g.add_argument("--pa-gain77", dest="pa_77", action="store_true",
                   help=A("gain 77: each radio's small measured cubic instead of 0 (pa_77.json, "
                        "sized so the burst-feature fit reads as on real July). Off = gated to 0"))
    g.add_argument("--pn-sample-rate", action="store_true",
                   help=A("phase noise drawn at the sample rate from curves that reach 2.5 MHz "
                        "(pn_curves_fs.json), in place of the 1 MHz draw interpolated to the sample rate; "
                        "takes the place of --pn-far, also in --match-captures"))
    g.add_argument("--pn-far", action="store_true",
                   help=A("89_2400: phase noise above the curve's 500 kHz end, a flat level "
                        "from 0.5 to 1.5 MHz, drawn per burst at the sample rate (pn_far.json; the radio's "
                        "own where its curve is its own, else the fleet median)"))
    g.add_argument("--leak-tail-cal", dest="leak_cal", action="store_true",
                   help=A("inject the leakage so the null-tail tone reads as on real captures "
                        "(leak_tail_cal.json: a per-band gain and a fixed coherent part). Off = the table's level"))
    g.add_argument("--leak-phase", action="store_true",
                   help=A("the leakage angle relative to the signal drawn around the radio's "
                        "measured value (leak_phase.json). Off = uniform per run"))
    g.add_argument("--pa-mod-full", action="store_true",
                   help=A("earlier extension of the gain-89 modulation (block 7): adds to the default gain step "
                        "and swings an in-band-only cubic swing and a broadband part (the burst times a white "
                        "pattern per run), and turns the modulation on at gain 77. At 89_433 it brings back "
                        "the earlier gain-step model in place of the I/Q-path default"))
    g.add_argument("--pa-mod-shaped", action="store_true",
                   help=A("earlier model of block 7 (89_433): --pa-mod-full with its broadband part drawn with "
                        "the measured spectrum (pa_gain_mod.json 'broadband_shape'), additive, rms per unit |b|; "
                        "in place of the I/Q-path default"))
    g.add_argument("--static-swing", action="store_true",
                   help=A("89_433, with the I/Q-path default of block 7: a symbol-level stand-in for the parts of the "
                        "modulation the default leaves out (docs/signal_chain.md, block 7). Adds the burst's fixed distortion (PA, "
                        "ISI, settling, ripple), in the signal band, times the modulation phasor once and twice per "
                        "cycle, at the size measured on real captures (static_swing.json). Off = not added"))
    g.add_argument("--leak-lattice", action="store_true",
                   help=A("89_433, 77_433, 89_915, 77_915, 89_2400: each run's leak from the radio's measured groups "
                        "(leak_lattice_table.json, July): the steady LO part, or a DC-correction state one converter "
                        "step from it, picked per run with the measured weights, plus the scatter inside the group. The "
                        "run's clock sets the angle: the groups' axis lies at (P + q0) / 4 against the carrier, q0 per "
                        "config, P = the phase of the swing, which is set by the capture start. At gain 89 P is read "
                        "from the run's swing (its start phase drawn from the fleet, as without the flag); at gain 77 "
                        "P is drawn around the fleet's. In place of the leak level and angle draws, so --leak-tail-cal "
                        "and --leak-phase do nothing with it. The table's 24 radios only. Off = level and angle drawn "
                        "independently"))
    g.add_argument("--no-rx-dc", action="store_true",
                   help=A("No receiver DC, as on the real captures (433 MHz under -96 dB re the data, 915 and 2400 MHz "
                        "under -77 dB). Off = the fleet's per-run receiver DC"))
    g.add_argument("--hw-frame", action="store_true",
                   help=A("One clock for the terms fixed in the transmitter's I/Q frame. UHD's FPGA turns the samples "
                        "at f_d against the LO, the remainder of the synthesiser's tuning on the FPGA's frequency word "
                        "(UHD up to 4.9, 40 MHz tick: +0.540, +0.596, +1.192 Hz at 433, 915, 2400 MHz, as measured), so "
                        "the leak turns at -f_d and the gain-89 swing at "
                        "-4 f_d. Each run draws one capture delay tau (seconds), which sets the swing's start and, "
                        "with --leak-lattice, the leak's clock at both gains. Off = the measured rates, and the "
                        "start phases drawn on their own"))
    g.add_argument("--inburst-leak", action="store_true",
                   help=A("With --leak-lattice: the leak under the burst from its own per-radio table "
                        "(inburst_dc_table.json, July): K per radio + a slope per config times the run's tail vector, "
                        "plus a per-run scatter, in the run's clock frame. On real captures the leak under the burst "
                        "moves only 0.2-0.3 of the tail's converter step. The tail and the gap are unchanged. Off = the "
                        "tail's leak under the burst as well"))
    g.add_argument("--leak-pn", action="store_true",
                   help=A("The leak takes the burst's phase noise, as the LO it is: the tone in the burst and the null "
                        "tail, its PA cross terms, the --inburst-leak term, and the gap leak (the run's continuous "
                        "process). On real captures the leak stays coherent with the carrier through a run. Not with "
                        "--per-burst-pn. Off = the leak without phase noise"))
    g.add_argument("--hw-image", action="store_true",
                   help=A("With --leak-lattice: the IQ image at the modulator, turning at twice the leak's rate with "
                        "the run's clock, from its own per-radio table (iq_image_table.json, July), in place of the "
                        "carrier-frame IQ block. It passes the PA as the real one does. On real captures the image "
                        "turns at -2 f_d in every config and nothing of it stays fixed against the carrier. Off = the "
                        "IQ block in the carrier frame"))
    g.add_argument("--hw-swing", action="store_true",
                   help=A("With --leak-lattice and --hw-frame: the swing in the transmitter's I/Q frame, turning at "
                        "four times the leak's rate with the run's clock: a conj(s)^3 term (at 89_433 and 89_915 "
                        "sized from the run's own PA cubic, the PA's squeeze on a switched mixer's output; elsewhere "
                        "the measured floor, swing_kap_table.json) and the breathing of the compression curve, "
                        "|s|^2 s and |s|^4 s at the measured ratios (not at 77_433). It replaces the gain-89 "
                        "modulation's cubic swing (at 89_433 the whole route), sets its gain step and tap swing at "
                        "89_915 and 89_2400 to what the swing leaves of the measured ones, and gives gain 77 its "
                        "swing. Not with "
                        "--pa-mod-full, --pa-mod-shaped or --static-swing. Off = the fitted gain-89 modulation and "
                        "no swing at gain 77"))

    # Hidden: old spellings of renamed flags, and options that reproduce earlier versions.
    # All still work; CHANGELOG.md "Reproducing earlier versions" lists each with its date.
    ap.add_argument("--no-pa-mod", dest="pa_mod", action="store_false", help=H)
    ap.add_argument("--pa-77", dest="pa_77", action="store_true", help=H)
    ap.add_argument("--leak-cal", dest="leak_cal", action="store_true", help=H)
    ap.add_argument("--pa-mod", dest="pa_mod", action="store_true", help=H)
    ap.add_argument("--no-pa-clean", dest="pa_clean", action="store_false", default=True, help=H)
    ap.add_argument("--pa-clean", dest="pa_clean", action="store_true", help=H)
    ap.add_argument("--continuous-pn", action="store_true", help=H)
    ap.add_argument("--iq-path-cubic", dest="iq_path_cubic", action="store_const", const=True, default=None,
                    help=H)                 # the default at 89_433 since 2026-11-17
    ap.add_argument("--gain-step-mod", dest="iq_path_cubic", action="store_const", const=False, help=H)
    ap.add_argument("--fleet-pn", dest="per_radio_pn", action="store_const", const=False,
                    help=H)                 # every radio on the fleet curve: the default before 2026-11-17
    ap.add_argument("--leak-before-pa", action="store_true", help=H)   # the default since 2026-12-06
    ap.add_argument("--iq-after-pa", action="store_true", help=H)      # IQ after the ripple: before 2026-12-06
    ap.add_argument("--leak-after-pa", action="store_true", help=H)    # no PA cross terms: before 2026-12-06
    ap.add_argument("--old-pn-level", action="store_true", help=H)     # 30ECB71's failed fit kept: before 2026-12-06b
    for _f in ("--radial-filler", "--per-burst-pn", "--cubic-preamble", "--old-leakage", "--gate-pa-2400",
               "--old-pa-mod-swing", "--old-pa-mod-depth", "--random-pa-mod-phase", "--bb60-passband",
               "--raw-taps", "--full-transient", "--fleet-pa-mod-size", "--no-pa-mod-2400", "--rx-tail-fir",
               "--zero-gap", "--pn-nyquist-half"):
        ap.add_argument(_f, action="store_true", help=H)
    ap.add_argument("--no-radio-folder", action="store_true", help=H)  # <out>/<config>/: before 2026-12-06 (ninth)
    ap.add_argument("--old-match-captures", action="store_true", help=H)  # the 2026-11-17 list: before 2026-12-09
    ap.add_argument("--no-match-captures", dest="match_captures", action="store_const", const=False,
                    help=H)                 # the plain chain: the default before 2026-12-09 (third update)
    if not args:
        ap.print_usage(sys.stderr)
        ap.exit(2, "\nno options given, nothing written. Quick start:\n"
                   "  python synth_dataset.py --radio 30BF7B6 --config 77_433 --runs 2 --bursts 6 --out ./out\n"
                   "-h lists the options; --list-radios lists the radios and their configs.\n")
    a = ap.parse_args(args)
    if a.help_advanced:
        ap.print_help()
        ap.exit()
    if a.list_radios:
        for _r, _cfgs in _radio_configs().items():
            print(f"{_r}  {' '.join(_cfgs)}")
        return
    if (a.channel_per_burst or a.channel_fade) and not a.channel:
        ap.error("--channel-per-burst / --channel-fade need --channel")

    _notes = io.StringIO()             # profile_from_log's own lines: all of them for --dry-run, notices otherwise
    with contextlib.redirect_stdout(_notes):
        prof, var = profile_from_log(a.radio, a.config, a.radial_filler,
                                     continuous_pn=not a.per_burst_pn,
                                     rx_spur=a.rx_spur,          # None: RX_SPUR_DEFAULT, as from Python
                                     cubic_preamble=a.cubic_preamble,
                                     pa_clean=a.pa_clean, pa_mod=a.pa_mod,
                                     old_leakage=a.old_leakage,
                                     fingerprint_only=not a.per_radio_nuisance,
                                     pa_gate_2400=a.gate_pa_2400, snr_drop_db=a.snr_drop_db,
                                     full_transient=a.full_transient, raw_taps=a.raw_taps,
                                     bb60_passband=a.bb60_passband,
                                     random_pa_mod_phase=a.random_pa_mod_phase,
                                     old_pa_mod_swing=a.old_pa_mod_swing,
                                     old_pa_mod_depth=a.old_pa_mod_depth,
                                     per_radio_transient=a.per_radio_transient,
                                     per_radio_pn=a.per_radio_pn,
                                     no_pa_mod_2400=a.no_pa_mod_2400,
                                     pa_mod_full=a.pa_mod_full,
                                     fleet_pa_mod_size=a.fleet_pa_mod_size,
                                     pa_quintic=a.pa_quintic, pa_mod_shaped=a.pa_mod_shaped,
                                     pn_far=a.pn_far, leak_cal=a.leak_cal, pa_77=a.pa_77,
                                     rx_tail_fir=a.rx_tail_fir, leak_phase=a.leak_phase,
                                     channel=a.channel, channel_per_burst=a.channel_per_burst,
                                     channel_fade=a.channel_fade, iq_path_cubic=a.iq_path_cubic,
                                     zero_gap=a.zero_gap,
                                     match_captures=a.match_captures,
                                     pn_sample_rate=a.pn_sample_rate, pn_nyquist_half=a.pn_nyquist_half,
                                     static_swing=a.static_swing, per_radio_iq_phase=a.per_radio_iq_phase,
                                     iq_before_pa=a.iq_before_pa, iq_at_modulator=a.iq_at_modulator,
                                     leak_before_pa=a.leak_before_pa, iq_after_pa=a.iq_after_pa,
                                     leak_after_pa=a.leak_after_pa, old_pn_level=a.old_pn_level,
                                     leak_lattice=a.leak_lattice, no_rx_dc=a.no_rx_dc, hw_frame=a.hw_frame,
                                     inburst_leak=a.inburst_leak, leak_pn=a.leak_pn, hw_image=a.hw_image,
                                     hw_swing=a.hw_swing, old_match_captures=a.old_match_captures)
    if a.dry_run:
        print(_notes.getvalue(), end="")
        describe(prof, var)
        print("\n--dry-run: nothing written.")
        return
    # a normal run: a short summary; --dry-run prints the full table
    _basic = {"--radio", "--config", "--runs", "--bursts", "--seed", "--out"}
    _given, _skip = [], False
    for _t in args:
        if _skip:
            _skip = False
        elif _t.split("=", 1)[0] in _basic:
            _skip = "=" not in _t           # its value is the next word
        else:
            _given.append(_t)
    print(f"{prof['radio']} / {prof['config']}, carrier {prof['fc_hz'] / 1e6:.2f} MHz: {a.runs} "
          f"run{'s' if a.runs != 1 else ''} of {a.bursts} burst{'s' if a.bursts != 1 else ''}, seed {a.seed}")
    print("options: " + (" ".join(_given) if _given else "none (fingerprint-only defaults)"))
    for _ln in _notes.getvalue().splitlines():
        if not _ln.strip().startswith("CFO: precise per-run values for all"):
            print(_ln)
    stamp = datetime.now(timezone.utc)
    out = a.out or (f"New_captures/4QAM_{a.radio}syn_sweep_"
                    f"{stamp:%Y%m%d}_{stamp:%H%M%S}_syn")
    # the default folder already names the radio and has the layout of a real sweep: no radio folder in it
    root = generate(prof, var, a.runs, a.bursts, out, seed=a.seed,
                    radio_folder=a.out is not None and not a.no_radio_folder)
    print("wrote run_001" + (f" ... run_{a.runs:03d}" if a.runs > 1 else "") + f" -> {root}")
    print(f"profile + ground truth -> {root}")


if __name__ == "__main__":
    main()
