"""Synthetic radios over several capture sessions, for multi-session training: an EXAMPLE built on the generator.

Every radio is synthetic. Its fingerprints are drawn once, from a normal with the mean and covariance of the 24 measured
radios, and every other per-radio value of the generator's profile is set to the fleet's. A session plays one capture visit: the
receiver and the setup shift for all radios of the session together, each radio shifts on its own as well, and its
fingerprints move by the amount measured between two real sessions. Each run has its own carrier offset, drawn the same
way for every radio, so the offset does not tell the radios apart. The chain is the generator's earlier default
(--no-match-captures) at the chosen config, with the receiver spur, the PA quintic at 89_433 and the gain-77 PA at
gain 77. No network has been trained on this script's output.

Sizes (defaults): 50 radios x 2 sessions x 150 runs x 150 bursts at one config, 2,250,000 bursts of 6500 samples at
5 MS/s, about 118 GB. A run of 150 bursts takes about 2 s on one core, so a config takes about 8 core-hours (2 hours
with the default 4 workers). Run the script once per config; the same --seed gives the same 50 radios at every config.
--dry-run prints the sizes, the fleet's fingerprint statistics, the ties, the radios at risk of the inverse IQ
fallback (below), the fleet values and the free space, and writes nothing.

    python examples/multi_session_bursts.py --tiny --out ms_tiny                 # 3 radios x 2 x 2 x 4: seconds
    python examples/multi_session_bursts.py --config 89_433 --out ms_89_433 --dry-run
    python examples/multi_session_bursts.py --config 89_433 --out ms_89_433     # about 118 GB
    python examples/multi_session_bursts.py --config 89_915 --out ms_89_915
    python examples/multi_session_bursts.py --config 77_433 --out ms_77_433
    python examples/multi_session_bursts.py --config 77_915 --out ms_77_915
    python examples/multi_session_bursts.py --config 89_433 --out ms_cap --capture-runs   # runs as the real sets

Fingerprints, per config:
  PA          89_433: the cubic (Re b, Im b), the quintic and the I/Q-path pair; 89_915 and 77_433: the cubic;
              77_915: none (the measured radios have no PA term there)
  leak        level, dBc, with a run spread of 1.5 dB; start angle, uniform on the circle, with a run spread of 20 deg
              (with --capture-runs at 433 MHz: the measured radios', below)
  phase noise level at 1 kHz on the fleet's curve
All but the start angle are one draw from a normal with the mean and covariance of the 24 measured radios at the config,
computed at start (the sample covariance of 24 radios, not shrunk; set.json and --dry-run give the means, sds, extremes
and correlations). Every combination of them that a reader can fit has the fleet's spread: the measured parts go
together (at 89_433 Re b and the quintic's real part have a correlation of -0.97), and a cubic fitted with the quintic
folded in spreads as it does over the measured radios. The normal is not cut: about one 89_433 radio in three lies
beyond a measured extreme in some part.
The same radio is one radio across configs. Its leak level at 433 and 915 MHz follows itself at each gain, and its Re b
at 433 and 915 MHz at gain 89, with the measured fleet's correlation (Pearson over the 24 radios, computed at start),
taken on the normal scores; a tied part's correlations with the other parts of its config shrink by sqrt(1 - r^2).
Every other part is drawn independently per config.

SNR here is the noise alone against the data, after the receive filter. The null tail between bursts holds the leak and
the receiver DC as well, so its power is the noise plus the leak; truth snr_db is that whole tail, as the generator
defines it, and truth noise_snr_db the noise alone. The noise is never reduced to make room for a strong leak.

Sessions, per config: each nuisance is centre + session part + the radio's own part, both uniform. The centres of the
noise SNR, receiver DC and burst transient are the fleet's medians at the config. The ISI shift (in our captures at
433 MHz the receiver's temperature moves it by -14.4 kHz per deg C; not measured at 915 MHz) has both parts shared by
the four configs of a session. The IQ image is the radio's own, the same in every session (below).
Fingerprint movement per radio and session, sd of a truncated normal (|z| <= 2.5):
  PA          Re and Im parts x the fleet sd: 89_433 0.318 and 0.36, plus 1.31 shared by the radios of a session on
              the Im parts; 77_433 0.284 and 0.342; 89_915 0.686 and 0.533
  leak level  2.22 / 0.55 / 2.08 / 0.43 dB at 89_433 / 77_433 / 89_915 / 77_915
  PN level    0.14 dB, and the leak start angle 25 deg, at every config (measured at 89_433 only)
The parts move together in the fleet's between-radio shape (the movement's normals mixed by the Cholesky factor of the
fleet's correlation), so the cubic a reader fits moves by its own measured share. Only that fitted cubic's movement was
measured; the shape between parts is taken from the between-radio shape. These sizes were measured on 12 radios between
two sessions one to two months apart and are given per session (the measured movement over sqrt 2), so two sessions
differ by the measured amount. Part of the measured movement is a measurement effect: the start time of a capture moves
the run-mean PA imaginary part, and the leak level moves in steps of the converter. Read them as an upper size.
At gain 89 the PA's modulation swings the cubic within a run, so a cubic fitted on a few dozen bursts follows a radio's
drawn PA only loosely; reading the PA takes many bursts, as on the measured radios.

Inverse IQ calibration: where the PA bends strongly the generator cannot invert the IQ image through it and applies the
stored image as given (a warning, truth iq_inverse_fallback). --dry-run counts the radios at risk on 128 reference
bursts; set.json lists them (iq_fallback_risk_sessions) and the runs that took the fallback.

Each run: carrier offset uniform on +-3 ppm, payload, phases, phase noise and the other run spreads from the cell's run
stream; its leak level (the cell's + N(0, 1.5 dB)) and noise SNR (the cell's + N(0, 1 dB)) from the cell's level
stream; the bursts are consecutive from a start burst drawn uniform on 0 .. 761 - bursts (a real capture holds about
762).

--capture-runs (off by default; off, the output is the same as before the option): runs as the measured sets hold them.
  Bursts   each run is a whole capture of 762 bursts from its first, and keeps its bursts spread over it as the
           measured sets do: capture bursts np.linspace(0, 761, bursts) rounded down (50 bursts: 0, 15, 31, 46 .. 761).
           Capture burst k is slot 1 + k: 764 are generated and the one at sample 0 is never kept; a slot 1 the
           detector missed is cut at its place (filled).
           Over a run the leak then turns against the carrier as in the captures, at the chain's measured -0.540 Hz:
           -0.2537 deg per burst period, -3.94 deg between kept bursts at 50 bursts, -193 deg from the first kept burst
           to the last; and a run sees the gain-89 modulation's whole cycle. Over a capture the sampling clock moves
           the starts by up to about 15 samples, so the cut judges each start against its run's line of detected
           starts (clock_line) in place of the slot. truth: kept (the capture bursts) and first_burst 0; the start
           burst draw (7206) is not read. The capture is built by fast_run.py (the same chain from a few run
           waveforms; its docstring states each difference from the generator's synth_run, the largest -78 dB of
           the burst) and cut with starts_fast (the same detection rule). A run then takes about 1 s on one core,
           about 0.6 s without the option.
  Leak     at 433 MHz each radio's start angle (at the capture's first burst) is drawn from the measured radios
  angle    (data/leak_phase.json): circular mean + circular sd x the same normal as without the option, mod 2 pi
           (89_433: -141 and 43 deg; 77_433: -27 and 20 deg), with their median run spread (17 and 6 deg) in place of
           20 deg. The table has no 915 MHz entry; there the angle is as without the option.

IQ image: at the size measured on the radios, about -65 dB at 89_433 (the default since 2026-12-14). --no-measured-image
restores the earlier output byte for byte: an imbalance drawn per radio and session from +-0.15 dB and +-1 deg, -43 to
-45 dB by config.
  Radio    one complex image z per radio and config, the coefficient of conj(t) over that of t (an amplitude ratio),
           drawn once for the four configs from a normal with the mean and covariance of the 24 radios of
           data/iq_image_table.json (July); the same in every session. In the second real session, on 12 radios at
           89_433, the level moved by 0.4 dB at the median and 1.4 dB at most.
           (One of the 24 does not hold its image over the runs at 77_433: coherence 0.26.)
  Run      z e^(j phi) + e: phi uniform (a capture starts anywhere on the image's turn), e normal with the 24 radios'
           median run spread on each axis (sd_excess; 89_433: 0.095e-3).
  Chain    the table reads z in a fit on t, t|t|^2, t*, 1 (gain 89: also t|t|^4, t*^3). Through the PA that fit reads
           P rho + Q conj(rho) of an image rho at the modulator, P = <|t|^2 (1 + 2b|t|^2 + 3b5|t|^4)>, Q =
           <t^4 (b + 2b5|t|^2)>; on the radios the image turns, which averages Q out. So rho = z / P here, and one run
           reads z + (Q / conj(P)) conj(z): at 89_433 up to about 2.2 dB over |z| and 2.9 dB under it, with phi.
  Truth    image_radio and image_run, [re, im] of z and of the run's image, are the values to use. iq_amp_db and
           iq_phase_deg are then only the pair that gives rho through the generator's inverse IQ calibration.
  Not in   the measured image turns within a capture at twice the leak's rate (about 390 deg at 89_433), with an angle
           tied to the leak's; here it stands still in a run. So a run's mean image keeps its size here (-65 dB) and
           nearly cancels in a capture (-83 dB).

Draws: numpy default_rng with keys [seed, tag, ...]; c = the config's place in CONFIGS counted from 1 (0 = every
config), i = the radio, s = the session.
  7201 [i]               fingerprint normals of all four configs (one radio across configs)
  7202 [s, 0], [s, c]    session parts: ISI shift (every config), the others of config c
  7203 [i, s, 0], [i, s, c]  the radio's own parts, the same split
  7204 [c, i, s]         with --no-measured-image, the IQ imbalance
  7205 [c, i, s]         the runs, in order (so the first n runs of a cell do not depend on --runs)
  7206 [c, i, s]         start bursts, in order
  7207 [c, i, s]         movement, the radio's own part
  7208 [c, s]            movement, the session's part
  7209 [c, i, s]         each run's leak level and noise SNR, in order
  7210 [i]               the image normals of all four configs
  7211 [c, i, s]         each run's image angle and spread, in order
Bursts are cut as the measured sets are: start found by correlation with the preamble after an x^4 carrier estimate,
each burst scaled to unit rms over its data. A start more than 4 samples from its slot is cut at the slot; a slot the
detector missed is cut at the slot too (truth: recut, filled). The cut follows each burst, so the sampling clock's slip
along a run stays in the bursts' timing.

Files in --out (one config), radios R00.. in order:
  <radio>_x.npy        (sessions x runs x bursts, 6500) complex64, by session, then run, then burst
  <radio>_run.npy      int32, run = (session - 1) x runs + j, 1 .. sessions x runs
  <radio>_session.npy  int16, 1 .. sessions
  <radio>_tx.npy       (sessions x runs, 6500) complex64, each run's transmitted burst (the run's bursts share its
                       payload); <radio>_txrun.npy int32, its run
  <radio>_truth.json   per run: run, session, j, first_burst, first_slot, the cut's counts, noise_snr_db (with
                       --capture-runs also kept), image_radio and image_run (not with --no-measured-image) and the
                       generator's draws (carrier offset ref_ppm, leak level lo_leak_dbc and whole-tail snr_db among
                       them) for the kept bursts
  set.json             radios, sizes, every draw, the fleet values and fingerprint statistics, md5 of every file;
                       written last
  plan.json            what the build was asked for; a rerun of the same command continues a stopped build
A radio's files are written under .part names and renamed when complete; <radio>.done.json marks it done.

The same command on the same machine with the same numpy, scipy and BLAS writes the same bytes, whatever --workers.
Another CPU can change the last bits, even at the same numpy vector level; the md5 then differ (CHANGELOG, 2026-12-11).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # before numpy: one thread per worker, the same bytes on every run

import argparse  # noqa: E402
import contextlib  # noqa: E402
import copy  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402
import scipy.signal  # noqa: E402
import scipy.special  # noqa: E402
import scipy.stats  # noqa: E402

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
import fast_run  # noqa: E402
import rx_spur  # noqa: E402
import synth_dataset as sd  # noqa: E402

CONFIGS = ("89_433", "89_915", "77_433", "77_915")
OPTIONS = {"89_433": dict(pa_quintic=True), "89_915": {}, "77_433": dict(pa_77=True), "77_915": dict(pa_77=True)}
F1 = {"89_433": ("pa_b_re", "pa_b_im", "pa_b5_re", "pa_b5_im", "s5_re", "s5_im", "s5_env_re", "s5_env_im"),
      "89_915": ("pa_b_re", "pa_b_im"), "77_433": ("pa_b_re", "pa_b_im"), "77_915": ()}
FP = {c: F1[c] + ("leak_dbc", "pn_1k_db", "leak_angle_rad") for c in CONFIGS}
LATENT = tuple((c, k) for c in CONFIGS for k in FP[c])          # the order of a radio's normals (tag 7201)
TIES = (("89_915", "leak_dbc", "89_433"), ("89_915", "pa_b_re", "89_433"), ("77_915", "leak_dbc", "77_433"))
TAGS = dict(fp=7201, common=7202, own=7203, iq=7204, run=7205, pos=7206, move_own=7207, move_common=7208,
            level=7209, image=7210, image_run=7211)
IQ_RANGES = {"iq_amp_db": (-0.15, 0.15), "iq_phase_deg": (-1.0, 1.0)}   # per-run IQ of the fleet at 89_433
LEAK_DB_RUN_SD = 1.5
LEAK_ANGLE_RUN_SD = math.radians(20)
CFO_PPM = 3.0
RUN_LEN = 762
MOVE = {"89_433": dict(re=0.318, im=0.36, im_common=1.31, leak_dbc=2.22),
        "77_433": dict(re=0.284, im=0.342, im_common=0.0, leak_dbc=0.55),
        "89_915": dict(re=0.686, im=0.533, im_common=0.0, leak_dbc=2.08),
        "77_915": dict(re=0.0, im=0.0, im_common=0.0, leak_dbc=0.43)}
MOVE_PN_DB = 0.14
MOVE_ANGLE_RAD = math.radians(25)
MOVE_ZMAX = 2.5
MOVE_ZSD = math.sqrt(1 - 2 * MOVE_ZMAX * math.exp(-MOVE_ZMAX ** 2 / 2) / math.sqrt(2 * math.pi)
                     / math.erf(MOVE_ZMAX / math.sqrt(2)))      # sd of N(0, 1) cut at +-2.5; z / MOVE_ZSD has sd 1
NUISANCE_KEYS = ("noise_snr_db", "dc_log10", "transient_deg", "spur_scale", "spur_phase_rad")
TINY = dict(radios=3, sessions=2, runs=2, bursts=4)
DEFAULTS = dict(radios=50, sessions=2, runs=150, bursts=150)
L = sd.BURST_LEN
DS, DE = sd.N_PRE * sd.SPS, (sd.N_PRE + sd.N_DATA) * sd.SPS
GAP_TOL = 4
BYTES_PER_BURST = L * 8 + 4 + 2
TRUTH_BYTES = 2000                          # per run of _truth.json, generous (about 1.2 kB)


# Small linear algebra in plain Python (math.fsum), so the draws do not depend on the machine's BLAS
def _mean(xs: Sequence[float]) -> float:
    return math.fsum(xs) / len(xs)


def _cov(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Sample covariance, ddof 1."""
    mx, my = _mean(xs), _mean(ys)
    return math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (len(xs) - 1)


def _cholesky(a: Sequence[Sequence[float]]) -> list[list[float]]:
    """Lower-triangular L with L L^T = a."""
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - math.fsum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                if s <= 0:
                    raise SystemExit("the fleet's correlation matrix is not positive definite")
                low[i][i] = math.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    return low


def _mix(low: Sequence[Sequence[float]], e: Sequence[float]) -> list[float]:
    """L e for a lower-triangular L."""
    return [math.fsum(low[i][j] * e[j] for j in range(i + 1)) for i in range(len(low))]


def kept_bursts(bursts: int, n: int = RUN_LEN) -> list[int]:
    """With --capture-runs, the capture bursts a run keeps (0 = the capture's first burst), as the measured sets keep
    them: np.linspace(0, n - 1, bursts) rounded down; every burst once from bursts >= n."""
    if bursts >= n:
        return list(range(n))
    return [int(k) for k in np.linspace(0, n - 1, bursts).astype(int)]


# ---------------------------------------------------------------- the measured fleet

@functools.lru_cache(maxsize=None)
def leak_angle_fleet(config: str) -> dict | None:
    """With --capture-runs, the measured radios' leak start angle at config (data/leak_phase.json: the leak against the
    signal at a run's first burst, the generator's own offset removed): the circular mean and circular sd
    sqrt(-2 ln R) of the radios' centres and the median of their run sds, radians; None where the table has no entry
    (915 MHz)."""
    table = json.loads((sd._setting("DATA") / "leak_phase.json").read_text(encoding="utf-8"))
    e = table.get("configs", {}).get(config)
    if not e:
        return None
    c = [float(v[0]) for v in e.values()]
    cos, sin = math.fsum(math.cos(x) for x in c) / len(c), math.fsum(math.sin(x) for x in c) / len(c)
    return dict(mean_rad=math.atan2(sin, cos), sd_rad=math.sqrt(-2 * math.log(math.hypot(cos, sin))),
                run_sd_rad=float(statistics.median(float(v[1]) for v in e.values())), radios=len(c))


@functools.lru_cache(maxsize=1)
def image_fleet() -> dict:
    """The measured radios' IQ image (data/iq_image_table.json, the radios with all of CONFIGS):
    the mean and covariance (ddof 1) of (re, im) config by config in CONFIGS order, and per config the radios' median
    run spread on each axis, all in 1e-3 of the data's gain."""
    t = json.loads((sd._setting("DATA") / "iq_image_table.json").read_text(encoding="utf-8"))["configs"]
    radios = [r for r in t[CONFIGS[0]] if all(r in t[c] for c in CONFIGS)]
    cols = [[float(t[c][r][k]) for r in radios] for c in CONFIGS for k in ("re", "im")]
    return dict(radios=len(radios), mean=[_mean(x) for x in cols], cov=[[_cov(x, y) for y in cols] for x in cols],
                run_sd={c: float(statistics.median(float(t[c][r]["sd_excess"]) for r in radios)) for c in CONFIGS})


def _profile(radio: str, config: str) -> tuple[dict, dict]:
    with contextlib.redirect_stdout(io.StringIO()):
        return sd.profile_from_log(radio, config, rx_spur=True, match_captures=False, **OPTIONS[config])


def _own(prof: dict, k: str) -> float:
    """A measured radio's value of fingerprint component k."""
    if k.startswith("s5"):
        part = "s5_env" if k.startswith("s5_env") else "s5"
        return float(prof["iq_path_cubic"][part][0 if k.endswith("_re") else 1])
    if k == "leak_dbc":
        return float(prof["lo_leak_dbc"])
    if k == "pn_1k_db":
        return sd._curve_at(prof["pn_curve_fitted"], 1e3)
    return float(prof[k])


@functools.lru_cache(maxsize=None)
def _fleet_profiles(config: str) -> tuple[tuple[str, ...], tuple[tuple[dict, dict], ...]]:
    radios = tuple(r for r, cfgs in sd._radio_configs().items() if config in cfgs)
    return radios, tuple(_profile(r, config) for r in radios)


@functools.lru_cache(maxsize=None)
def fleet(config: str) -> dict:
    """The measured radios at config: fleet medians of the per-radio fields the design does not draw; for the
    fingerprints other than the leak angle (keys), their mean, sd (ddof 1) and extremes (stats), the correlation matrix
    (corr) and its Cholesky factor (chol); the radios' own values (own, for the ties)."""
    radios, pv = _fleet_profiles(config)
    P, V = [p for p, _ in pv], [v for _, v in pv]

    def med(xs: Sequence[float]) -> float:
        return float(np.median(np.asarray(xs, float)))
    f_mask = [f for f, _ in P[0]["pn_mask"]]
    if any([f for f, _ in p["pn_mask"]] != f_mask for p in P):
        raise SystemExit(f"{config}: the radios' phase-noise masks are on different grids")
    pn_used = {sd._curve_at(p["pn_curve"], 1e3) for p in P}
    if len(pn_used) != 1:
        raise SystemExit(f"{config}: the radios do not share the fleet's phase-noise curve")
    values = dict(clock_offset_ppm=med([p["clock_offset_ppm"] for p in P]),
                  pa_cubic_gain=med([p["pa_cubic_gain"] for p in P]),
                  pn_mask=[[f, med([p["pn_mask"][i][1] for p in P])] for i, f in enumerate(f_mask)],
                  pn_slope_db_dec=med([p["pn_slope_db_dec"] for p in P]),
                  pn_radial_pct_fitted=med([p["pn_radial_pct_fitted"] for p in P]),
                  pn_tangential_deg=med([p["pn_tangential_deg"] for p in P]),
                  clock_mismatch_sd=med([v["clock_mismatch_ppm"]["sd"] for v in V]),
                  pn_1k_db=pn_used.pop(),
                  snr_db=med([p["snr_db"] for p in P]),
                  transient_level_deg=med([p["transient_level_deg"] for p in P]),
                  rx_dc_frac=med([p["rx_dc_frac"] for p in P]))
    # the measured radios' noise alone: their snr_db is the whole null tail, the noise what remains after the leak and
    # the receiver DC (synth_run's accounting)
    rest = [10 ** (-p["snr_db"] / 10) - noise_retain(p) * (10 ** (p["lo_leak_dbc"] / 10) + p["rx_dc_frac"] ** 2)
            for p in P]
    if min(rest) <= 0:
        raise SystemExit(f"{config}: a measured radio's leak fills its null-tail SNR budget")
    values["noise_snr_db"] = med([-10 * math.log10(x) for x in rest])
    if "pa_b_quintic_shift" in P[0]:
        values["pa_b_quintic_shift"] = [med([p["pa_b_quintic_shift"][j] for p in P]) for j in (0, 1)]
    keys = [k for k in FP[config] if k != "leak_angle_rad"]
    own = {k: [_own(p, k) for p in P] for k in keys}
    sds = {k: math.sqrt(_cov(own[k], own[k])) for k in keys}
    corr = [[1.0 if a == b else _cov(own[a], own[b]) / (sds[a] * sds[b]) for b in keys] for a in keys]
    stats = {k: dict(mean=_mean(own[k]), sd=sds[k], min=min(own[k]), max=max(own[k])) for k in keys}
    return dict(radios=list(radios), values=values, keys=keys, stats=stats, corr=corr, chol=_cholesky(corr),
                fleet_sd={k: sds[k] for k in F1[config]}, own=own)


@functools.lru_cache(maxsize=None)
def _chol_of(config: str, keys: tuple[str, ...]) -> list[list[float]]:
    """Cholesky factor of the fleet's correlation restricted to keys."""
    f = fleet(config)
    ix = [f["keys"].index(k) for k in keys]
    return _cholesky([[f["corr"][a][b] for b in ix] for a in ix])


@functools.lru_cache(maxsize=None)
def ties(config: str) -> dict:
    """{component: anchor config, Pearson r over the radios measured at both (the tie on the normal scores), Spearman
    rho (for the record)} for the config's ties."""
    out = {}
    for c, k, a in TIES:
        if c != config:
            continue
        fa, fc = fleet(a), fleet(c)
        both = [r for r in fc["radios"] if r in fa["radios"]]
        xa = [fa["own"][k][fa["radios"].index(r)] for r in both]
        xc = [fc["own"][k][fc["radios"].index(r)] for r in both]
        r = _cov(xa, xc) / math.sqrt(_cov(xa, xa) * _cov(xc, xc))
        out[k] = dict(anchor=a, pearson=r, spearman=float(scipy.stats.spearmanr(xa, xc)[0]), radios=len(both))
    return out


def nuisance_table(config: str) -> dict[str, tuple[float, float, float, float | None]]:
    """(centre, session half-width, own half-width, run sd or None) per nuisance at config."""
    v = fleet(config)["values"]
    t = v["transient_level_deg"]
    return {"isi_shift_khz": (0.0, 100.0, 100.0, 40.0),
            "noise_snr_db": (v["noise_snr_db"], 5.0, 5.0, 1.0),
            "dc_log10": (math.log10(v["rx_dc_frac"]), 0.5, 0.5, None),
            "transient_deg": (t, t * 0.1 / 0.275, t * 0.1 / 0.275, t * 0.013 / 0.275),
            "spur_scale": (1.0, 0.5, 0.5, None),
            "spur_phase_rad": (math.pi, math.pi, math.pi, None)}


# ---------------------------------------------------------------- draws

def _scores(e: dict, config: str) -> dict[str, float]:
    """Normal scores of the config's fingerprints (not the angle): L e, with e the radio's normals of that config."""
    f = fleet(config)
    return dict(zip(f["keys"], _mix(f["chol"], [e[(config, k)] for k in f["keys"]])))


def radio_fp(seed: int, i: int, config: str, capture_runs: bool = False) -> dict[str, float]:
    """Radio i's fingerprints at config: mean + sd x score, the scores L e with the fleet's correlation, a tied part's
    score r x the anchor config's + sqrt(1 - r^2) x its own; the leak start angle uniform on the circle (2 pi ndtr(e)),
    or with capture_runs where data/leak_phase.json has the config the measured fleet's wrapped normal (circular mean +
    circular sd x e, mod 2 pi; the same normal e). The normals of all four configs come from one stream in a fixed order
    (LATENT), so a radio's draws at one config do not depend on which configs are built."""
    e = dict(zip(LATENT, np.random.default_rng([seed, TAGS["fp"], i]).standard_normal(len(LATENT)).tolist()))
    z = _scores(e, config)
    for k, t in ties(config).items():
        r = t["pearson"]
        z[k] = r * _scores(e, t["anchor"])[k] + math.sqrt(1 - r * r) * z[k]
    st = fleet(config)["stats"]
    la = leak_angle_fleet(config) if capture_runs else None

    def angle(x: float) -> float:
        if la is None:
            return 2 * math.pi * float(scipy.special.ndtr(x))
        return (la["mean_rad"] + la["sd_rad"] * x) % (2 * math.pi)
    return {k: (angle(e[(config, k)]) if k == "leak_angle_rad"
                else st[k]["mean"] + st[k]["sd"] * z[k]) for k in FP[config]}


def radio_image(seed: int, i: int, config: str) -> complex:
    """Radio i's IQ image at config (amplitude ratio to the data): mean + L e over the four
    configs, L L^T the fleet's covariance, e from one stream, so the draw does not depend on the configs built."""
    f = image_fleet()
    e = np.random.default_rng([seed, TAGS["image"], i]).standard_normal(2 * len(CONFIGS)).tolist()
    v = [m + x for m, x in zip(f["mean"], _mix(_cholesky(f["cov"]), e))]
    k = 2 * CONFIGS.index(config)
    return complex(v[k], v[k + 1]) * 1e-3


def run_images(seed: int, config: str, i: int, s: int, z: complex, runs: int) -> list[complex]:
    """The image of each run of radio i's session s: z e^(j phi) + e, phi uniform on the circle,
    e normal with the fleet's run spread on each axis; in order, so the first n runs do not depend on runs."""
    g = np.random.default_rng([seed, TAGS["image_run"], config_number(config), i, s])
    sd_run = image_fleet()["run_sd"][config] * 1e-3
    out = []
    for _ in range(runs):
        phi = float(g.uniform(0.0, 2 * math.pi))
        out.append(z * complex(math.cos(phi), math.sin(phi))
                   + sd_run * complex(float(g.standard_normal()), float(g.standard_normal())))
    return out


def config_number(config: str) -> int:
    """The config's word in the keys, 1 .. 4; 0 stands for every config. numpy's SeedSequence pads a key shorter than 4
    words with zeros, so [a, b, c] and [a, b, c, 0] are one stream: under a tag with keys of two lengths every key has
    at least 4 words, and no config is 0."""
    return CONFIGS.index(config) + 1


def move_z(key: list[int], comps: Sequence[str]) -> dict[str, float]:
    """One z per component, in order: N(0, 1) redrawn while |x| > MOVE_ZMAX, divided by MOVE_ZSD."""
    g = np.random.default_rng(key)
    out = {}
    for k in comps:
        x = float(g.standard_normal())
        while abs(x) > MOVE_ZMAX:
            x = float(g.standard_normal())
        out[k] = x / MOVE_ZSD
    return out


def move_mix(e: dict[str, float], config: str, keys: Sequence[str]) -> dict[str, float]:
    """e with its components of keys mixed by the Cholesky factor of the fleet's correlation over keys: the movement
    in the fleet's between-radio shape (each mixed component still has sd 1)."""
    out = dict(e)
    if keys:
        out.update(zip(keys, _mix(_chol_of(config, tuple(keys)), [e[k] for k in keys])))
    return out


def move_sds(config: str) -> tuple[dict[str, float], dict[str, float]]:
    """(own sd, session sd) of each fingerprint component's movement at config."""
    m, fsd = MOVE[config], fleet(config)["fleet_sd"]
    own = {k: (m["im"] if k.endswith("_im") else m["re"]) * fsd[k] for k in F1[config]}
    own.update(leak_dbc=m["leak_dbc"], pn_1k_db=MOVE_PN_DB, leak_angle_rad=MOVE_ANGLE_RAD)
    common = {k: m["im_common"] * fsd[k] for k in F1[config] if k.endswith("_im") and m["im_common"]}
    return own, common


def _parts(seed: int, which: str, ids: list[int], config: str) -> dict[str, float]:
    """Session (which 'common', ids [s]) or own (ids [i, s]) parts, U(-w, w): the ISI shift from the stream of config 0
    (every config), the others from the config's."""
    tab = nuisance_table(config)
    col = 1 if which == "common" else 2
    w = tab["isi_shift_khz"][col]
    out = {"isi_shift_khz": float(np.random.default_rng([seed, TAGS[which], *ids, 0]).uniform(-w, w))}
    g = np.random.default_rng([seed, TAGS[which], *ids, config_number(config)])
    for k in NUISANCE_KEYS:
        w = tab[k][col]
        out[k] = float(g.uniform(-w, w))
    return out


def design(config: str, n_radios: int, n_sessions: int, seed: int, move: bool = True,
           capture_runs: bool = False, measured_image: bool = True) -> dict:
    """Every draw of the set except the runs': per radio its fingerprints, per cell (radio, session) the session and
    own parts, the cell's nuisance values, IQ and the moved fingerprints. capture_runs: the leak start angle as in
    radio_fp. A cell holds the radio's image [re, im]; with measured_image False the earlier iq draw."""
    c = config_number(config)
    f, tab = fleet(config), nuisance_table(config)
    own_sd, common_sd = move_sds(config)
    width = max(2, len(str(n_radios - 1)))
    radios = [f"R{i:0{width}d}" for i in range(n_radios)]
    fps, cells = {}, []
    for i, name in enumerate(radios):
        fp = fps[name] = radio_fp(seed, i, config, capture_runs)
        for s in range(1, n_sessions + 1):
            common, own = _parts(seed, "common", [s], config), _parts(seed, "own", [i, s], config)
            nu = {}
            for k, (centre, _, _, _) in tab.items():
                v = centre + common[k] + own[k]
                nu[k] = v % (2 * math.pi) if k == "spur_phase_rad" else v
            if measured_image:
                z = radio_image(seed, i, config)
                iq = dict(image=[z.real, z.imag])
            else:
                g = np.random.default_rng([seed, TAGS["iq"], c, i, s])
                iq = dict(iq={k: float(g.uniform(*IQ_RANGES[k])) for k in IQ_RANGES})
            cell = dict(radio=name, session=s, fp=dict(fp), **iq, common=common, own=own, nuisance=nu)
            if move:
                ec = move_z([seed, TAGS["move_common"], c, s], FP[config])
                eo = move_z([seed, TAGS["move_own"], c, i, s], FP[config])
                zc, zo = move_mix(ec, config, list(common_sd)), move_mix(eo, config, f["keys"])
                moved = {}
                for k, v in fp.items():
                    v = (v + common_sd[k] * zc[k] if k in common_sd else v) + own_sd[k] * zo[k]
                    moved[k] = v % (2 * math.pi) if k == "leak_angle_rad" else v
                cell.update(fp=moved, move=dict(e_common=ec, e_own=eo, z_common=zc, z_own=zo))
            cells.append(cell)
    return dict(config=config, radios=radios, radio_fp=fps, cells=cells, move=move,
                move_sd=dict(own=own_sd, common=common_sd))


def cell_profile(template: tuple[dict, dict], config: str, cell: dict, noiseless: bool = False,
                 pa_mod: bool = True, capture_runs: bool = False) -> tuple[dict, dict]:
    """The generator's (profile, variation spec) of one cell: the template with every per-radio field replaced by the
    cell's value or the fleet median. noiseless (round-trip twin): no noise, no phase noise, no run spread.
    pa_mod False: the gain-89 modulation off (it moves a fitted cubic run to run). capture_runs: the leak start angle's
    run spread is the measured radios' median (data/leak_phase.json) where the table has the config."""
    prof, var = copy.deepcopy(template[0]), copy.deepcopy(template[1])
    v, tab = fleet(config)["values"], nuisance_table(config)
    fp, nu = cell["fp"], cell["nuisance"]
    prof.update(radio=cell["radio"], leak_source="synthetic (examples/multi_session_bursts.py)",
                clock_offset_ppm=v["clock_offset_ppm"], clock_mismatch_ppm=v["clock_offset_ppm"],
                pa_cubic_gain=v["pa_cubic_gain"], pn_mask=[list(x) for x in v["pn_mask"]],
                pn_slope_db_dec=v["pn_slope_db_dec"], pn_radial_pct_fitted=v["pn_radial_pct_fitted"],
                pn_tangential_deg=v["pn_tangential_deg"],
                isi_taps=dict(lags=list(prof["isi_taps"]["lags"]), c=[list(x) for x in prof["isi_base"]]))
    if "pa_b_quintic_shift" in v:
        prof["pa_b_quintic_shift"] = list(v["pa_b_quintic_shift"])
    for k in ("isi_taps_fitted", "settling_fitted", "pn_curve_fitted"):
        prof.pop(k, None)
    var["clock_mismatch_ppm"] = {"kind": "derived", "sd": v["clock_mismatch_sd"]}
    if F1[config]:
        prof.update(pa_b_re=fp["pa_b_re"], pa_b_im=fp["pa_b_im"])
        var["pa_b_re"], var["pa_b_im"] = {"kind": "fixed"}, {"kind": "fixed"}
    if "pa_b5_re" in fp:
        prof.update(pa_b5_re=fp["pa_b5_re"], pa_b5_im=fp["pa_b5_im"])
    if "s5_re" in fp:
        prof["iq_path_cubic"] = {**prof["iq_path_cubic"], "s5": [fp["s5_re"], fp["s5_im"]],
                                 "s5_env": [fp["s5_env_re"], fp["s5_env_im"]], "pair": "synthetic"}
    la = leak_angle_fleet(config) if capture_runs else None
    prof["leak_phase_rad"] = fp["leak_angle_rad"]
    var["leak_phase_rad"] = {"kind": "gauss_u", "sd": LEAK_ANGLE_RUN_SD if la is None else la["run_sd_rad"],
                             "wrap": True}
    prof["pn_level_db"] = fp["pn_1k_db"] - v["pn_1k_db"]
    var["pn_level_db"] = {"kind": "fixed"}
    if "image" in cell:                                    # _radio_job sets each run's
        set_run_image(prof, complex(*cell["image"]))
    else:
        prof["iq_amp_db"], prof["iq_phase_deg"] = cell["iq"]["iq_amp_db"], cell["iq"]["iq_phase_deg"]
    var["iq_amp_db"], var["iq_phase_deg"] = {"kind": "fixed"}, {"kind": "fixed"}
    prof["isi_shift_khz"] = nu["isi_shift_khz"]
    var["isi_shift_khz"] = {"kind": "gauss", "mu": nu["isi_shift_khz"], "sd": tab["isi_shift_khz"][3]}
    prof["rx_dc_frac"] = 10 ** nu["dc_log10"]
    var["rx_dc_frac"] = {"kind": "fixed"}
    # leak level and noise at the cell's values; _radio_job sets each run's from run_levels. The generator's draws of
    # both keep sd 0, so each still takes its word of the run stream (var keeps its key order)
    set_run_levels(prof, var, fp["leak_dbc"], nu["noise_snr_db"])
    lv = nu["transient_deg"]
    prof["transient_level_deg"] = lv
    prof["settling"] = [[lv * a, lv * b] for a, b in prof["transient_shape"]]
    var["transient_level_deg"] = {"kind": "gauss", "mu": lv, "sd": tab["transient_deg"][3], "lo": 0.0}
    sp = template[0]["rx_spur"]
    prof["rx_spur"] = {"amps_rad": [a * nu["spur_scale"] for a in sp["amps_rad"]],
                       "phases_rad": [ph + nu["spur_phase_rad"] for ph in sp["phases_rad"]]}
    prof["ref_ppm"] = 0.0                                  # the carrier offset: per run, the same law for every radio
    var["ref_ppm"] = {"kind": "uniform", "lo": -CFO_PPM, "hi": CFO_PPM}
    if not pa_mod:
        prof["pa_mod_enabled"] = False
    if noiseless:
        prof["snr_db"] = 300.0
        prof["pn_level_db"] = -300.0
        for k in ("snr_db", "lo_leak_dbc", "leak_phase_rad", "isi_shift_khz", "transient_level_deg", "pn_level_db"):
            var[k] = {"kind": "fixed"}
    return prof, var


def noise_retain(prof: dict) -> float:
    """The sum(h^2) synth_run scales the noise by (its rule: the literal 0.8734 of RX_FIR, the filter's own sum for
    rx_fir 'flat-passband' or 'tail', and RX_FIR_TAIL's for rx_noise_fir 'tail'). The chain here uses rx_fir 'tail'."""
    r = 0.8734
    if prof.get("rx_fir") == "flat-passband":
        r = float(np.sum(sd._setting("RX_FIR_FLAT") ** 2))
    elif prof.get("rx_fir") == "tail":
        r = float(np.sum(sd._setting("RX_FIR_TAIL") ** 2))
    if prof.get("rx_noise_fir") == "tail":
        r = float(np.sum(sd._setting("RX_FIR_TAIL") ** 2))
    return r


def tail_snr_db(noise_snr_db: float, leak_dbc: float, dc: float, retain: float) -> float:
    """The generator's snr_db for a noise of noise_snr_db against the data and a leak of leak_dbc: its snr_db is the
    whole null tail (noise, leak, receiver DC) and the noise is what remains of tot = 10^(-snr_db / 10) / retain after
    the leak and dc^2, so this gives a noise of exactly 10^(-noise_snr_db / 10) after the receive filter."""
    return -10 * math.log10(10 ** (-noise_snr_db / 10) + retain * (10 ** (leak_dbc / 10) + dc * dc))


def set_run_levels(prof: dict, var: dict, leak_dbc: float, noise_snr_db: float) -> None:
    """One run's leak level and noise into the profile, as zero-sd draws (each takes its word of the run stream)."""
    prof["lo_leak_dbc"] = leak_dbc
    var["lo_leak_dbc"] = {"kind": "gauss", "sd": 0.0}
    prof["snr_db"] = tail_snr_db(noise_snr_db, leak_dbc, prof.get("rx_dc_frac", 0.0), noise_retain(prof))
    var["snr_db"] = {"kind": "gauss", "mu": prof["snr_db"], "sd": 0.0}


def _pa_coeffs(prof: dict) -> tuple[complex, complex]:
    """(b, b5) of the profile's PA, 0 where it is not the cubic."""
    if prof.get("pa_kind") != "cubic":
        return 0j, 0j
    return (complex(prof.get("pa_b_re", 0.0), prof.get("pa_b_im", 0.0)),
            complex(prof.get("pa_b5_re", 0.0), prof.get("pa_b5_im", 0.0)))


def image_response(b: complex, b5: complex) -> tuple[complex, complex, complex]:
    """(P, Q, alpha0) of synth_dataset._iq_inverse on the first reference burst t (unit data rms): through the PA
    w + b|w|^2 w + b5|w|^4 w, an image rho at the modulator leaves P rho + Q conj(rho) on conj(t) in a fit that has its
    own columns for the PA's terms in t, and alpha0 on t in a fit on t alone."""
    w = _reference_bursts()[0][DS:DE]
    w = w / np.sqrt(np.mean(np.abs(w) ** 2))
    a2 = np.abs(w) ** 2
    return (complex(np.mean(a2 * (1 + 2 * b * a2 + 3 * b5 * a2 ** 2))), complex(np.mean(w ** 4 * (b + 2 * b5 * a2))),
            complex(np.mean(a2 * (1 + b * a2 + b5 * a2 ** 2))))


def iq_pair(rho: complex) -> tuple[float, float]:
    """(iq_amp_db, iq_phase_deg) whose image ratio nu / mu in the chain (synth_dataset._iq_mu_nu, the amplitude negated
    by IQ_SIGN) is rho: with w = 10^(a/20) e^(j phase), nu / mu = (1 - conj(w)) / (1 + w), so w = (1 - 2 conj(rho) +
    |rho|^2) / (1 - |rho|^2)."""
    m = abs(rho) ** 2
    w = (1 - 2 * rho.conjugate() + m) / (1 - m)
    return sd.IQ_SIGN * 20 * math.log10(abs(w)), math.degrees(math.atan2(w.imag, w.real))


def set_run_image(prof: dict, z: complex) -> None:
    """Set the profile's IQ pair so the image at the modulator is rho = z / P (the module docstring), P of the
    profile's own PA: the pair holds (P rho + Q conj(rho)) / conj(alpha0), which the generator's inverse IQ calibration
    turns back into rho."""
    p, q, a0 = image_response(*_pa_coeffs(prof))
    rho = z / p
    prof["iq_amp_db"], prof["iq_phase_deg"] = iq_pair((p * rho + q * rho.conjugate()) / a0.conjugate())


def run_levels(seed: int, config: str, i: int, cell: dict, runs: int) -> list[tuple[float, float]]:
    """(leak dBc, noise SNR dB) of each run of a cell, in run order: the cell's values plus N(0, 1.5 dB) and the
    noise's run sd, from the cell's level stream (tag 7209)."""
    g = np.random.default_rng([seed, TAGS["level"], config_number(config), i, cell["session"]])
    sd_noise = nuisance_table(config)["noise_snr_db"][3]
    out = []
    for _ in range(runs):
        z_leak, z_noise = g.standard_normal(2)
        out.append((cell["fp"]["leak_dbc"] + LEAK_DB_RUN_SD * float(z_leak),
                    cell["nuisance"]["noise_snr_db"] + sd_noise * float(z_noise)))
    return out


# ---------------------------------------------------------------- generation

def starts_fast(rx: np.ndarray, template: np.ndarray, burst_len: int, f0: float = 0.0) -> np.ndarray:
    """--capture-runs: rx_spur._starts on a whole capture, faster. The same rule (peaks of |correlation with the
    template| at half the largest or more, at least 0.8 burst apart, the burst inside rx), the correlation in
    complex64 by scipy.signal.oaconvolve, and the carrier offset f0 taken off the template in place of the capture
    (|sum_k rx[n+k] e^(-j w (n+k)) conj(t[k])| = |sum_k rx[n+k] conj(t[k] e^(j w k))|)."""
    t = np.asarray(template, np.complex128) * np.exp(2j * np.pi * f0 * np.arange(len(template)) / sd.FS)
    h = np.conj(t[::-1]).astype(np.complex64)
    c = np.abs(scipy.signal.oaconvolve(np.asarray(rx, np.complex64), h, mode="full")[len(t) - 1:len(t) - 1 + len(rx)])
    st, _ = scipy.signal.find_peaks(c, height=c.max() * 0.5, distance=int(0.8 * burst_len))
    return st[st + burst_len <= len(rx)]


def clock_line(det: dict[int, int], spacing: int):
    """--capture-runs: where slot k's burst starts, round(k spacing + c + e k), from detected starts {slot: start}. c, e:
    least squares (math.fsum, so no BLAS) of each start's offset from k spacing on k, refitted without the start
    farthest off the line while one is more than GAP_TOL off. Over a 762-burst capture the sampling clock's offset (up
    to about 3 ppm here) moves the starts by up to about 15 samples along this line, with c a fraction of a sample; a
    fitted |c| above GAP_TOL is every start of the run moved (the x^4 carrier estimate locked on another line), and
    the line is then taken through 0."""
    pts = [(k, s - k * spacing) for k, s in sorted(det.items())]

    def fit(p):
        mk, mr = math.fsum(k for k, _ in p) / len(p), math.fsum(r for _, r in p) / len(p)
        sxx = math.fsum((k - mk) ** 2 for k, _ in p)
        e = math.fsum((k - mk) * (r - mr) for k, r in p) / sxx if sxx > 0 else 0.0
        return mr - e * mk, e
    c = e = 0.0
    while len(pts) >= 2:
        c, e = fit(pts)
        off = [abs(r - c - e * k) for k, r in pts]
        if max(off) <= GAP_TOL:
            break
        del pts[off.index(max(off))]
    if abs(c) > GAP_TOL:
        c = 0.0
    return lambda k: int(round(k * spacing + c + e * k))


def cut(rx: np.ndarray, tx: np.ndarray, n: int, keep: Sequence[int] | None = None) -> tuple[np.ndarray, list[int],
                                                                                         dict]:
    """n consecutive bursts of one run from the first detected slot, or of those the bursts at the places in keep:
    (bursts complex64 at unit data rms, their slots, counts over the bursts returned). Starts by correlation with the
    preamble after an x^4 carrier estimate; a start more than GAP_TOL samples off its slot (k x spacing; with keep, the
    run's clock_line), or a slot with no start, is cut at the slot's place."""
    S = sd.BURST_SPACING
    pre = np.asarray(tx, np.complex128)[:DS]
    if keep is None:
        rx = np.asarray(rx, np.complex128)
        st = rx_spur._starts(rx, pre, L)
        if len(st):
            f0 = float(np.median([rx_spur._x4_cfo(rx[s + DS:s + DE], sd.FS) for s in st[::max(1, len(st) // 20)]]))
            st = rx_spur._starts(rx * np.exp(-2j * np.pi * f0 * np.arange(len(rx)) / sd.FS), pre, L)
    else:                                   # a whole capture: the same rule, faster (starts_fast)
        st = starts_fast(rx, pre, L)
        if len(st):
            f0 = float(np.median([rx_spur._x4_cfo(np.asarray(rx[s + DS:s + DE], np.complex128), sd.FS)
                                  for s in st[::max(1, len(st) // 20)]]))
            st = starts_fast(rx, pre, L, f0)
    det: dict[int, int] = {}
    for s0 in st:
        det.setdefault(int(np.rint(s0 / S)), int(s0))
    n_slots = len(rx) // S
    g0 = min(min(det), n_slots - n) if det else 1
    if keep is not None:        # a capture: capture burst k is slot 1 + k (slot 0, at sample 0, never; slot 1 missed:
        g0 = 1                  # filled at its place)
    slots = list(range(g0, g0 + n))
    at = (lambda k: k * S) if keep is None else clock_line(det, S)
    if keep is not None:
        slots = [slots[q] for q in keep]
    starts, at_slot, worst, recut, filled = [], [], 0, 0, 0
    for k in slots:
        if k in det and abs(det[k] - at(k)) <= GAP_TOL:
            starts.append(det[k])
            worst = max(worst, abs(det[k] - at(k)))
        else:
            recut, filled = recut + (k in det), filled + (k not in det)
            if k in det:
                worst = max(worst, abs(det[k] - at(k)))
            starts.append(at(k))
            at_slot.append(len(starts) - 1)
    b = np.stack([rx[s:s + L] for s in starts]).astype(np.complex128, copy=False)
    b /= np.sqrt(np.mean(np.abs(b[:, DS:DE]) ** 2, axis=1, keepdims=True))
    b = b.astype(np.complex64)
    for j in at_slot:                                       # as the measured sets' re-cut scales a burst
        seg = np.asarray(rx[starts[j]:starts[j] + L], np.complex128)
        b[j] = (seg / np.sqrt(np.mean(np.abs(seg[DS:DE]) ** 2))).astype(np.complex64)
    return b, slots, dict(n_detected=int(len(st)), recut_bursts=int(recut), filled_bursts=int(filled),
                          detected_offset_samples=int(worst))


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(p: Path, obj) -> None:
    p.write_bytes(json.dumps(obj, indent=1, sort_keys=True).encode())     # LF on every system


def _radio_job(a: tuple) -> dict:
    """Generate one radio's cells and write its files under .part names, then rename them and write done.json."""
    out, name, i, config, cells, template, seed, runs, bursts, noiseless, pa_mod, capture_runs = a
    out, c = Path(out), config_number(config)
    keep = kept_bursts(bursts) if capture_runs else None
    rx_buf = np.empty((RUN_LEN + 2) * sd.BURST_SPACING, np.complex64) if capture_runs else None
    n = len(cells) * runs * bursts
    files = {k: out / f"{name}_{k}" for k in ("x.npy", "run.npy", "session.npy", "tx.npy", "txrun.npy", "truth.json")}
    part = {k: p.with_name(p.name + ".part") for k, p in files.items()}
    x = np.lib.format.open_memmap(part["x.npy"], mode="w+", dtype=np.complex64, shape=(n, L))
    run_lab, ses_lab = np.empty(n, np.int32), np.empty(n, np.int16)
    txs, txrun = np.empty((len(cells) * runs, L), np.complex64), np.empty(len(cells) * runs, np.int32)
    truth, k = [], 0
    for cell in cells:
        prof, var = cell_profile(template, config, cell, noiseless, pa_mod, capture_runs)
        s = cell["session"]
        rng = np.random.default_rng([seed, TAGS["run"], c, i, s])
        pos = np.random.default_rng([seed, TAGS["pos"], c, i, s])
        state: dict = {}
        levels = run_levels(seed, config, i, cell, runs)
        image = complex(*cell["image"]) if "image" in cell else None            # None: --no-measured-image
        images = [] if image is None else run_images(seed, config, i, s, image, runs)
        for j in range(1, runs + 1):
            # capture_runs: the whole capture from its first burst (+2: slot 0 at sample 0, which the detector cannot
            # see, and one spare), its kept bursts spread over it; else bursts consecutive from a drawn start burst
            j0 = 0 if capture_runs else int(pos.integers(0, RUN_LEN - bursts))
            n_gen = RUN_LEN + 2 if capture_runs else bursts + 2
            leak, noise = levels[j - 1]
            if not noiseless:
                set_run_levels(prof, var, leak, noise)
                if image is not None:
                    set_run_image(prof, images[j - 1])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                if capture_runs:        # the whole capture at once (fast_run.py); the cut copies what it keeps
                    tx, rx, p = fast_run.synth_run_fast(prof, var, rng, state, n_gen, rx_out=rx_buf)
                else:
                    tx, rx, p = sd.synth_run(prof, var, rng, state, n_gen, first_burst=j0)
            fallback = False
            for w in caught:
                if "inverse IQ calibration" in str(w.message):
                    fallback = True
                else:
                    print(f"  {name} session {s} run {j}: {w.category.__name__}: {w.message}", flush=True)
            b, slots, counts = cut(rx, tx, RUN_LEN, keep) if capture_runs else cut(rx, tx, bursts)
            run = (s - 1) * runs + j
            extra: dict = {"kept": keep} if capture_runs else {}
            if image is not None:
                z = image if noiseless else images[j - 1]
                extra.update(image_radio=[image.real, image.imag], image_run=[z.real, z.imag])
            x[k:k + bursts] = b
            run_lab[k:k + bursts], ses_lab[k:k + bursts] = run, s
            txs[len(truth)], txrun[len(truth)] = np.asarray(tx[:L], np.complex64), run
            truth.append(dict(run=run, session=s, j=j, first_burst=j0, first_slot=slots[0], **counts,
                              iq_inverse_fallback=fallback, noise_snr_db=None if noiseless else noise,
                              **extra, **sd.truth_fields(p, slots)))
            k += bursts
    x.flush()
    del x
    for key, arr in (("run.npy", run_lab), ("session.npy", ses_lab), ("tx.npy", txs), ("txrun.npy", txrun)):
        with open(part[key], "wb") as fh:
            np.save(fh, arr)
    part["truth.json"].write_bytes(json.dumps(truth).encode())
    md5 = {}
    for key, p in files.items():
        part[key].replace(p)
        md5[p.name] = _md5(p)
    summary = dict(radio=name, bursts=n, md5=md5,
                   off_slot_runs=[t["run"] for t in truth if t["first_slot"] != 1],
                   recut_runs=[t["run"] for t in truth if t["recut_bursts"]],
                   filled_runs=[t["run"] for t in truth if t["filled_bursts"]],
                   iq_inverse_fallback_runs=[t["run"] for t in truth if t["iq_inverse_fallback"]])
    done = out / f"{name}.done.json"
    tmp = done.with_name(done.name + ".part")
    _write_json(tmp, summary)
    tmp.replace(done)
    return summary


# ---------------------------------------------------------------- the set

def provenance() -> dict:
    data = sd._setting("DATA")
    return dict(data_files_md5={p.name: _md5(p) for p in sorted(data.iterdir()) if p.is_file()},
                md5={"multi_session_bursts.py": _md5(Path(__file__)), "synth_dataset.py": _md5(Path(sd.__file__)),
                     "rx_spur.py": _md5(Path(rx_spur.__file__))},
                numpy=np.__version__, scipy=scipy.__version__)


def plan_of(config: str, n_radios: int, n_sessions: int, runs: int, bursts: int, seed: int, move: bool,
            noiseless: bool, pa_mod: bool, template: str | None, capture_runs: bool = False,
            measured_image: bool = True) -> dict:
    f = fleet(config)
    plan = dict(config=config, radios=n_radios, sessions=n_sessions, runs=runs, bursts=bursts, seed=seed,
                move=move, noiseless=noiseless, pa_mod=pa_mod, template=template or f["radios"][0],
                fleet=dict(values=f["values"], keys=f["keys"], stats=f["stats"], corr=f["corr"],
                           fleet_sd=f["fleet_sd"]),
                ties=ties(config), nuisance=nuisance_table(config), provenance=provenance())
    if capture_runs:                        # only when on, so a set without it keeps its bytes
        plan.update(capture_runs=True, kept_bursts=kept_bursts(bursts), leak_angle_fleet=leak_angle_fleet(config))
        plan["provenance"]["md5"]["fast_run.py"] = _md5(Path(fast_run.__file__))
    if measured_image:
        plan.update(measured_image=True, image_fleet=image_fleet())
    return plan


N_REF = 128


@functools.lru_cache(maxsize=1)
def _reference_bursts() -> tuple[np.ndarray, ...]:
    """N_REF shaped bursts with random data from a fixed stream (the same for every seed), as synth_run shapes them
    before the IQ block."""
    g = np.random.default_rng([0, 7200, 999])
    out = []
    for _ in range(N_REF):
        grid = np.concatenate([sd.PREAMBLE, sd.IDEAL[g.integers(0, 4, sd.N_DATA)], np.zeros(sd.N_TAIL, complex)])
        out.append(scipy.signal.upfirdn(sd.SRRC, grid, up=sd.SPS)[sd.MF_DELAY:sd.MF_DELAY + sd.BURST_LEN])
    return tuple(out)


def iq_fallback_risk(prof: dict) -> bool:
    """True when the generator's inverse IQ calibration (synth_dataset._iq_inverse) gives up on any of the N_REF
    reference bursts for this profile's PA, so its runs would apply the stored image as given."""
    b, b5 = _pa_coeffs(prof)
    if b == 0 and b5 == 0:
        return False
    return any(sd._iq_inverse(0.01, x, b, b5) is None for x in _reference_bursts())


def fallback_cells(config: str, d: dict) -> dict[str, list[int]]:
    """{radio: its sessions whose PA is at risk of the inverse IQ fallback} for a design."""
    tpl = _fleet_profiles(config)[1][0]
    out: dict[str, list[int]] = {}
    for c in d["cells"]:
        if iq_fallback_risk(cell_profile(tpl, config, c)[0]):
            out.setdefault(c["radio"], []).append(c["session"])
    return out


def _free_bytes(path: Path) -> int:
    p = path
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def radio_bytes(n_sessions: int, runs: int, bursts: int) -> int:
    return n_sessions * runs * (bursts * BYTES_PER_BURST + TRUTH_BYTES + L * 8 + 4)


def report(config: str, n_radios: int, n_sessions: int, runs: int, bursts: int, out: Path | None,
           seed: int = 0, capture_runs: bool = False, measured_image: bool = True) -> None:
    f, tie, tab = fleet(config), ties(config), nuisance_table(config)
    n = n_radios * n_sessions * runs * bursts
    per = radio_bytes(n_sessions, runs, bursts)
    print(f"{config}: {n_radios} radios x {n_sessions} sessions x {runs} runs x {bursts} bursts = {n:,} bursts, "
          f"{per / 1e9:.2f} GB per radio, {n_radios * per / 1e9:.1f} GB")
    print(f"  fingerprints, fleet mean / sd / measured extremes ({len(f['radios'])} radios):")
    for k, s in f["stats"].items():
        print(f"    {k:>10} {s['mean']:+.5g} / {s['sd']:.4g} / {s['min']:+.5g} .. {s['max']:+.5g}")
    strong = [f"{a}-{b} {f['corr'][i][j]:+.2f}" for i, a in enumerate(f["keys"]) for j, b in enumerate(f["keys"])
              if j > i and abs(f["corr"][i][j]) >= 0.5]
    print(f"  correlation, pairs at |r| 0.5 or more: {'; '.join(strong) or 'none'} (set.json holds the whole matrix)")
    for k, t in tie.items():
        print(f"  tie {k} with {t['anchor']}: Pearson {t['pearson']:.3f} (Spearman {t['spearman']:.3f}) over "
              f"{t['radios']} radios")
    if capture_runs:
        k = kept_bursts(bursts)
        la = leak_angle_fleet(config)
        print(f"  --capture-runs: each run is a capture of {RUN_LEN} bursts, {RUN_LEN + 2} generated, {len(k)} kept "
              f"at {k[:4]}{' ..' if len(k) > 4 else ''} (a run takes about 1 s on one core); leak start angle " + (
                  "uniform on the circle, as without it: data/leak_phase.json has no entry at this config" if la is None
                  else f"the measured fleet's, circular mean {math.degrees(la['mean_rad']):+.0f} deg, sd "
                       f"{math.degrees(la['sd_rad']):.0f} deg, run sd {math.degrees(la['run_sd_rad']):.0f} deg "
                       f"({la['radios']} radios)"))
    if measured_image:
        m = image_fleet()
        a = 2 * CONFIGS.index(config)
        print(f"  IQ image per radio from {m['radios']} measured radios, mean "
              f"{m['mean'][a]:+.3f}{m['mean'][a + 1]:+.3f}j, sd {math.sqrt(m['cov'][a][a]):.3f} and "
              f"{math.sqrt(m['cov'][a + 1][a + 1]):.3f}, run spread {m['run_sd'][config]:.3f} (1e-3 of the data); angle "
              "uniform per run")
    else:
        print("  --no-measured-image: IQ imbalance per radio and session, " + ", ".join(
            f"{k} {a:+g} .. {b:+g}" for k, (a, b) in IQ_RANGES.items()))
    risk = fallback_cells(config, design(config, n_radios, n_sessions, seed, capture_runs=capture_runs))
    print(f"  inverse IQ calibration: {len(risk)} of {n_radios} radios at risk of the fallback "
          f"({sum(len(v) for v in risk.values())} radio-sessions)")
    print("  nuisance centre / session / own / run: " + "; ".join(
        f"{k} {c:.4g} / {a:.4g} / {b:.4g} / {'-' if r is None else f'{r:.4g}'}" for k, (c, a, b, r) in tab.items()))
    print("  fleet values: " + ", ".join(f"{k} {v:.5g}" for k, v in f["values"].items() if isinstance(v, float)))
    if out is not None:
        print(f"  free at {out}: {_free_bytes(out) / 1e9:.1f} GB")


def build(config: str, out: str | Path, n_radios: int, n_sessions: int, runs: int, bursts: int, seed: int = 0,
          workers: int = 4, move: bool = True, noiseless: bool = False, pa_mod: bool = True,
          template: str | None = None, stop_after: int | None = None, capture_runs: bool = False,
          measured_image: bool = True) -> Path:
    """Write the set into out and return out. capture_runs: --capture-runs, measured_image False:
    --no-measured-image (the module docstring). move, noiseless,
    pa_mod, template and stop_after are for the tests (movement off, the round-trip twin, the gain-89 modulation off,
    another measured radio as the template, a build stopped after that many radios)."""
    out = Path(out)
    if (out / "set.json").exists():
        raise SystemExit(f"{out} already holds a finished set (set.json); choose another --out")
    f = fleet(config)
    template = template or f["radios"][0]
    if template not in f["radios"]:
        raise SystemExit(f"template {template} is not a measured radio at {config}")
    plan = json.loads(json.dumps(plan_of(config, n_radios, n_sessions, runs, bursts, seed, move, noiseless, pa_mod,
                                         template, capture_runs, measured_image)))
    d = design(config, n_radios, n_sessions, seed, move, capture_runs, measured_image)
    if (out / "plan.json").exists():
        old = json.loads((out / "plan.json").read_text())
        if old != plan:
            diff = sorted(k for k in set(old) | set(plan) if old.get(k) != plan.get(k))
            raise SystemExit(f"{out} holds a stopped build of another plan (differs in: {', '.join(diff)}); "
                             "rerun its own command or choose another --out")
        print(f"continuing the build in {out}")
    elif out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose an empty or new folder")
    todo = [r for r in d["radios"] if not (out / f"{r}.done.json").exists()]
    need = len(todo) * radio_bytes(n_sessions, runs, bursts)
    free = _free_bytes(out)
    if need > free:
        raise SystemExit(f"the set needs about {need / 1e9:.1f} GB and {out} has {free / 1e9:.1f} GB free")
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "plan.json").exists():
        _write_json(out / "plan.json", plan)
    for r in todo:                                          # what a stopped worker left
        for p in out.glob(f"{r}_*"):
            p.unlink()
        for p in out.glob(f"{r}.done.json.part"):
            p.unlink()
    tpl = dict(zip(f["radios"], _fleet_profiles(config)[1]))[template]
    by_radio = {r: [c for c in d["cells"] if c["radio"] == r] for r in d["radios"]}
    jobs = [(str(out), r, d["radios"].index(r), config, by_radio[r], tpl, seed, runs, bursts, noiseless, pa_mod,
             capture_runs) for r in todo][:stop_after]
    done_now = 0
    if jobs:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            for fu in as_completed([pool.submit(_radio_job, j) for j in jobs]):
                s = fu.result()
                done_now += 1
                print(f"  {s['radio']}: {s['bursts']:,} bursts ({len(d['radios']) - len(todo) + done_now} of "
                      f"{len(d['radios'])} radios)", flush=True)
    if stop_after is not None:
        raise RuntimeError(f"stopped after {done_now} radios (stop_after)")
    summaries = {r: json.loads((out / f"{r}.done.json").read_text()) for r in d["radios"]}
    _write_json(out / "set.json", dict(
        plan, radio_names=d["radios"], radio_fp=d["radio_fp"], cells=d["cells"], move_sd=d["move_sd"],
        iq_fallback_risk_sessions=fallback_cells(config, d), files_md5={k: v for r in d["radios"] for k, v in summaries[r]["md5"].items()},
        **{key: {r: summaries[r][key] for r in d["radios"] if summaries[r][key]}
           for key in ("off_slot_runs", "recut_runs", "filled_runs", "iq_inverse_fallback_runs")}))
    print(f"labels, draws and md5 -> {out / 'set.json'}")
    return out


def load(out: str | Path, radios: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                         np.ndarray]:
    """x (N, 6500) complex64, y (N,) radio index in set.json's order, session (N,), run (N,), for the given radios
    (default all; the full set does not fit in memory, so load a few radios at a time or memory-map the files)."""
    names = json.loads((Path(out) / "set.json").read_text())["radio_names"]
    xs, ys, ss, rs = [], [], [], []
    for r in radios or names:
        xs.append(np.load(Path(out) / f"{r}_x.npy"))
        ys.append(np.full(len(xs[-1]), names.index(r), np.int64))
        ss.append(np.load(Path(out) / f"{r}_session.npy"))
        rs.append(np.load(Path(out) / f"{r}_run.npy"))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ss), np.concatenate(rs)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 epilog="The chain, the carrier offset (hidden per run), the movement and the ties are "
                                        "fixed; the module docstring says what each is.")
    ap.add_argument("--config", choices=CONFIGS, default="89_433", help="gain_band (default 89_433)")
    ap.add_argument("--radios", type=int, help=f"synthetic radios (default {DEFAULTS['radios']})")
    ap.add_argument("--sessions", type=int, help=f"sessions per radio (default {DEFAULTS['sessions']})")
    ap.add_argument("--runs", type=int, help=f"runs per radio and session (default {DEFAULTS['runs']})")
    ap.add_argument("--bursts", type=int, help=f"bursts per run (default {DEFAULTS['bursts']})")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="output folder, empty or new (a stopped build's folder to continue it)")
    ap.add_argument("--workers", type=int, default=4, help="processes, one radio each (default 4)")
    ap.add_argument("--tiny", action="store_true",
                    help="sizes " + ", ".join(f"{k} {v}" for k, v in TINY.items()) + ": seconds")
    ap.add_argument("--capture-runs", action="store_true",
                    help=f"each run a whole capture of {RUN_LEN} bursts with its bursts kept spread over it, as the "
                         "measured sets keep them, and the leak start angle from the measured radios at 433 MHz "
                         "(the docstring); a run takes about 1 s on one core")
    ap.add_argument("--no-measured-image", dest="measured_image", action="store_false",
                    help="the IQ imbalance of before 2026-12-14, a range redrawn per session (about -45 dB), in place "
                         "of one image per radio at the size measured on the radios")
    ap.add_argument("--dry-run", action="store_true", help="print sizes, the fingerprint statistics and ties, the "
                                                           "radios at risk of the inverse IQ fallback, fleet values "
                                                           "and free space; write nothing")
    a = ap.parse_args(argv)
    given = {k: getattr(a, k) for k in DEFAULTS if getattr(a, k) is not None}
    if a.tiny and given:
        raise SystemExit("--tiny sets the sizes; give --tiny or " + ", ".join(f"--{k}" for k in given) + ", not both")
    z = dict(TINY if a.tiny else DEFAULTS, **given)
    if min(z["radios"], z["sessions"], z["runs"], z["bursts"]) < 1:
        raise SystemExit("--radios, --sessions, --runs and --bursts must each be at least 1")
    if z["bursts"] > RUN_LEN - 2:
        raise SystemExit(f"--bursts {z['bursts']}: at most {RUN_LEN - 2} (a real capture holds about {RUN_LEN})")
    if a.workers < 1:
        raise SystemExit("--workers must be at least 1")
    out = Path(a.out) if a.out else None
    report(a.config, z["radios"], z["sessions"], z["runs"], z["bursts"], out, a.seed, a.capture_runs,
           a.measured_image)
    if a.dry_run:
        print("--dry-run: nothing written.")
        return
    if out is None:
        raise SystemExit("--out is needed")
    build(a.config, out, z["radios"], z["sessions"], z["runs"], z["bursts"], a.seed, a.workers,
          capture_runs=a.capture_runs, measured_image=a.measured_image)


if __name__ == "__main__":
    main()
