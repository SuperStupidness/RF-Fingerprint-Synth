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

Fingerprints, per config:
  PA          89_433: the cubic (Re b, Im b), the quintic and the I/Q-path pair; 89_915 and 77_433: the cubic;
              77_915: none (the measured radios have no PA term there)
  leak        level, dBc, with a run spread of 1.5 dB; start angle, uniform on the circle, with a run spread of 20 deg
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
the four configs of a session. The IQ imbalance is drawn per radio and session from the fleet's per-run range at 89_433.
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

Draws: numpy default_rng with keys [seed, tag, ...]; c = the config's place in CONFIGS counted from 1 (0 = every
config), i = the radio, s = the session.
  7201 [i]               fingerprint normals of all four configs (one radio across configs)
  7202 [s, 0], [s, c]    session parts: ISI shift (every config), the others of config c
  7203 [i, s, 0], [i, s, c]  the radio's own parts, the same split
  7204 [c, i, s]         IQ imbalance
  7205 [c, i, s]         the runs, in order (so the first n runs of a cell do not depend on --runs)
  7206 [c, i, s]         start bursts, in order
  7207 [c, i, s]         movement, the radio's own part
  7208 [c, s]            movement, the session's part
  7209 [c, i, s]         each run's leak level and noise SNR, in order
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
  <radio>_truth.json   per run: run, session, j, first_burst, first_slot, the cut's counts, noise_snr_db and the
                       generator's draws (carrier offset ref_ppm, leak level lo_leak_dbc and whole-tail snr_db among
                       them) for the kept bursts
  set.json             radios, sizes, every draw, the fleet values and fingerprint statistics, md5 of every file;
                       written last
  plan.json            what the build was asked for; a rerun of the same command continues a stopped build
A radio's files are written under .part names and renamed when complete; <radio>.done.json marks it done.

The same command on the same numpy and scipy versions writes the same bytes, whatever --workers.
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
            level=7209)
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


# ---------------------------------------------------------------- the measured fleet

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


def radio_fp(seed: int, i: int, config: str) -> dict[str, float]:
    """Radio i's fingerprints at config: mean + sd x score, the scores L e with the fleet's correlation, a tied part's
    score r x the anchor config's + sqrt(1 - r^2) x its own; the leak start angle uniform on the circle. The normals of
    all four configs come from one stream in a fixed order (LATENT), so a radio's draws at one config do not depend on
    which configs are built."""
    e = dict(zip(LATENT, np.random.default_rng([seed, TAGS["fp"], i]).standard_normal(len(LATENT)).tolist()))
    z = _scores(e, config)
    for k, t in ties(config).items():
        r = t["pearson"]
        z[k] = r * _scores(e, t["anchor"])[k] + math.sqrt(1 - r * r) * z[k]
    st = fleet(config)["stats"]
    return {k: (2 * math.pi * float(scipy.special.ndtr(e[(config, k)])) if k == "leak_angle_rad"
                else st[k]["mean"] + st[k]["sd"] * z[k]) for k in FP[config]}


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


def design(config: str, n_radios: int, n_sessions: int, seed: int, move: bool = True) -> dict:
    """Every draw of the set except the runs': per radio its fingerprints, per cell (radio, session) the session and
    own parts, the cell's nuisance values, IQ and the moved fingerprints."""
    c = config_number(config)
    f, tab = fleet(config), nuisance_table(config)
    own_sd, common_sd = move_sds(config)
    width = max(2, len(str(n_radios - 1)))
    radios = [f"R{i:0{width}d}" for i in range(n_radios)]
    fps, cells = {}, []
    for i, name in enumerate(radios):
        fp = fps[name] = radio_fp(seed, i, config)
        for s in range(1, n_sessions + 1):
            common, own = _parts(seed, "common", [s], config), _parts(seed, "own", [i, s], config)
            nu = {}
            for k, (centre, _, _, _) in tab.items():
                v = centre + common[k] + own[k]
                nu[k] = v % (2 * math.pi) if k == "spur_phase_rad" else v
            g = np.random.default_rng([seed, TAGS["iq"], c, i, s])
            iq = {k: float(g.uniform(*IQ_RANGES[k])) for k in IQ_RANGES}
            cell = dict(radio=name, session=s, fp=dict(fp), iq=iq, common=common, own=own, nuisance=nu)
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
                 pa_mod: bool = True) -> tuple[dict, dict]:
    """The generator's (profile, variation spec) of one cell: the template with every per-radio field replaced by the
    cell's value or the fleet median. noiseless (round-trip twin): no noise, no phase noise, no run spread.
    pa_mod False: the gain-89 modulation off (it moves a fitted cubic run to run)."""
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
    prof["leak_phase_rad"] = fp["leak_angle_rad"]
    var["leak_phase_rad"] = {"kind": "gauss_u", "sd": LEAK_ANGLE_RUN_SD, "wrap": True}
    prof["pn_level_db"] = fp["pn_1k_db"] - v["pn_1k_db"]
    var["pn_level_db"] = {"kind": "fixed"}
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

def cut(rx: np.ndarray, tx: np.ndarray, n: int) -> tuple[np.ndarray, list[int], dict]:
    """n consecutive bursts of one run from the first detected slot: (bursts (n, L) complex64 at unit data rms, their
    slots, counts). Starts by correlation with the preamble after an x^4 carrier estimate; a start more than GAP_TOL
    samples off its slot, or a slot with no start, is cut at the slot."""
    S = sd.BURST_SPACING
    rx = np.asarray(rx, np.complex128)
    pre = np.asarray(tx, np.complex128)[:DS]
    st = rx_spur._starts(rx, pre, L)
    if len(st):
        f0 = float(np.median([rx_spur._x4_cfo(rx[s + DS:s + DE], sd.FS) for s in st[::max(1, len(st) // 20)]]))
        st = rx_spur._starts(rx * np.exp(-2j * np.pi * f0 * np.arange(len(rx)) / sd.FS), pre, L)
    det: dict[int, int] = {}
    for s0 in st:
        det.setdefault(int(np.rint(s0 / S)), int(s0))
    n_slots = len(rx) // S
    g0 = min(min(det), n_slots - n) if det else 1
    slots = list(range(g0, g0 + n))
    starts, at_slot, worst, recut, filled = [], [], 0, 0, 0
    for k in slots:
        if k in det and abs(det[k] - k * S) <= GAP_TOL:
            starts.append(det[k])
            worst = max(worst, abs(det[k] - k * S))
        else:
            recut, filled = recut + (k in det), filled + (k not in det)
            if k in det:
                worst = max(worst, abs(det[k] - k * S))
            starts.append(k * S)
            at_slot.append(len(starts) - 1)
    b = np.stack([rx[s:s + L] for s in starts])
    b /= np.sqrt(np.mean(np.abs(b[:, DS:DE]) ** 2, axis=1, keepdims=True))
    b = b.astype(np.complex64)
    for j in at_slot:                                       # as the measured sets' re-cut scales a burst
        seg = rx[starts[j]:starts[j] + L]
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
    out, name, i, config, cells, template, seed, runs, bursts, noiseless, pa_mod = a
    out, c = Path(out), config_number(config)
    n = len(cells) * runs * bursts
    files = {k: out / f"{name}_{k}" for k in ("x.npy", "run.npy", "session.npy", "tx.npy", "txrun.npy", "truth.json")}
    part = {k: p.with_name(p.name + ".part") for k, p in files.items()}
    x = np.lib.format.open_memmap(part["x.npy"], mode="w+", dtype=np.complex64, shape=(n, L))
    run_lab, ses_lab = np.empty(n, np.int32), np.empty(n, np.int16)
    txs, txrun = np.empty((len(cells) * runs, L), np.complex64), np.empty(len(cells) * runs, np.int32)
    truth, k = [], 0
    for cell in cells:
        prof, var = cell_profile(template, config, cell, noiseless, pa_mod)
        s = cell["session"]
        rng = np.random.default_rng([seed, TAGS["run"], c, i, s])
        pos = np.random.default_rng([seed, TAGS["pos"], c, i, s])
        state: dict = {}
        levels = run_levels(seed, config, i, cell, runs)
        for j in range(1, runs + 1):
            j0 = int(pos.integers(0, RUN_LEN - bursts))
            leak, noise = levels[j - 1]
            if not noiseless:
                set_run_levels(prof, var, leak, noise)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                tx, rx, p = sd.synth_run(prof, var, rng, state, bursts + 2, first_burst=j0)
            fallback = False
            for w in caught:
                if "inverse IQ calibration" in str(w.message):
                    fallback = True
                else:
                    print(f"  {name} session {s} run {j}: {w.category.__name__}: {w.message}", flush=True)
            b, slots, counts = cut(rx, tx, bursts)
            run = (s - 1) * runs + j
            x[k:k + bursts] = b
            run_lab[k:k + bursts], ses_lab[k:k + bursts] = run, s
            txs[len(truth)], txrun[len(truth)] = np.asarray(tx[:L], np.complex64), run
            truth.append(dict(run=run, session=s, j=j, first_burst=j0, first_slot=slots[0], **counts,
                              iq_inverse_fallback=fallback, noise_snr_db=None if noiseless else noise,
                              **sd.truth_fields(p, slots)))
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
            noiseless: bool, pa_mod: bool, template: str | None) -> dict:
    f = fleet(config)
    return dict(config=config, radios=n_radios, sessions=n_sessions, runs=runs, bursts=bursts, seed=seed,
                move=move, noiseless=noiseless, pa_mod=pa_mod, template=template or f["radios"][0],
                fleet=dict(values=f["values"], keys=f["keys"], stats=f["stats"], corr=f["corr"],
                           fleet_sd=f["fleet_sd"]),
                ties=ties(config), nuisance=nuisance_table(config), provenance=provenance())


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
    b = complex(prof.get("pa_b_re", 0.0), prof.get("pa_b_im", 0.0))
    b5 = complex(prof.get("pa_b5_re", 0.0), prof.get("pa_b5_im", 0.0))
    if prof.get("pa_kind") != "cubic" or (b == 0 and b5 == 0):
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
           seed: int = 0) -> None:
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
    risk = fallback_cells(config, design(config, n_radios, n_sessions, seed))
    print(f"  inverse IQ calibration: {len(risk)} of {n_radios} radios at risk of the fallback "
          f"({sum(len(v) for v in risk.values())} radio-sessions)")
    print("  nuisance centre / session / own / run: " + "; ".join(
        f"{k} {c:.4g} / {a:.4g} / {b:.4g} / {'-' if r is None else f'{r:.4g}'}" for k, (c, a, b, r) in tab.items()))
    print("  fleet values: " + ", ".join(f"{k} {v:.5g}" for k, v in f["values"].items() if isinstance(v, float)))
    if out is not None:
        print(f"  free at {out}: {_free_bytes(out) / 1e9:.1f} GB")


def build(config: str, out: str | Path, n_radios: int, n_sessions: int, runs: int, bursts: int, seed: int = 0,
          workers: int = 4, move: bool = True, noiseless: bool = False, pa_mod: bool = True,
          template: str | None = None, stop_after: int | None = None) -> Path:
    """Write the set into out and return out. move, noiseless, pa_mod, template and stop_after are for the tests
    (movement off, the round-trip twin, the gain-89 modulation off, another measured radio as the template, a build
    stopped after that many radios)."""
    out = Path(out)
    if (out / "set.json").exists():
        raise SystemExit(f"{out} already holds a finished set (set.json); choose another --out")
    f = fleet(config)
    template = template or f["radios"][0]
    if template not in f["radios"]:
        raise SystemExit(f"template {template} is not a measured radio at {config}")
    plan = json.loads(json.dumps(plan_of(config, n_radios, n_sessions, runs, bursts, seed, move, noiseless, pa_mod,
                                         template)))
    d = design(config, n_radios, n_sessions, seed, move)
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
    jobs = [(str(out), r, d["radios"].index(r), config, by_radio[r], tpl, seed, runs, bursts, noiseless, pa_mod)
            for r in todo][:stop_after]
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
    report(a.config, z["radios"], z["sessions"], z["runs"], z["bursts"], out, a.seed)
    if a.dry_run:
        print("--dry-run: nothing written.")
        return
    if out is None:
        raise SystemExit("--out is needed")
    build(a.config, out, z["radios"], z["sessions"], z["runs"], z["bursts"], a.seed, a.workers)


if __name__ == "__main__":
    main()
