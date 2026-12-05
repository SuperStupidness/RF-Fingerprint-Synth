#!/usr/bin/env python3
"""Fit the phase-noise curves for synth_dataset.py --pn-sample-rate (data/pn_curves_fs.json).

The default generator draws each run's phase process at the symbol rate (1 MHz) from a curve that stops at
500 kHz (pn_curves.json) and takes it to the sample rate with np.interp. That interpolation keeps
sinc^4(f / 1 MHz) of the power: 0.86 / 0.67 / 0.44 / 0.25 at 100-200 / 200-300 / 300-400 / 400-500 kHz, and
puts images above 500 kHz. fit_pn_curve.py cannot see it: its in-burst target is read at the symbols, where
the interpolation is exact, and real phase noise above 500 kHz aliases into that target, so a curve that
stops at 500 kHz takes it up at its top end. --pn-sample-rate draws the process at the sample rate instead,
from a curve that reaches 2.5 MHz; this script fits that curve.

Three views of the real captures, all linear in the phase spectrum, so E[measurement] = M @ S exactly:
  path      fleet-common, burst-rate preamble phase (fit_pn_curve.py's operator; the preamble average is
            taken over the preamble's samples).
  in-burst  per radio, the tangential-minus-radial symbol deviation (fit_isi_taps.py spectra; the 89_433
            spectra with the I/Q-path term's share taken off, as for pn_curves.json). The phase reaches a
            symbol decision weighted by w(n) = srrc(n)^2 around the symbol instant, now on the sample grid with
            no interpolation kernel. The neighbour terms c_{k,m} = sum_n phi(n) srrc(n - kT) srrc(n - (k-m)T)
            split equally between the two axes in POWER, but not in spectrum: symbols k and k-m share the
            integral with conjugate symbol ratios, so for independent QPSK the excess gains
            2 sum_m sigma_m^2 cos(2 pi nu m T), positive at low nu and negative at the symbol Nyquist
            (signal-generation-5e, 2026-11-18). The operator carries m = 1..3 (CROSS). Every frequency to
            2.5 MHz aliases into this symbol-rate view, which the forward model also carries.
  sample    per radio, the burst-to-burst tangential-minus-radial spectrum at the sample rate
            (signal-generation-21's readout, D:/pn_target/pn_target_<cfg>.npz): runs 20 / 60 / 100, each with
            its own operator M[r] (the 25-burst running mean, the |m|^2 weighting and the receive filter in
            it) and its measured receiver spur, P[r] = M[r] S + Msp[r] a[r]^2. Used from 100 kHz to 1.5 MHz:
            the BB60 filter is flat to 1.69 MHz. Low-offset phase noise and the spur reach these rows through
            the burst envelope, so the whole curve enters, and the spur enters as known per-run terms.

Model order (signal-generation-5e's review, 2026-11-18). Pass 1 fits every knot free, per radio. Each radio's
level above 200 kHz is then read run by run from the sample view (LEVEL_BAND), and the config's common level is
the median over radios. A radio whose level stands off the common level by more than FAST_SIGMA times its run
scatter, and by at least FAST_MIN_DB, keeps its own curve above 200 kHz, with its own shape to 1.5 MHz. Every
other radio takes the COMMON curve (the median of their pass-1 knots) exactly from 200 kHz up (I_COMMON), and
keeps its own knots below. From 1.5 to 2.5 MHz each curve continues its own 1-1.5 MHz slope in log f. At 89_433 the
common curve falls about 75 dB per decade above 500 kHz with its edge near (1 + beta) / 2T = 675 kHz, much faster
than an oscillator and faster than the fast radios' tails, so the notes call it a common tangential excess up to
the signal band edge; what it is (receiver LO, a shared transmitter floor, or a term confined to the baseband
signal) is open.

    python analysis_scripts/fit_pn_curve_fs.py SPECTRA_DIR THIRD_DIR                     # report
    python analysis_scripts/fit_pn_curve_fs.py SPECTRA_DIR THIRD_DIR --views             # each view alone
    python analysis_scripts/fit_pn_curve_fs.py SPECTRA_DIR THIRD_DIR --write OUT.json    # write the curves

SPECTRA_DIR: fit_isi_taps.py SG_PN_SPECTRUM_OUT files (one per radio/config); THIRD_DIR: pn_target_<cfg>.npz.
The path targets, own_curve_default and the other top-level entries come from the generator's pn_curves.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.optimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_pn_curve as fp                                       # noqa: E402
sd = fp.sd

FS, SPS = sd.FS, sd.SPS
KNOTS_FS = fp.KNOTS + [7e5, 1e6, 1.5e6, 2e6, 2.5e6]
N_LOW = len(fp.KNOTS)                     # per-radio knots, 1.5 Hz .. 500 kHz
I200 = KNOTS_FS.index(2e5)                # last knot every radio keeps as its own
I1500 = KNOTS_FS.index(1.5e6)             # last knot the sample view sees
# First knot a common radio takes from the common curve (env SG_PNFS_COMMON_FROM, Hz). 200 kHz: with the radio's
# own 200 kHz knot the 19 common radios at 89_433 spread over 1.2 dB at 300 kHz (no knot lies between 200 and
# 500 kHz), against +-0.35 dB in the sample view; with it common they sit at one value, the in-burst rms rises by
# 0.04 dB (median) and the sample-view rms falls (median 0.29 -> 0.27 dB, worst 0.62 -> 0.50).
I_COMMON = KNOTS_FS.index(float(os.environ.get("SG_PNFS_COMMON_FROM", 2e5)))
# Neighbour terms in the in-burst operator (see the docstring). Without them, on twins drawn from a known curve
# with the symbols formed straight from the drawn phase (no generator chain, 20 runs, 2026-11-18), the measured
# excess sat 0.3-0.9 dB below the prediction at 300-500 kHz and 0.1-0.3 dB above it at 10-200 kHz, at both
# 89_433 and 89_2400, with any payload and with the clock phase pinned; with m = 1..3 every band from 1 to
# 500 kHz agrees within 0.04 dB, with and without phase noise above 500 kHz.
CROSS = 3
# On real captures the in-burst view and the sample view agree, each fitted alone with the path view, within
# about +-0.5 dB below 200 kHz for most radios at 89_433 (median +0.3 / +0.15 / -0.2 dB at 20-50 / 50-100 /
# 100-200 kHz) and part above it: median +0.8 dB at 200-300 kHz, up to +4 dB, the in-burst view higher, worst on
# the radios whose sample-view level sits at the common floor (signal-generation-21: 19 of 24 radios within
# +-0.35 dB above 200 kHz, while the in-burst view spreads them over 8 dB at 300 kHz). The sample view recovers
# known slow curves within 1.4-3.6 % there; the in-burst view on the same twins reads +0.4 dB, so the real
# in-burst view carries something at 200-300 kHz that the twins do not. Its bins therefore stop at F_IN_TOP,
# and its total variance (which sums every frequency) is reported but not fitted.
F_IN_TOP = float(os.environ.get("SG_PNFS_F_IN_TOP", 2e5))
# The in-burst bins stop at 300 kHz (fit_pn_curve.F_IN) all the same, because the measurement of the real
# targets holds a second neighbour term that is not phase noise. It reads each symbol by linear interpolation
# of the matched-filter output at a clock phase that changes from burst to burst whenever the sampling clock
# is offset. That error is in phase with the symbols, so the same sign rule turns over: the excess goes
# negative at low nu and positive at the symbol Nyquist. The same holds for any in-phase neighbour term,
# residual ISI included. It is absolute, so it shows where the phase noise is low: +0.5 / +1.2 dB at 300-400 /
# 400-500 kHz on 30BF779 at 89_433 (generator chain, clock offset on), gone with the clock offset at zero, and
# unchanged with an exact (FFT) fractional delay in the generator. Real captures carry it too. Up to 300 kHz
# it is within 0.1 dB on 30BF779 at 89_433. The sample view (exact fractional shifts) carries 300 kHz-1.5 MHz,
# validated within 3 % on the same kind of twins, so those in-burst bins reach the fit only through the total
# in-burst variance.
F3_LO, F3_HI = 1e5, 1.5e6                 # sample-view rows used
W_F3 = 1.0                                # weight of a sample-view row (dB units, as an in-burst bin)
# The sample view carries a fixed readout error of about 0.15 x the radial row (Pr, summed runs), the same on
# twins with every block off and on and with fast and slow curves (signal-generation-21, 2026-11-18): positive
# below 500 kHz, negative at 0.6-1.1 MHz. It is under 2 % of a fast radio's target and 10-30 % of a slow radio's
# own part above 500 kHz. Each row's dB residual is divided by max(1, its relative error / ROW_REL_OK), the
# relative error being ROW_RUN in quadrature with ROW_FLOOR x Pr / target.
ROW_FLOOR, ROW_RUN, ROW_REL_OK = 0.15, 0.03, 0.10
# The readout error is a fixed amount in signal-normalised units, not a share of the receiver noise: on gain-77
# twins (noise about 10 x gain 89's) it is at most 0.02 x Pr77 above 300 kHz (signal-generation-21's tie test,
# 2026-11-18). So the floor is ROW_FLOOR x the gain-89 radial row of the same radio and band at both gains.
# Rows left out of the sample view: env SG_PNFS_ROW_SKIP = "lo-hi,lo-hi" in Hz, default 0.85-1.1 MHz. There the
# common radios' rows are 92-100 % carried up from below, the readout over-predicts them by 0.13-0.21 Pr on every
# twin, and the radial excess reads 0.18-0.30 of the noise on twins and real alike (signal-generation-21): the
# readout's symbol-rate bands, a bias rather than noise. Leaving them out moves the 89_433 curves by under 0.1 dB.
ROW_SKIP = [tuple(float(x) for x in b.split("-"))
            for b in os.environ.get("SG_PNFS_ROW_SKIP", "8.5e5-1.1e6").split(",") if b]
# Own curve above 200 kHz only for radios whose level there (own part over LEVEL_BAND, per run) stands off the
# common level, above or below, by more than FAST_SIGMA x the run scatter and by at least FAST_MIN_DB; the rest are run noise around
# the common level and would otherwise hand --per-radio-pn a frozen run-noise number as identity.
LEVEL_BAND = (2e5, 1.1e6)
# Gain 77 takes the same radio's gain-89 knots from 500 kHz up. The phase noise is the LO's: at 433 MHz the sample
# view gives 77 = 89 within 0.1-0.3 dB at 200-300 kHz on all 24 radios, the common level 0.2 dB apart and the fast
# radios the same amount above it at both gains (signal-generation-21, 2026-11-18). Above 300 kHz no radio's own
# part reaches 0.75 Pr at gain 77 (SNR 37.6 against 49.1 dB), so a free 77 fit there reads its noise: 2-8 dB above
# the 89 curve at 0.5-1.5 MHz. Below 500 kHz each gain keeps its own fit. What the tie rests on differs by part:
# for the fast radios' tails it is physics (an oscillator's phase noise does not depend on the transmit gain); for
# the common curve it is an assumption, since 77 = 89 is shown only at 200-300 kHz and what that excess is remains
# open. At gain 77 the receiver noise sits about 11 dB higher, so the tied part lies mostly under it in the twins.
GAIN_TIE = {"77_433": "89_433", "77_915": "89_915", "77_2400": "89_2400"}
# Written into far_shape[<cfg>]["note"] by --write (signal-generation-5e, 2026-11-19).
_AUGUST = ("The five radios whose enrolment ('July') session was recorded in August (30EAE54, 30EAE27, 30ECB6B, "
           "30ECBAD, 30EAE3E) read 0.3-1.6 dB low on the far level against the other common radios at all three bands "
           "(89_433 -0.32 +- 0.31, 89_915 -1.26 +- 0.84, 89_2400 -1.64 +- 1.10 dB; 13 of 15 radio-configs below 0), "
           "below the bar fixed beforehand (2 x the error at two or more bands), so their decisions stand. That bar had "
           "little power (five radios per band cannot reach 2 sigma on 1-1.6 dB at this scatter). All five read low on "
           "average over the three bands, 1 time in 32 by chance: no session part by the fixed rule; a low reading of "
           "the August five at about 2 sigma overall; radio and session not separable from the enrolment captures "
           "(2026-11-19).")
AUGUST_RADIOS = ("30EAE54", "30EAE27", "30ECB6B", "30ECBAD", "30EAE3E")
CONFIG_NOTES = {
    "89_433": _AUGUST, "89_915": _AUGUST, "89_2400": _AUGUST,
    "77_433": "Tied to 89_433, whose common curve is raised from 700 kHz (common_rise_db there). On the same rows "
              "(600-850 kHz) the common radios' far level re the un-raised curve reads +6.46 dB at gain 77 against "
              "+7.13 dB at gain 89: the bulk of the far part is the same at both gains. A difference of up to 0.7 dB "
              "is not excluded (unpaired 0.67 +- 0.36; paired per radio, 77 - 89: median -0.69 +- 0.47, mean -0.85 "
              "+- 0.37 dB), so the tied far level may sit up to 0.7-0.9 dB high at gain 77 (2026-11-19).",
    "77_2400": "Tied to 89_2400. The free 77_2400 fit missed the check fixed beforehand (common level +0.47 dB "
               "against 0.3; 779 / 795 / 7BE margins -0.72 / -0.85 / -0.88 dB against 0.5), because no common "
               "radio reaches 0.75 Pr at gain 77 there; the tie rests on the direct measure (fast three 77 - 89 "
               "-0.09..+0.03 dB, common +0.3 dB at 200-300 kHz). Before any default switch: the tie twin test "
               "at 77_2400 (one fast, one common radio, twin built from the 89 curve at gain 77's SNR against "
               "the real gain-77 sample view), as passed at 77_433.",
}
I500 = KNOTS_FS.index(5e5)
FAST_SIGMA, FAST_MIN_DB = 3.0, 0.5
# From 700 kHz up (the knots above FAR_FROM) a radio keeps a curve of its own only if its far level stands off the
# config's median far level by more than FAR_SIGMA times its error (signal-generation-5e, 2026-11-19). The far level
# is the radio's own part of its usable sample-view rows from FAR_FROM up, against what the common curve puts there;
# the own part is the target less what the radio's curve below FAR_FROM and the spur carry into those rows. That
# carried part is most of a slow radio's target there (the |m|^2 weighting moves low-offset phase noise and the spur
# up), so a small error in it is a large error in the own part: at 89_2400, 0.4 dB in the target moved the far curve
# 3-4 dB. The error is the run scatter of the mean in quadrature with FAR_TRANSFER of the carried part (21's operator
# is validated to about 4 %), taken against the own part. No radio gets a value of its own above its last usable row:
# knots above that row's upper edge take the radio's last own knot plus the common curve's fall from it. A radio with
# rows to 1.5 MHz continues its own 1-1.5 MHz slope to 2.5 MHz, as before.
FAR_FROM = 6e5
FAR_SIGMA, FAR_TRANSFER = 2.0, 0.04
OPERATOR_PER_RADIO = 0.0                  # measured, see far_rule
# An own-far radio whose usable rows stop short of 1.5 MHz gets the common far shape at its measured far level
# (main); SG_PNFS_FAR_LEVEL_ONLY=0 fits its far knots freely instead (refit_d200, pn_curves_fs_refit1119.json).
FAR_LEVEL_ONLY = os.environ.get("SG_PNFS_FAR_LEVEL_ONLY", "1") != "0"
# 5e's bands (2026-11-19): on the three fitted runs a radio is own from 700 kHz at |z| >= FAR_Z_OWN; between FAR_Z_TEST
# and FAR_Z_OWN nine fresh runs decide (own if |z| > FAR_SIGMA on those runs alone with the same sign; --far-decisions);
# below FAR_Z_TEST common. Fixed before the fresh runs were measured.
FAR_Z_OWN, FAR_Z_TEST = 3.0, 1.0
I700 = KNOTS_FS.index(7e5)
# SG_PNFS_FAR_RULE=0: the rules of 2026-11-18 (pn_curves_fs.json 27937d14): a radio standing off the common level
# over LEVEL_BAND keeps its own curve from 200 kHz to 1.5 MHz, the rest take the common curve from 200 kHz up.
FAR_RULE = os.environ.get("SG_PNFS_FAR_RULE", "1") != "0"
# With FAR_RULE: raise the common curve from 700 kHz where the common radios' own part of the far rows stands off it
# by more than RISE_MIN_DB (89_433, 89_915 in the 2026-11-19 refit). SG_PNFS_COMMON_RISE=0: the un-raised refit.
COMMON_RISE = FAR_RULE and os.environ.get("SG_PNFS_COMMON_RISE", "1") != "0"
RISE_MIN_DB = 0.5
# The common curve is not measured above about 1.15 MHz at any config: only radios far above the common level have
# usable rows there. Its shape there is an assumption, and the report gives the phase power above F_ASSUMED under
# three falls (the curve as fitted, the fast radios' measured -35 dB per decade, flat).
F_ASSUMED = 1.15e6
TAIL_FALLS_DB_DEC = (None, -35.0, 0.0)
# the sample-rate operator takes a few minutes; SG_PNFS_CACHE names a folder to keep it in between runs
CACHE = Path(os.environ["SG_PNFS_CACHE"]) if os.environ.get("SG_PNFS_CACHE") else None


# ── forward model of the two symbol-rate-era views under a sample-rate draw ────────────────────────────────

def build_operator_fs(n_bursts, cross=0):
    """As fit_pn_curve.build_operator, for a process drawn at FS over N_RUN * SPS samples: cells to 2.5 MHz,
    preamble average over NPRE * SPS samples, the symbol weight srrc^2 on the sample grid, lags in samples.
    cross = M adds the neighbour terms m = 1..M to the in-burst excess: symbol k's deviation holds
    c_{k,m} = sum_n phi(n) p(n - kT) p(n - (k-m)T) times a_{k-m} / a_k, and the pair (k, k-m) shares that integral
    with conjugate symbol ratios, so for independent QPSK the excess (tangential minus radial) gains
    + sigma_m^2 at lags +-m, sigma_m^2 = integral of S_phi |W_m|^2, W_m the transform of p(n) p(n - m SPS)
    (signal-generation-5e, 2026-11-18). They cancel in total power, not in spectrum."""
    cache = CACHE / f"op_fs_{n_bursts}{f'_x{cross}' if cross else ''}.npz" if CACHE else None
    if cache is not None and cache.exists():
        z = np.load(cache)
        return dict(M=z["M"], fc=z["fc"], fp=z["fp"], fi=z["fi"], n_p=int(z["n_p"]), n_i=int(z["n_i"]))
    fpth, Gp, gp = fp._path_operator()
    fi, Gi, gi = fp._inburst_operator(n_bursts)
    N = fp.N_RUN * SPS
    f = np.fft.rfftfreq(N, d=1 / FS)
    wt = np.full(len(f), 2.0)
    wt[0] = 0.0
    if N % 2 == 0:
        wt[-1] = 1.0
    base = FS / 2 / N * wt                                       # c[m] = sum_b S_b base_b H_b cos(2 pi b m / N)
    L = fp.NPRE * SPS
    w = sd.SRRC ** 2
    w = w / w.sum()
    nw = np.arange(len(w)) - (len(w) - 1) / 2                    # sample offsets about the symbol instant
    # neighbour weights p(n) p(n - m SPS), on the same normalisation as the coherent weight
    _p = np.concatenate([np.zeros(cross * SPS), sd.SRRC, np.zeros(cross * SPS)])
    _n0 = np.arange(len(_p)) - (len(_p) - 1) / 2
    wm = [(_p * np.roll(_p, m * SPS)) / np.sum(sd.SRRC ** 2) for m in range(1, cross + 1)]
    edges = np.unique(np.searchsorted(f, np.logspace(0, np.log10(f[-1]), fp.N_CELLS)))
    edges = edges[(edges >= 1) & (edges < len(f))]                 # the log grid's end can round past f[-1]
    fc = np.sqrt(f[edges] * f[np.r_[edges[1:], len(f)] - 1])
    lag_p = np.arange(fp.K) * fp.SLOT * SPS
    lag_i = np.arange(sd.N_DATA) * SPS
    Mp = np.zeros((len(fpth) + 1, len(edges)))
    Mi = np.zeros((len(fi) + 1, len(edges)))
    Ap, Ai = np.vstack([Gp, gp]), np.vstack([Gi, gi])
    step = 20000
    for b0 in range(1, len(f), step):
        b = np.arange(b0, min(b0 + step, len(f)))
        ph = 2 * np.pi * b / N
        x = np.pi * f[b] / FS
        H2 = (np.sin(L * x) / (L * np.sin(x))) ** 2
        V2 = np.abs(np.exp(-2j * np.pi * np.outer(f[b] / FS, nw)) @ w) ** 2
        cell = np.searchsorted(edges, b, side='right') - 1
        Kp = np.cos(np.outer(lag_p, ph)) * (base[b] * H2)
        Ki = np.cos(np.outer(lag_i, ph)) * (base[b] * V2)
        for m, wmm in enumerate(wm, 1):
            Ki[m] += base[b] * np.abs(np.exp(-2j * np.pi * np.outer(f[b] / FS, _n0)) @ wmm) ** 2
        np.add.at(Mp.T, cell, (Ap @ Kp).T)
        np.add.at(Mi.T, cell, (Ai @ Ki).T)
    op = dict(M=np.vstack([Mp, Mi]), fc=fc, fp=fpth, fi=fi, n_p=len(fpth), n_i=len(fi))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **op)
    return op


def curve_fs(f, levels):
    """The curve (linear rad^2/Hz, one-sided) at f, from levels at KNOTS_FS; linear in dB vs log10 f."""
    return 10.0 ** (np.interp(np.log10(np.maximum(f, 0.5)), np.log10(KNOTS_FS), levels) / 10.0)


def predict_fs(op, levels):
    y = op['M'] @ curve_fs(op['fc'], levels)
    n_p = op['n_p']
    return dict(Sp=y[:n_p], vp=y[n_p], Si=y[n_p + 1:-1], vi=y[-1])


# ── the sample view ───────────────────────────────────────────────────────────────────────────────────────

def load_sample_view(third_dir, cfg):
    """{radio: dict(T, yard, M, sp, rows)} from pn_target_<cfg>.npz, summed over the runs: target rows
    T = sum_r sum_{|f| in row} (Pt - Pr), yardstick = the radial rows, M = sum_r M[r],
    sp = sum_r Msp[r] @ a[r]^2. Rows from F3_LO to F3_HI."""
    z = np.load(Path(third_dir) / f"pn_target_{cfg}.npz", allow_pickle=True)
    e = z["row_edges_hz"]
    af = np.abs(z["f_bins_hz"])
    lo = e[:-1]
    keep = (lo >= F3_LO) & (e[1:] <= F3_HI)
    rows = np.flatnonzero(keep)
    out = {}
    for i, radio in enumerate(z["radios"]):
        ex = (z["Pt"][i] - z["Pr"][i]).sum(0)                    # summed over runs
        rad = z["Pr"][i].sum(0)
        T = np.array([ex[(af >= e[k]) & (af < e[k + 1])].sum() for k in rows])
        Y = np.array([rad[(af >= e[k]) & (af < e[k + 1])].sum() for k in rows])
        M = z["M"][i][:, rows, :].astype(np.float64).sum(0)
        sp = np.einsum("rkh,rh->k", z["Msp"][i][:, rows, :], z["spur_amps"][i] ** 2)
        out[str(radio)] = dict(T=T, yard=Y, M=M, sp=sp, rows=(e[rows] + e[rows + 1]) / 2,
                               per_run=dict(T=[np.array([(z["Pt"][i][r] - z["Pr"][i][r])[(af >= e[k]) & (af < e[k + 1])].sum()
                                                         for k in rows]) for r in range(z["Pt"].shape[1])],
                                            M=[z["M"][i][r][rows].astype(np.float64) for r in range(z["Pt"].shape[1])],
                                            sp=[z["Msp"][i][r][rows] @ z["spur_amps"][i][r] ** 2
                                                for r in range(z["Pt"].shape[1])]))
    return out, np.asarray(z["col_nu"], float)


def sample_pred(sv, col_nu, levels):
    return sv["M"] @ curve_fs(col_nu, levels) + sv["sp"]


# ── the solve ─────────────────────────────────────────────────────────────────────────────────────────────

class FitterFS:
    def __init__(self, op, path_target, col_nu):
        self.op, self.col_nu = op, col_nu
        self.t_p = np.array([path_target['L_dBc_Hz'][f'{q:g}'] for q in fp.PATH_BANDS])
        self.t_w = np.radians(np.sqrt(path_target['wander_ms_deg2'])) ** 2
        self.idx = [int(np.argmin(np.abs(op['fi'] - q))) for q in fp.F_IN if q <= F_IN_TOP]

    def usable(self, spec):
        return [i for i in self.idx if spec['excess'][i] >= fp.REL_MIN * spec['rad'][i]]

    def usable3(self, sv):
        ok = sv["T"] >= fp.REL_MIN * sv["yard"]
        for lo, hi in ROW_SKIP:
            ok &= ~((sv["rows"] >= lo) & (sv["rows"] < hi))
        return np.flatnonzero(ok)

    def residuals(self, levels, spec, sv, views=("path", "inburst", "sample")):
        pr = predict_fs(self.op, levels)
        out = {}
        if "inburst" in views:
            idx = self.usable(spec)
            out["in"] = 10 * np.log10(pr['Si'][idx] / spec['excess'][idx])
            out["vi"] = np.array([10 * np.log10(pr['vi'] / spec['var'])])
        if "path" in views:
            out["p"] = np.array([fp.band_db(self.op['fp'], pr['Sp'], q) for q in fp.PATH_BANDS]) - self.t_p
            out["w"] = np.array([10 * np.log10(pr['vp'] / self.t_w)])
        if "sample" in views and sv is not None:
            k = self.usable3(sv)
            rel = np.sqrt(ROW_RUN ** 2 + (ROW_FLOOR * sv.get("yard_floor", sv["yard"])[k] / sv["T"][k]) ** 2)
            out["s"] = (10 * np.log10(sample_pred(sv, self.col_nu, levels)[k] / sv["T"][k])
                        / np.maximum(1.0, rel / ROW_REL_OK))
        return out

    def _vec(self, levels, spec, sv, views):
        r = self.residuals(levels, spec, sv, views)
        kn = np.array(KNOTS_FS)
        rise = np.maximum(0.0, np.diff(levels[kn >= fp.F_NO_RISE]))
        return np.concatenate([r.get("in", []),
                               fp.W_PATH * r.get("p", np.array([])), fp.W_PATH * r.get("w", np.array([])),
                               W_F3 * r.get("s", np.array([])),
                               fp.W_SMOOTH * np.diff(levels, 2), fp.W_NO_RISE * rise])

    def start(self, spec):
        lv = fp.Fitter.start(self, spec)                          # 19 knots to 500 kHz
        return np.concatenate([lv, lv[-1] + np.array([-3.0, -7.5, -15.0, -22.0, -30.0])])

    def fit_free(self, spec, sv, views=("path", "inburst", "sample")):
        sol = scipy.optimize.least_squares(lambda lv: self._vec(lv, spec, sv, views), self.start(spec),
                                           diff_step=1e-4)
        return sol.x

    def fit_tied(self, spec, sv, common=None, views=("path", "inburst", "sample"), n_own=None):
        """common None: knots to 1.5 MHz free, 2 / 2.5 MHz continuing the radio's own 1-1.5 MHz slope.
        common (levels at KNOTS_FS): the first n_own knots free (default I_COMMON), the rest the common curve's."""
        n = (n_own or I_COMMON) if common is not None else I1500 + 1
        def full(x):
            if common is not None:
                return np.concatenate([x, np.asarray(common)[n:]])
            return with_tail(np.concatenate([x, np.zeros(len(KNOTS_FS) - n)]))
        x0 = self.start(spec)[:n]
        sol = scipy.optimize.least_squares(lambda x: self._vec(full(x), spec, sv, views), x0, diff_step=1e-4)
        return full(sol.x)

    def fit_parts(self, spec, sv, common, near_own, far_knots, views=("path", "inburst", "sample")):
        """The FAR_RULE fit. Knots below 200 kHz free; 200 and 500 kHz free if near_own, else the common curve's;
        the knots in far_knots (indices from 700 kHz, at or below the last usable row) free; every knot above the
        last free one takes that knot plus the common curve's fall from it, except that a radio free to 1.5 MHz
        continues its own 1-1.5 MHz slope (with_tail). With far_knots empty, 700 kHz up is the common curve."""
        common = np.asarray(common, float)
        free = list(range(I_COMMON)) + (list(range(I_COMMON, I500 + 1)) if near_own else []) + list(far_knots)

        def full(x):
            lv = common.copy()
            lv[free] = x
            if far_knots:
                last = max(far_knots)
                if last == I1500:
                    return with_tail(lv)
                lv[last + 1:] = lv[last] + common[last + 1:] - common[last]
            return lv
        x0 = self.start(spec)[free]
        sol = scipy.optimize.least_squares(lambda x: self._vec(full(x), spec, sv, views), x0, diff_step=1e-4)
        return full(sol.x)


def far_parts(sv, col_nu, levels, common, rows_ok):
    """The pieces of the radio's far level (see FAR_FROM) over its usable rows from FAR_FROM up, per run, in target
    units: t = the target, x = what the radio's own fit below FAR_FROM and the spur carry into those rows through
    that run's M, c = what the common curve from FAR_FROM puts there. Own part o = t - x; far level 10 log10(o / c).
    Returns None without usable rows there."""
    k = rows_ok[sv["rows"][rows_ok] >= FAR_FROM]
    if len(k) == 0:
        return None
    s_low = curve_fs(col_nu, levels) * (col_nu < FAR_FROM)
    s_far = curve_fs(col_nu, common) * (col_nu >= FAR_FROM)
    t, x, c, X, T_all = [], [], [], np.zeros(len(k)), np.zeros(len(k))
    for T, M, sp in zip(sv["per_run"]["T"], sv["per_run"]["M"], sv["per_run"]["sp"]):
        xr = (M @ s_low + sp)[k]
        t.append(T[k].sum())
        x.append(xr.sum())
        c.append((M @ s_far)[k].sum())
        X += xr
        T_all += T[k]
    return dict(t=np.array(t), x=np.array(x), c=np.array(c), own_share_rows=(1 - X / T_all).tolist(),
                rows=sv["rows"][k].tolist())


def far_rule(parts, ref_keys):
    """5e's far rule with 5e's error (2026-11-19), in target units, where errors add. Per radio, the run scatter of
    ln(t / (x + c)) (the target against the prediction with the common curve from FAR_FROM) is max(the pooled
    scatter of the ref_keys radios, its own); the per-radio part of the operator's error is the between-radio scatter
    of the ref_keys radios' run means beyond what the run scatter explains (an upper bound: real differences between
    those radios are in it too); a part shared by every radio of the config cancels against the common curve, which
    is fitted through the same operator. sigma_o = t x sqrt(run^2 / n + per_radio^2); own from 700 kHz if
    |o - c| > FAR_SIGMA x sigma_o. Also reported: the same test with FAR_TRANSFER of the carried part in full."""
    lnq = {k: np.log(v["t"] / (v["x"] + v["c"])) for k, v in parts.items()}
    n = len(next(iter(lnq.values())))
    ref = [k for k in ref_keys if k in lnq]
    pooled = float(np.sqrt(np.mean([lnq[k].var(ddof=1) for k in ref])))
    between = float(np.var([lnq[k].mean() for k in ref], ddof=1))
    spread = float(np.sqrt(max(0.0, between - pooled ** 2 / n)))   # common radios' spread beyond run noise
    # The operator's per-radio error is measured as zero (signal-generation-21, 2026-11-19: twins of six radios with
    # one known fast curve and one known slow curve at 89_2400, the far rows own-dominated and 85-96 % carried: the
    # per-radio part of pred / measured is 0.000 for the five built the same day, 1-2 % for a fast radio at most;
    # the shared part, about +-1 %, cancels against the common curve). So the spread above is real differences
    # between radios, which is what the rule tests, and the rule's error is the run scatter alone.
    # SG_PNFS_PER_RADIO_ERR=estimate uses the spread as the error instead (refit_b200 / refit_c200, an upper bound).
    per_radio = spread if os.environ.get("SG_PNFS_PER_RADIO_ERR", "measured") == "estimate" else OPERATOR_PER_RADIO
    # The reference is the common radios' own part, not the common curve: where the far rows sit near the readout's
    # fixed error the fit weights them down and the common curve's far knots follow the smoothness term, so the
    # curve can sit well below those radios' own part (89_433: 7.9 dB, 89_915: 5.0 dB, 89_2400: 0.2 dB). That
    # offset is the common curve's own far misfit, reported as median_far_level_db; a radio is own only if it
    # stands off the common radios.
    rmed = float(np.median([(parts[k]["t"].sum() - parts[k]["x"].sum()) / parts[k]["c"].sum() for k in ref]))
    out = {}
    for k, v in parts.items():
        t, x, c = v["t"].sum(), v["x"].sum(), v["c"].sum()
        o, cr = t - x, rmed * c
        s_run = max(pooled, float(lnq[k].std(ddof=1)))
        sig = t * np.sqrt(s_run ** 2 / n + per_radio ** 2)
        sig_est = t * np.sqrt(s_run ** 2 / n + spread ** 2)
        sig_full = t * np.sqrt(s_run ** 2 / n + (FAR_TRANSFER * x / t) ** 2)
        lvl = lambda o_, c_: float(10 * np.log10(max(o_, 1e-3 * c_) / c_))
        z = float((o - cr) / sig)
        # 5e's bands on the three fitted runs: |z| >= FAR_Z_OWN own; FAR_Z_TEST <= |z| < FAR_Z_OWN goes to further runs
        # (--far-decisions), common until decided; below, common
        band = "own" if abs(z) >= FAR_Z_OWN else ("further runs" if abs(z) >= FAR_Z_TEST else "common")
        out[k] = dict(mean=lvl(o, c), re_common_radios=lvl(o, cr),
                      runs=np.array([lvl(a - b, d) for a, b, d in zip(v["t"], v["x"], v["c"])]),
                      z=z, z_estimate=float((o - cr) / sig_est), z_full=float((o - cr) / sig_full),
                      err=float(4.343 * sig / max(o, 1e-3 * c)), own_share=float(o / t),
                      own=band == "own", band=band, own_full=bool(abs(o - cr) > FAR_SIGMA * sig_full),
                      own_share_rows=v["own_share_rows"], rows=v["rows"],
                      t=float(t), x=float(x), c=float(c), s_run=s_run)
    return out, dict(pooled_run=pooled, per_radio=per_radio, spread=spread, n_ref=len(ref), n_runs=n,
                     common_radios_db=float(10 * np.log10(max(rmed, 1e-6))))


def _dec_own(val):
    """A --far-decisions entry: true / false, or a dict with 'own'."""
    return bool(val.get("own")) if isinstance(val, dict) else bool(val)


def merge_sample_views(a, b):
    """One radio's sample view over the runs of a and of b (same rows and columns)."""
    return dict(T=a["T"] + b["T"], yard=a["yard"] + b["yard"], M=a["M"] + b["M"], sp=a["sp"] + b["sp"],
                rows=a["rows"], per_run={k: list(a["per_run"][k]) + list(b["per_run"][k]) for k in a["per_run"]})


def top_row_edge(sv, rows_ok):
    """Upper edge of the radio's highest usable sample-view row (Hz)."""
    half = float(np.median(np.diff(sv["rows"]))) / 2
    return float(sv["rows"][rows_ok].max() + half) if len(rows_ok) else 0.0


def tail_power(levels, fall=None, f0=F_ASSUMED):
    """Phase power (rad^2) of the curve from f0 to FS/2, with the curve as it is (fall None) or continued from
    its level at f0 with a fixed fall in dB per decade."""
    f = np.logspace(np.log10(f0), np.log10(FS / 2), 4001)
    if fall is None:
        s = curve_fs(f, levels)
    else:
        l0 = 10 * np.log10(curve_fs(np.array([f0]), levels)[0])
        s = 10 ** ((l0 + fall * np.log10(f / f0)) / 10)
    return float(np.trapz(s, f))


def with_tail(levels):
    """2 and 2.5 MHz continuing the 1-1.5 MHz slope in log f (no rise)."""
    lv = np.array(levels, float)
    i1, i15 = KNOTS_FS.index(1e6), I1500
    slope = min(0.0, (lv[i15] - lv[i1]) / np.log10(1.5))                   # dB per decade
    for j, f in ((i15 + 1, 2e6), (i15 + 2, 2.5e6)):
        lv[j] = lv[i15] + slope * np.log10(f / 1.5e6)
    return lv


def run_levels(sv, col_nu, levels):
    """Per run: the radio's level above 200 kHz in dB re its own curve, i.e. 10 log10 of (own part / what the
    curve's part above 100 kHz predicts) over the LEVEL_BAND rows, plus the curve's level at 300 kHz. Own part =
    target less the curve below 100 kHz and the spur carried up through that run's M."""
    s_all = curve_fs(col_nu, levels)
    low, high = s_all * (col_nu < 1e5), s_all * (col_nu >= 1e5)
    m = (sv["rows"] >= LEVEL_BAND[0]) & (sv["rows"] < LEVEL_BAND[1])
    at300 = 10 * np.log10(curve_fs(np.array([3e5]), levels)[0])
    out = []
    for T, M, sp in zip(sv["per_run"]["T"], sv["per_run"]["M"], sv["per_run"]["sp"]):
        own = (T - (M @ low + sp))[m].sum()
        out.append(10 * np.log10(max(own, 1e-30) / (M @ high)[m].sum()) + at300)
    return np.array(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('spectra_dir')
    ap.add_argument('third_dir')
    ap.add_argument('--configs', default="77_433,89_433,77_915,89_915,77_2400,89_2400")
    ap.add_argument('--views', action='store_true',
                    help='fit the in-burst view and the sample view each alone (with the path view) and '
                         'report their difference at 200-300 kHz, per radio')
    ap.add_argument('--write', default=None, help='write the fitted curves file here (pn_curves_fs.json)')
    ap.add_argument('--far-decisions', default=None,
                    help='JSON {config: {radio: true/false}}: far decisions taken on further runs (the borderline '
                         'radios\' nine fresh runs, 2026-11-19), replacing the three-run rule for those radios')
    ap.add_argument('--extra-sample-view', default=None,
                    help='folder of pn_target_<cfg>.npz with further runs; merged into the sample view of the radios '
                         'whose --far-decisions entry is true, so their own far curve uses every run')
    a = ap.parse_args(argv)
    decisions = json.loads(Path(a.far_decisions).read_text()) if a.far_decisions else {}

    doc = json.loads(sd._setting("PN_CURVES_FILE").read_text())
    specs, means = {}, set()
    for p in sorted(Path(a.spectra_dir).glob('*.json')):
        d = json.loads(p.read_text())
        if 'runs' in d and 'f' in d:
            specs[f"{d['radio']}/{d['config']}"] = fp.load_spectra(p)
            # bursts in the mean taken off each symbol position: a 25-burst running mean (pnfs refit targets,
            # 'mean_removal' running25, as the sample view) or one mean per block (fit_isi_taps: its run's bursts)
            means.add({"running25": 25, "global40": 40}.get(d.get("mean_removal"), specs[f"{d['radio']}/{d['config']}"]['n_bursts']))
    assert len(means) == 1, f'mixed mean removal: {means}'
    n_mean = means.pop()
    print(f'{len(specs)} in-burst spectra (mean over {n_mean} bursts removed); building the sample-rate operator ...',
          flush=True)
    op = build_operator_fs(n_mean, cross=CROSS)

    curves, far_doc, commons, offs = {}, {}, {}, {}
    cfgs = a.configs.split(",")
    cfgs = sorted(cfgs, key=lambda c: c in GAIN_TIE)          # gain 89 before the gain-77 configs tied to it
    for cfg in cfgs:
        sview, col_nu = load_sample_view(a.third_dir, cfg)
        dec = decisions.get(cfg, {})
        if a.extra_sample_view and (Path(a.extra_sample_view) / f"pn_target_{cfg}.npz").exists():
            xv, xnu = load_sample_view(a.extra_sample_view, cfg)
            assert np.allclose(xnu, col_nu)
            for r_, v_ in xv.items():
                if _dec_own(dec.get(r_)) and r_ in sview:
                    assert np.allclose(v_["rows"], sview[r_]["rows"])
                    sview[r_] = merge_sample_views(sview[r_], v_)
                    print(f"  {cfg} {r_}: sample view on {len(sview[r_]['per_run']['T'])} runs (far decision on "
                          "further runs)", flush=True)
        fitter = FitterFS(op, doc['path_targets'][cfg], col_nu)
        keys = [k for k in sorted(specs) if k.endswith("/" + cfg) and k.split("/")[0] in sview]
        print(f"\n{cfg}: {len(keys)} radios with both in-burst spectra and the sample view", flush=True)
        if a.views:
            for k in keys:
                r = k.split("/")[0]
                la = fitter.fit_free(specs[k], None, ("path", "inburst"))
                lb = fitter.fit_free(specs[k], sview[r], ("path", "sample"))
                bands = [(2e4, 5e4), (5e4, 1e5), (1e5, 2e5), (2e5, 3e5), (4e5, 5e5)]
                ds = [10 * np.log10(curve_fs(np.linspace(lo, hi, 21), la).mean()
                                    / curve_fs(np.linspace(lo, hi, 21), lb).mean()) for lo, hi in bands]
                print(f"  {k:16} in-burst alone minus sample alone, dB: " + "  ".join(
                    f"{lo / 1e3:g}-{hi / 1e3:g}k {d:+.2f}" for (lo, hi), d in zip(bands, ds)), flush=True)
            continue
        tie = GAIN_TIE.get(cfg) if not os.environ.get("SG_PNFS_NO_TIE") else None   # env: test the free 77 fit
        g89 = GAIN_TIE.get(cfg)
        if g89 is not None:                                    # the floor in gain-89 radial units, same radio
            sv89, _ = load_sample_view(a.third_dir, g89)
            for r_, v_ in sview.items():
                if r_ in sv89:
                    assert np.allclose(sv89[r_]["rows"], v_["rows"])
                    v_["yard_floor"] = sv89[r_]["yard"]
        if tie is not None and not any(k.endswith("/" + tie) for k in curves):
            raise SystemExit(f"{cfg} takes its knots from 500 kHz up from {tie}: fit {tie} in the same run")
        free = {k: with_tail(fitter.fit_free(specs[k], sview[k.split('/')[0]])) for k in keys}
        lev = {k: run_levels(sview[k.split('/')[0]], col_nu, free[k]) for k in keys}
        c_lev = float(np.median([lev[k].mean() for k in keys]))
        # stands off the common level, above or below, by more than its run scatter (5e's condition 3)
        fast = [k for k in keys if abs(lev[k].mean() - c_lev) > max(FAST_MIN_DB, FAST_SIGMA * lev[k].std(ddof=1))]
        slow = [k for k in keys if k not in fast]
        common = with_tail(np.median([free[k] for k in slow], axis=0))
        if tie is not None and FAR_LEVEL_ONLY and tie in commons:
            # a tied config's curves take the gain-89 knots, so its documented common curve, fall and tail table
            # are the gain-89 (raised) common curve's, not this config's own pass-1 median
            common = np.array(commons[tie], float)
        commons[cfg] = common
        offs[cfg] = {k.split("/")[0]: float(lev[k].mean() - c_lev) for k in keys}
        stands = {k.split("/")[0]: k in fast for k in keys}
        print(f"  common level above 200 kHz {c_lev:.1f} dB at 300 kHz-equivalent; own curve above 200 kHz for "
              f"{len(fast)} of {len(keys)} radios: " + ", ".join(
                  f"{k.split('/')[0]} {lev[k].mean() - c_lev:+.1f} dB (run sd {lev[k].std(ddof=1):.2f})" for k in fast),
              flush=True)
        print("  common curve (dB) at 500k / 700k / 1M / 1.5M / 2M / 2.5M: "
              + " / ".join(f"{x:.1f}" for x in common[I200 + 1:])
              + f"   (common radios take the knots from {KNOTS_FS[I_COMMON] / 1e3:g} kHz)", flush=True)
        far_doc[cfg] = dict(common_level_db=round(c_lev, 2),
                            common_curve=[[float(f), round(float(x), 2)]
                                          for f, x in zip(KNOTS_FS[I_COMMON:], common[I_COMMON:])],
                            own_curve_radios={k.split("/")[0]: round(float(lev[k].mean() - c_lev), 2) for k in fast},
                            run_level_sd_db={k.split("/")[0]: round(float(lev[k].std(ddof=1)), 2) for k in keys},
                            level_re_common_db={k.split("/")[0]: round(float(lev[k].mean() - c_lev), 3) for k in keys},
                            curve_at_300k_db={k.split("/")[0]: round(float(lev[k].mean()), 3) for k in keys})
        if tie is not None:
            far_doc[cfg]["tied_to"] = f"{tie} from 500 kHz up"
        if cfg in CONFIG_NOTES and FAR_RULE:
            far_doc[cfg]["note"] = CONFIG_NOTES[cfg]
        far = {}
        if FAR_RULE and tie is None:
            parts, edges = {}, {}
            for k in keys:
                r = k.split("/")[0]
                ok = fitter.usable3(sview[r])
                p_ = far_parts(sview[r], col_nu, free[k], common, ok)
                if p_ is not None:
                    parts[k], edges[k] = p_, top_row_edge(sview[r], ok)
            far, st = far_rule(parts, slow)
            if COMMON_RISE and abs(st["common_radios_db"]) > RISE_MIN_DB:
                # the common radios' own part of the far rows sits above the common curve: raise every knot from
                # 700 kHz by the same amount (the shape above the last usable row stays the assumed one) until their
                # median far level reads 0
                before, rise = st["common_radios_db"], 0.0
                for _ in range(12):
                    rise += st["common_radios_db"]
                    common_r = common.copy()
                    common_r[I700:] = common[I700:] + rise
                    parts = {k: far_parts(sview[k.split("/")[0]], col_nu, free[k], common_r,
                                          fitter.usable3(sview[k.split("/")[0]])) for k in parts}
                    far, st = far_rule(parts, slow)
                    if abs(st["common_radios_db"]) < 0.02:
                        break
                common = common_r
                commons[cfg] = common
                far_doc[cfg]["common_curve"] = [[float(f), round(float(x), 2)]
                                                for f, x in zip(KNOTS_FS[I_COMMON:], common[I_COMMON:])]
                far_doc[cfg]["common_rise_db"] = round(float(rise), 2)
                far_doc[cfg]["common_rise_note"] = (
                    f"knots from 700 kHz raised by {rise:+.2f} dB: the common radios' own part of the far rows read "
                    f"{before:+.2f} dB above the fitted common curve. The fit weights those rows down by the readout's "
                    "fixed error, so the curve followed the smoothness term there. Twins drawn from the common curve "
                    "read their far level back without a bias of that size (plain twin +1.37 / -0.31 dB at 433 / 915, "
                    "at own shares under 2 %), and a raise of +7.77 / +4.89 dB reads back within 0.4 dB of its "
                    "prediction (signal-generation-21's readout, 2026-11-19). SG_PNFS_COMMON_RISE=0 leaves it out.")
                print(f"  common curve raised by {rise:+.2f} dB from 700 kHz (common radios' far level was {before:+.2f} "
                      f"dB, now {st['common_radios_db']:+.2f}): 500k / 700k / 1M / 1.5M "
                      + " / ".join(f"{common[KNOTS_FS.index(f)]:.1f}" for f in (5e5, 7e5, 1e6, 1.5e6))
                      + f"; fall 0.5-1 MHz {(common[KNOTS_FS.index(1e6)] - common[I500]) / np.log10(2):.1f} dB/decade",
                      flush=True)
            for k, v in far.items():
                v["top_edge"] = edges[k]
                r_ = k.split("/")[0]
                v["decided_by"] = "three-run rule"
                if r_ in dec:
                    v["own"], v["decided_by"] = _dec_own(dec[r_]), "nine fresh runs (--far-decisions)"
                    if isinstance(dec[r_], dict) and FAR_LEVEL_ONLY:
                        v["fresh"] = {kk: dec[r_][kk] for kk in ("fresh_runs", "fresh_far_level_db", "fresh_z",
                                                                 "first_three_z") if kk in dec[r_]}
            c_far = float(np.median([v["mean"] for v in far.values()]))
            print(f"  far level (own part of the usable rows from {FAR_FROM / 1e3:g} kHz, dB re the common curve): "
                  f"median {c_far:+.2f}, common radios' median {st['common_radios_db']:+.2f} (the common curve's far "
                  f"misfit; the rule tests against it); pooled run scatter {st['pooled_run']:.3f}, per-radio operator "
                  f"part used {st['per_radio']:.3f}, common radios' spread beyond run noise {st['spread']:.3f} "
                  f"(fractions of the target, from {st['n_ref']} common radios)", flush=True)
            for k, v in sorted(far.items(), key=lambda kv: -abs(kv[1]["z"])):
                print(f"    {k.split('/')[0]:9} {v['mean']:+6.2f} dB ({v['re_common_radios']:+6.2f} re common radios) "
                      f"+- {v['err']:.2f}  z {v['z']:+6.1f} {v['band']:12} -> {'OWN' if v['own'] else 'common'} "
                      f"({v['decided_by']}) | upper-bound estimate z {v['z_estimate']:+6.1f} | 4 % in full z "
                      f"{v['z_full']:+6.1f} | own share {v['own_share']:.2f}, rows to "
                      f"{v['top_edge'] / 1e3:g} kHz, per run " + " ".join(f"{x:+.2f}" for x in v["runs"]), flush=True)
            far_doc[cfg]["far_rule"] = dict(
                rule=(f"from 700 kHz a radio keeps its own curve if its own part o of its usable sample-view rows "
                      f"from {FAR_FROM / 1e3:g} kHz differs from the common radios' (what the common curve puts "
                      f"there, c, times their median o / c) by z = (o - c') / sigma_o >= {FAR_Z_OWN:g} on the three "
                      f"fitted runs; {FAR_Z_TEST:g} <= |z| < {FAR_Z_OWN:g} goes to nine fresh runs, decided on those "
                      f"alone (|z| > {FAR_SIGMA:g}, same sign; decided_by); below, common. sigma_o = target x "
                      "sqrt(run^2 / n + per_radio^2), run = max(the common radios' pooled run scatter, the radio's "
                      "own), per_radio = the operator's per-radio error, measured as 0 on twins of six radios "
                      "(signal-generation-21, 2026-11-19). Knots above the radio's last usable row take its last own "
                      "knot plus the common curve's fall."),
                median_far_level_db=round(c_far, 2), common_radios_far_level_db=round(st["common_radios_db"], 2),
                pooled_run_scatter=round(st["pooled_run"], 4),
                per_radio_operator_part=round(st["per_radio"], 4),
                common_radios_spread_beyond_run_noise=round(st["spread"], 4), n_common_radios=st["n_ref"],
                radios={k.split("/")[0]: dict(far_level_db=round(v["mean"], 2),
                                              far_level_re_common_radios_db=round(v["re_common_radios"], 2),
                                              target_sum=v["t"], carried_sum=v["x"], common_sum=v["c"],
                                              run_scatter=round(v["s_run"], 4), err_db=round(v["err"], 2),
                                              z=round(v["z"], 2), band=v["band"], own_from_700k=v["own"],
                                              z_upper_bound_estimate=round(v["z_estimate"], 2),
                                              z_with_4pct_in_full=round(v["z_full"], 2),
                                              own_with_4pct_in_full=v["own_full"], decided_by=v["decided_by"],
                                              per_run_db=[round(float(x), 2) for x in v["runs"]],
                                              own_share=round(v["own_share"], 3),
                                              own_share_rows=[round(float(x), 3) for x in v["own_share_rows"]],
                                              rows_hz=[float(x) for x in v["rows"]], top_row_edge_hz=v["top_edge"])
                        for k, v in far.items()})
            if FAR_LEVEL_ONLY:
                far_doc[cfg]["far_rule"]["far_level_definition"] = (
                    f"far_level_re_common_radios_db = 10 log10(o / (m c)) over the radio's usable sample-view rows from "
                    f"{FAR_FROM / 1e3:g} kHz (0.85-1.1 MHz left out), o = target - (the radio's own fit below "
                    f"{FAR_FROM / 1e3:g} kHz + the per-run spur) through each run's M, c = what the common curve "
                    "(after any rise) puts there, both summed over the runs in the radio's sample view: the three "
                    "fitted runs (20 / 60 / 100), or twelve (with runs 10 / 30 / 35 / 40 / 45 / 50 / 55 / 70 / 90) for a "
                    "radio decided own on fresh runs; m = the common radios' median o / c on the three fitted runs. "
                    "far_offset_db (far_level_only) is the lift of the common shape from 700 kHz that makes the same "
                    "far level, measured against the radio's final curve (its final curve below 600 kHz carried up, "
                    "same runs), read 0; it starts from far_level_re_common_radios_db and differs from it where the "
                    "final near part differs from the free fit's. z and far_level_re_common_radios_db are on every run "
                    "in the radio's sample view (twelve for a radio decided on fresh runs); the decision of such a "
                    "radio (decided_by) was taken on the nine fresh runs alone, and deciding_z / deciding_far_level_db "
                    "are those figures (first_three_runs_z: the three fitted runs).")
            for k, v in far.items():
                r_ = k.split("/")[0]
                if v.get("fresh"):
                    # the figures the decision was taken on (nine fresh runs alone), next to the stored z / level,
                    # which are on every run in the radio's sample view (twelve for these radios)
                    far_doc[cfg]["far_rule"]["radios"][r_].update(
                        deciding_fresh_runs=v["fresh"].get("fresh_runs"),
                        deciding_far_level_db=v["fresh"].get("fresh_far_level_db"),
                        deciding_z=v["fresh"].get("fresh_z"), first_three_runs_z=v["fresh"].get("first_three_z"))
                if v["own"] and r_ in AUGUST_RADIOS:
                    far_doc[cfg]["far_rule"]["radios"][r_]["rests_on_one_session"] = (
                        "own far curve decided on the radio's August enrolment session alone, where the August radios "
                        f"read low as a group (note); --far-decisions {{\"{cfg}\": {{\"{r_}\": false}}}} puts it on "
                        "the common curve")
        for k in keys:
            r = k.split("/")[0]
            own = k in fast
            if tie is None and FAR_RULE:
                v = far.get(k)
                fk = ([j for j in range(I700, I1500 + 1) if KNOTS_FS[j] <= v["top_edge"] + 1.0]
                      if v is not None and v["own"] else [])
                if fk and max(fk) < I1500 and FAR_LEVEL_ONLY:
                    # rows short of 1.5 MHz fix one far level, not a shape (as for the common curve): the common far
                    # shape at the radio's measured far level. A free fit there follows the smoothness term, since
                    # the rows of a radio with a small own share are weighted down by the readout's fixed error
                    # (89_433 after the common rise: 30BF7C1 / 30ECBAD free far knots 9.3 / 9.5 dB below the common
                    # curve against measured far levels of +0.5 / -0.8 dB).
                    # start from the measured far level and iterate against the radio's final curve: the far level was
                    # measured with the free fit's part below 600 kHz carried up, the final curve's near part can differ
                    # (a radio common at 200-500 kHz takes the common knots there), and the carried part moves with it
                    lift = float(v["re_common_radios"])
                    ok_r = fitter.usable3(sview[r])
                    for _ in range(8):
                        common_r = np.array(common, float)
                        common_r[I700:] = common_r[I700:] + lift
                        lv = fitter.fit_parts(specs[k], sview[r], common_r, own, [])
                        p_c = far_parts(sview[r], col_nu, lv, lv, ok_r)
                        resid = float(10 * np.log10(max(p_c["t"].sum() - p_c["x"].sum(), 1e-3 * p_c["c"].sum())
                                                    / p_c["c"].sum()))
                        if abs(resid) < 0.02:
                            break
                        lift += resid
                    else:
                        lift -= resid                    # the lift the final curve was fitted with
                    far_txt = (f"the common shape at the radio's measured far level ({lift:+.2f} dB; its rows reach "
                               f"{v['top_edge'] / 1e3:g} kHz and fix one level)")
                    fk = []
                    desc = (f"200-500 kHz {'own' if own else 'common'}; from 700 kHz {far_txt}"
                            f" (far level {v['mean']:+.2f} +- {v['err']:.2f} dB)")
                    curves_level_only = True
                    far_doc[cfg]["far_rule"]["radios"][r].update(
                        far_level_only=True, far_offset_db=round(lift, 2),
                        far_offset_runs=len(sview[r]["per_run"]["T"]))
                else:
                    lv = fitter.fit_parts(specs[k], sview[r], common, own, fk)
                    curves_level_only = False
                if curves_level_only:
                    pass
                elif fk:
                    far_txt = (f"own to {KNOTS_FS[max(fk)] / 1e3:g} kHz, then "
                               + ("its own 1-1.5 MHz slope" if max(fk) == I1500 else "the common fall"))
                else:
                    far_txt = "common"
                desc = (f"200-500 kHz {'own' if own else 'common'}; from 700 kHz {far_txt}"
                        + (f" (far level {v['mean']:+.2f} +- {v['err']:.2f} dB)" if v is not None
                           else " (no usable rows from 600 kHz)"))
            elif tie is not None:
                # from the same knot as the radio's gain-89 treatment: 200 kHz for a common radio (the common curve's
                # first knot), 500 kHz for a fast one
                ref = np.array([x for _, x in curves[f"{r}/{tie}"]["curve"]])
                fast89 = curves[f"{r}/{tie}"].get("near_own", curves[f"{r}/{tie}"]["above_200k"].startswith("own"))
                # Plain tie, also for a radio below the common level: 30BF7A4 / 30BF7AB read below it at both gains
                # where both measure well (200-300 kHz, signal-generation-21, 2026-11-19); the free gain-77 level
                # above 300 kHz rests on own parts under 0.3 Pr and is not a gain measurement.
                lv = fitter.fit_tied(specs[k], sview[r], ref, n_own=I500 if fast89 else I_COMMON)
                desc = f"{tie}'s curve from {'500' if fast89 or not FAR_RULE else '200'} kHz up"
            else:
                lv = fitter.fit_tied(specs[k], sview[r], None if own else common)
                desc = "own" if own else "common"
            res = fitter.residuals(lv, specs[k], sview[r])
            per_run = []
            for T, M, sp in zip(sview[r]["per_run"]["T"], sview[r]["per_run"]["M"], sview[r]["per_run"]["sp"]):
                kk = fitter.usable3(sview[r])
                per_run.append(float(np.mean(10 * np.log10((M @ curve_fs(col_nu, lv) + sp)[kk] / T[kk]))))
            curves[k] = dict(curve=[[float(f), round(float(x), 2)] for f, x in zip(KNOTS_FS, lv)],
                             source='fit (fit_pn_curve_fs.py)', n_runs=specs[k]['n_runs'],
                             despurred=specs[k]['despur'],
                             resid_inburst_rms_db=round(float(np.sqrt(np.mean(res['in'] ** 2))), 3),
                             resid_inburst_var_db=round(float(res['vi'][0]), 3),
                             resid_path_db=[round(float(x), 3) for x in res['p']],
                             resid_wander_db=round(float(res['w'][0]), 3),
                             resid_sample_db=[round(float(x), 3) for x in res['s']],
                             resid_sample_per_run_mean_db=[round(x, 3) for x in per_run],
                             free_far_db=[round(float(x), 2) for x in free[k][N_LOW:]],
                             above_200k=desc + f" (level {lev[k].mean() - c_lev:+.2f} dB re common, run sd "
                                               f"{lev[k].std(ddof=1):.2f} dB)",
                             inburst_target=doc['curves'].get(k, {}).get('inburst_target'))
            if FAR_RULE:
                # a real curve has no step between 500 and 700 kHz; one appears where the near and far parts are
                # decided differently (own at 500 kHz, common from 700 kHz, or the other way round)
                # (a radio own on both sides falls more slowly than the common curve, so its offset grows there
                # without a step; only a radio decided differently on the two sides can have one)
                step = float((lv[I700] - common[I700]) - (lv[I500] - common[I500]))
                far_own = bool(far.get(k, {}).get("own", False)) if tie is None else None
                curves[k].update(near_own=bool(own), step_500_700k_db=round(step, 2))
                if far_own is not None and far_own != bool(own) and abs(step) > 2.0:
                    print(f"  STEP {k}: offset from the common curve changes by {step:+.1f} dB between 500 and "
                          "700 kHz", flush=True)
            print(f"  {k:16} in-burst rms {np.sqrt(np.mean(res['in'] ** 2)):.2f} dB, var {res['vi'][0]:+.2f}, "
                  f"path rms {np.sqrt(np.mean(res['p'] ** 2)):.2f}, wander {res['w'][0]:+.2f}, "
                  f"sample rms {np.sqrt(np.mean(res['s'] ** 2)):.2f} dB over {len(res['s'])} rows "
                  f"(per run {np.round(per_run, 2).tolist()}), {desc}, "
                  f"300 kHz {10 * np.log10(curve_fs(np.array([3e5]), lv)[0]):.1f} dB", flush=True)
        if not FAR_RULE:
            continue
        # how much of the curves rests on the assumed shape above F_ASSUMED
        rad = {k: np.array([x for _, x in curves[k]["curve"]]) for k in keys}
        base = {k: tail_power(lv_, None, 1e3) for k, lv_ in rad.items()}
        tp = {}
        for name, fall in zip(("as_fitted", "fall_35_db_per_decade", "flat"), TAIL_FALLS_DB_DEC):
            p = {k: tail_power(lv_, fall) for k, lv_ in rad.items()}
            sh = {k: p[k] / (base[k] - tail_power(lv_, None) + p[k]) for k, lv_ in rad.items()}
            tp[name] = dict(common_curve_rad2=tail_power(common, fall),
                            median_share_of_1k_to_2p5M=round(float(np.median(list(sh.values()))), 4),
                            max_share=round(float(max(sh.values())), 4),
                            max_share_radio=max(sh, key=sh.get).split("/")[0])
        far_doc[cfg]["common_fall_0p5_1MHz_db_per_decade"] = round(float(
            (common[KNOTS_FS.index(1e6)] - common[I500]) / np.log10(2)), 1)
        far_doc[cfg]["common_fall_note"] = (
            "from the 500 kHz knot to the 1 MHz knot. The far rows fix the common level over 600 kHz-1.15 MHz, one "
            "number; the slope between 700 kHz and 1 MHz is the smoothness term's, and a rise moves every knot from "
            "700 kHz by the same amount, so this fall is not a measured shape.")
        far_doc[cfg]["above_1p15MHz"] = dict(
            note=("above 1.15 MHz the common shape is an assumption: no radio near the common level has usable "
                  "sample-view rows there. Phase power from 1.15 to 2.5 MHz under three falls from each curve's "
                  "1.15 MHz level, and its share of the curve's power from 1 kHz to 2.5 MHz."),
            **tp)
        print(f"  above 1.15 MHz (assumed shape), share of 1 kHz-2.5 MHz phase power, median / max over radios: "
              + "; ".join(f"{n} {v['median_share_of_1k_to_2p5M']:.2%} / {v['max_share']:.2%} ({v['max_share_radio']})"
                          for n, v in tp.items()), flush=True)

    if a.write and curves:
        out = {k: doc[k] for k in doc if k not in ("curves", "fit_adjustments")}
        out.update(drawn_at="sample_rate",
                   interpolation="linear in dB against log10(f) between knots; drawn at the sample rate (5 MHz) "
                                 "as ONE continuous process per run (synth_dataset.py --pn-sample-rate)",
                   what_it_is="ONE phase-noise curve per radio/config, 1.5 Hz to 2.5 MHz, for --pn-sample-rate: "
                              "fitted jointly to the path view, the in-burst symbol view and the sample-rate "
                              "burst-to-burst view (fit_pn_curve_fs.py). "
                              + ("At 200-500 kHz the radios whose level stands off the config's common level keep "
                                 "their own knots, the rest take the common curve's. From 700 kHz a radio keeps its "
                                 "own curve only where its far level stands off the common curve by more than twice "
                                 "its error, and no radio has a value of its own above its last usable row; above "
                                 "1.15 MHz the common shape is an assumption (far_shape)." if FAR_RULE else
                                 "Above 200 kHz the radios whose level stands off the config's common level keep "
                                 "their own curve; the rest share the common curve from 200 kHz up (far_shape)."),
                   fit_method="analysis_scripts/fit_pn_curve_fs.py (docstring)",
                   far_shape=far_doc,
                   fit_adjustments=doc.get("fit_adjustments"),
                   curves={k: curves[k] for k in sorted(curves)})
        Path(a.write).write_text(json.dumps(out, indent=1))
        print(f"wrote {a.write}")


if __name__ == '__main__':
    main()
