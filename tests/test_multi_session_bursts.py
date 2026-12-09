"""examples/multi_session_bursts.py, synthetic radios over several sessions (2026-12-09).

Named inputs and expected outputs (tiny = 3 radios x 2 sessions x 2 runs x 4 bursts, seed 0, at each of the four
configs, built once per config with 2 workers):
  P1  the tiny files' md5 equal tests/multi_session_hashes.json (set.json by its content without provenance); compared
      only on the numpy and scipy versions stored there, as tests/test_regression.py
  F   files: x (16, 6500) complex64 at unit data rms, run 1 1 1 1 2 2 2 2 3 .. 4, session 1 x 8 then 2 x 8, tx (4, 6500)
      complex64 with txrun 1 2 3 4, 4 truth rows per radio with run, session, j; set.json's md5 match the files; no .part file; set.json, plan.json and
      truth hold no absolute path
  P2  design, 50 radios x 2 sessions, each config: the fingerprint list and the movement sizes as written here (PA
      parts x the fleet sd, ddof 1); movement off, a radio's fingerprints are equal over its sessions;
      on, moved = (fp + session sd x z_common) + own sd x z_own (angle mod 2 pi), z = L e with L the Cholesky factor of
      the 24 radios' correlation (numpy, here) over the parts (the session part over the Im parts), e_common one per
      session for all its radios and distinct between sessions, sd of every e within 3 SE of 1 (SE from the truncated
      normal's kurtosis);
      session and own parts, nuisance and IQ the same with and without. Tiny at 89_433 without movement: every run's
      start burst and carrier offset, and its draws that are not fingerprints, equal those with movement
  P3  one session part per session, shared by its radios, distinct between sessions; own parts distinct per cell;
      nuisance = centre + session + own (spur phase mod 2 pi), written out here; the ISI shift's parts equal at all
      four configs, the other parts differ
  P4  another measured radio as the template: the same x, run, session and truth bytes, at each config
  P5  --runs 3: the first two runs of every (radio, session) equal the tiny set's, bursts and truth, at each config
  P6c cut(): a burst moved 125 samples off its slot is cut at the slot (recut 1); a burst the detector misses is cut at
      its slot (filled 1); either row is the slot's samples at unit data rms
  P8  stops: --tiny with a size; a finished set in --out; a stopped build of another plan; a non-empty --out without
      plan.json; too little disk; --bursts 761. --dry-run writes nothing
  P10 --workers 1 writes the same files as --workers 2
  P11 a build stopped after one radio and rerun equals the uninterrupted one; so does a folder whose radio lost its
      done.json, with a short x file and a stray .part file
  P12 joint normal, 20000 radios of each config (design only): means and covariance of the draws against the 24
      radios' (ties taken into the expected correlation), within family-wise limits at 1e-3; no cut (largest |z| of
      every part >= 3.5); the angle uniform; at 89_433 the fitted cubic 0.969 b + 2.171 b5 with the fleet's sd. Ties:
      the stored Pearson across configs within 3 (1 - r^2) / sqrt(n - 1), every other shared part uncorrelated
  P13 every key the design and the runs use (50 radios x 2 sessions, four configs): under a tag with keys of two
      lengths none is shorter than 4 words (numpy pads a shorter key with zeros, so [a, b, c] and [a, b, c, 0] were
      one stream: before the fix the 89_433 session SNR part was its ISI part / 20); distinct keys give distinct
      states and first draws
  P14 no two nuisances' session parts (20 sessions) or own parts (120 cells) correlate beyond |r| 0.9, at each config
  P15 noise budget, every run of a 50 x 2 x 20 design at each config: the noise synth_run makes from snr_db, leak and
      DC (its accounting written out, sum(h^2) of RX_FIR_TAIL as the chain's rx_fir is 'tail') equals the drawn noise
      SNR to 1e-9 relative and is never cut to its 1/1000 floor (before the fix about 21 % of 89_433 runs were)
  P16 from the bursts at 89_433 and 77_915, leak -45 dBc, carrier offset 0: the null tail's variance reads the drawn
      noise SNR within 0.3 dB at 40 and 50 dB, slope -1 within 0.3 dB per 10 dB
  P9  the script, this test and the doc lines name no private path
    python -m pytest -q tests/test_multi_session_bursts.py
"""
import contextlib
import hashlib
import io
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy
import scipy.stats

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
sys.path.insert(0, str(G / "examples"))
import multi_session_bursts as ms  # noqa: E402

pytestmark = pytest.mark.slow           # fleet reads (about 6 s per config) and 15 small builds: about 3 min
TINY = dict(n_radios=3, n_sessions=2, runs=2, bursts=4)
PINS = json.loads((Path(__file__).with_name("multi_session_hashes.json")).read_text())


def _build(out, config, **kw):
    args = dict(TINY, **{k: kw.pop(k) for k in list(kw) if k in TINY})
    with contextlib.redirect_stdout(io.StringIO()):
        return ms.build(config, out, seed=0, workers=kw.pop("workers", 2), **args, **kw)


def _set_md5(folder):
    d = json.loads((Path(folder) / "set.json").read_text())
    d.pop("provenance")
    return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()


def _files(folder, names=("x.npy", "run.npy", "session.npy", "tx.npy", "txrun.npy", "truth.json")):
    return {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(Path(folder).iterdir())
            if any(p.name.endswith("_" + n) for n in names)}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("ms")
    return {c: _build(root / c, c) for c in ms.CONFIGS}


@pytest.mark.parametrize("config", ms.CONFIGS)
def test_pins(tiny, config):
    if (np.__version__, scipy.__version__) != (PINS["numpy"], PINS["scipy"]):
        pytest.skip(f"hashes recorded with numpy {PINS['numpy']} / scipy {PINS['scipy']}; "
                    f"this is numpy {np.__version__} / scipy {scipy.__version__}")
    want = PINS["configs"][config]
    assert _files(tiny[config]) == want["files"]
    assert _set_md5(tiny[config]) == want["set"]


@pytest.mark.parametrize("config", ms.CONFIGS)
def test_files(tiny, config):
    out = tiny[config]
    s = json.loads((out / "set.json").read_text())
    assert s["radio_names"] == ["R00", "R01", "R02"] and not list(out.glob("*.part"))
    for r in s["radio_names"]:
        x = np.load(out / f"{r}_x.npy")
        assert x.shape == (16, ms.L) and x.dtype == np.complex64
        assert np.allclose(np.mean(np.abs(x[:, ms.DS:ms.DE].astype(np.complex128)) ** 2, 1), 1.0, atol=1e-5)
        assert np.load(out / f"{r}_run.npy").tolist() == [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4
        assert np.load(out / f"{r}_session.npy").tolist() == [1] * 8 + [2] * 8
        tx = np.load(out / f"{r}_tx.npy")
        assert tx.shape == (4, ms.L) and tx.dtype == np.complex64 and np.load(out / f"{r}_txrun.npy").tolist() == [1, 2, 3, 4]
        t = json.loads((out / f"{r}_truth.json").read_text())
        assert [(q["run"], q["session"], q["j"]) for q in t] == [(1, 1, 1), (2, 1, 2), (3, 2, 1), (4, 2, 2)]
    assert s["files_md5"] == {k: v for k, v in _files(out).items()}
    for p in [out / "set.json", out / "plan.json", *out.glob("*_truth.json")]:
        text = p.read_text()
        assert str(out) not in text and ":\\\\" not in text and ":/" not in text, p.name


def _kurt_se(n):
    """SE of an sd of n z values from the law z = N(0, 1) cut at +-2.5 / its sd: sqrt((kurtosis - 1) / (4 n))."""
    a = ms.MOVE_ZMAX
    phi = math.exp(-a * a / 2) / math.sqrt(2 * math.pi)
    k = (3 - 2 * phi * (a ** 3 + 3 * a) / math.erf(a / math.sqrt(2))) / ms.MOVE_ZSD ** 4
    return math.sqrt((k - 1) / (4 * n))


FP_LISTS = {"89_433": ["pa_b_re", "pa_b_im", "pa_b5_re", "pa_b5_im", "s5_re", "s5_im", "s5_env_re", "s5_env_im"],
            "89_915": ["pa_b_re", "pa_b_im"], "77_433": ["pa_b_re", "pa_b_im"], "77_915": []}
MOVE_WANT = {"89_433": (0.318, 0.36, 1.31, 2.22), "77_433": (0.284, 0.342, 0, 0.55), "89_915": (0.686, 0.533, 0, 2.08),
             "77_915": (0, 0, 0, 0.43)}      # PA Re, Im (x fleet sd, own), Im shared by the session, leak dB


@pytest.mark.parametrize("config", ms.CONFIGS)
def test_movement_design(config):
    off = ms.design(config, 50, 2, 0, move=False)
    on = ms.design(config, 50, 2, 0, move=True)
    own_sd, common_sd = on["move_sd"]["own"], on["move_sd"]["common"]
    assert list(ms.FP[config]) == FP_LISTS[config] + ["leak_dbc", "pn_1k_db", "leak_angle_rad"]
    re, im, im_c, leak = MOVE_WANT[config]
    for k in FP_LISTS[config]:
        f_sd = np.std(ms.fleet(config)["own"][k], ddof=1)
        assert own_sd[k] == pytest.approx((im if k.endswith("_im") else re) * f_sd, rel=1e-12)
        if im_c and k.endswith("_im"):
            assert common_sd[k] == pytest.approx(im_c * f_sd, rel=1e-12)
    assert (own_sd["leak_dbc"], own_sd["pn_1k_db"], own_sd["leak_angle_rad"]) == (leak, 0.14, math.radians(25))
    assert set(common_sd) == ({k for k in FP_LISTS[config] if k.endswith("_im")} if im_c else set())
    # the movement in the fleet's shape, written out: z = L e over the parts (L by numpy from the 24 radios' values),
    # the session part over the Im parts with their own L; the angle unmixed
    keys = [k for k in ms.FP[config] if k != "leak_angle_rad"]
    own_vals = np.array([ms.fleet(config)["own"][k] for k in keys])
    R = np.corrcoef(own_vals)
    Lo = np.linalg.cholesky(R)
    ci = [keys.index(k) for k in common_sd]
    Lc = np.linalg.cholesky(R[np.ix_(ci, ci)]) if ci else None
    for c0, c1 in zip(off["cells"], on["cells"]):
        assert {k: c0[k] for k in ("radio", "session", "iq", "common", "own", "nuisance")} == \
               {k: c1[k] for k in ("radio", "session", "iq", "common", "own", "nuisance")}
        base = on["radio_fp"][c1["radio"]]
        assert c0["fp"] == base
        eo, ec = c1["move"]["e_own"], c1["move"]["e_common"]
        zo = dict(eo, **dict(zip(keys, Lo @ np.array([eo[k] for k in keys]))))
        zc = dict(ec, **(dict(zip(common_sd, Lc @ np.array([ec[k] for k in common_sd]))) if ci else {}))
        for k, v in base.items():
            want = v + common_sd[k] * zc[k] if k in common_sd else v
            want = want + own_sd[k] * zo[k]
            if k == "leak_angle_rad":
                want %= 2 * math.pi
            assert c1["fp"][k] == pytest.approx(want, rel=0, abs=1e-9 * max(1.0, abs(v))), (k, c1["radio"])
    by_s = {}
    for c in on["cells"]:
        by_s.setdefault(c["session"], []).append(c["move"]["e_common"])
    assert all(z == zs[0] for zs in by_s.values() for z in zs) and by_s[1][0] != by_s[2][0]
    eo_all = [v for c in on["cells"] for v in c["move"]["e_own"].values()]
    assert abs(np.std(eo_all) - 1) <= 3 * _kurt_se(len(eo_all)), (np.std(eo_all), _kurt_se(len(eo_all)))
    assert max(abs(v) for v in eo_all) <= ms.MOVE_ZMAX / ms.MOVE_ZSD


def test_movement_off_keeps_runs(tiny, tmp_path):
    out = _build(tmp_path / "off", "89_433", move=False)
    keep = ("first_burst", "first_slot", "ref_ppm", "cp0_samp", "phi0_rad", "dc_phase_rad", "noise_snr_db",
            "isi_shift_khz", "iq_amp_db", "iq_phase_deg", "transient_level_deg", "rx_dc_frac", "pa_mod_phase_rad")
    for r in ("R00", "R01", "R02"):
        a = json.loads((tiny["89_433"] / f"{r}_truth.json").read_text())
        b = json.loads((out / f"{r}_truth.json").read_text())
        assert [{k: q[k] for k in keep} for q in a] == [{k: q[k] for k in keep} for q in b]
        assert [q["pa_b_re"] for q in a] != [q["pa_b_re"] for q in b]


def test_session_parts():
    ds = {c: ms.design(c, 6, 3, 0) for c in ms.CONFIGS}
    for c, d in ds.items():
        tab = ms.nuisance_table(c)
        by_s = {}
        for cell in d["cells"]:
            by_s.setdefault(cell["session"], []).append(cell)
            for k, (centre, _, _, _) in tab.items():
                v = centre + cell["common"][k] + cell["own"][k]
                assert cell["nuisance"][k] == (v % (2 * math.pi) if k == "spur_phase_rad" else v)
        for cells in by_s.values():
            assert all(x["common"] == cells[0]["common"] for x in cells)
        commons = [json.dumps(cs[0]["common"], sort_keys=True) for cs in by_s.values()]
        owns = [json.dumps(x["own"], sort_keys=True) for x in d["cells"]]
        assert len(set(commons)) == len(commons) and len(set(owns)) == len(owns)
    ref = ds["89_433"]["cells"]
    for c in ms.CONFIGS[1:]:
        for a, b in zip(ref, ds[c]["cells"]):
            assert a["common"]["isi_shift_khz"] == b["common"]["isi_shift_khz"]
            assert a["own"]["isi_shift_khz"] == b["own"]["isi_shift_khz"]
            assert all(a["common"][k] != b["common"][k] and a["own"][k] != b["own"][k] for k in ms.NUISANCE_KEYS)


@pytest.mark.parametrize("config", ms.CONFIGS)
def test_template_independent(tiny, tmp_path, config):
    other = ms.fleet(config)["radios"][7]
    out = _build(tmp_path / "t", config, template=other)
    assert json.loads((out / "set.json").read_text())["template"] == other
    assert _files(out) == _files(tiny[config])


@pytest.mark.parametrize("config", ms.CONFIGS)
def test_prefix(tiny, tmp_path, config):
    out = _build(tmp_path / "p", config, runs=3)
    for r in ("R00", "R01", "R02"):
        a, b = np.load(tiny[config] / f"{r}_x.npy"), np.load(out / f"{r}_x.npy")
        ta = json.loads((tiny[config] / f"{r}_truth.json").read_text())
        tb = json.loads((out / f"{r}_truth.json").read_text())
        for s in (1, 2):
            for j in (1, 2):
                ia, ib = (s - 1) * 2 + j - 1, (s - 1) * 3 + j - 1
                assert np.array_equal(a[ia * 4:(ia + 1) * 4], b[ib * 4:(ib + 1) * 4]), (r, s, j)
                qa, qb = dict(ta[ia]), dict(tb[ib])
                assert qa.pop("run") == ia + 1 and qb.pop("run") == ib + 1 and qa == qb


def test_cut_slots():
    prof, var = ms.cell_profile(ms._fleet_profiles("89_433")[1][0], "89_433",
                                ms.design("89_433", 1, 1, 0)["cells"][0])
    with contextlib.redirect_stdout(io.StringIO()):
        tx, rx, _ = ms.sd.synth_run(prof, var, np.random.default_rng(3), {}, 6)
    S, L = ms.sd.BURST_SPACING, ms.L
    b0, slots0, n0 = ms.cut(rx, tx, 4)
    assert n0["recut_bursts"] == n0["filled_bursts"] == 0 and len(slots0) == 4
    k = slots0[1]
    moved = np.array(rx, copy=True)                          # burst k 125 samples late, kept inside its slot
    moved[k * S:k * S + 125] = 0
    moved[k * S + 125:(k + 1) * S] = rx[k * S:(k + 1) * S - 125]
    gone = np.array(rx, copy=True)
    gone[k * S:(k + 1) * S] = 1e-6 * np.random.default_rng(0).standard_normal(S)
    for y, key in ((moved, "recut_bursts"), (gone, "filled_bursts")):
        b, slots, n = ms.cut(y, tx, 4)
        assert n[key] == 1 and slots == slots0
        seg = np.asarray(y[k * S:k * S + L], np.complex128)
        assert np.array_equal(b[1], (seg / np.sqrt(np.mean(np.abs(seg[ms.DS:ms.DE]) ** 2))).astype(np.complex64))
        assert np.array_equal(b[[0, 2, 3]], b0[[0, 2, 3]])


def test_stops(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="not both"):
        ms.main(["--tiny", "--radios", "5", "--out", str(tmp_path / "a")])
    with pytest.raises(SystemExit, match="at most 760"):
        ms.main(["--bursts", "761", "--out", str(tmp_path / "a"), "--dry-run"])
    with contextlib.redirect_stdout(io.StringIO()):
        ms.main(["--tiny", "--dry-run", "--out", str(tmp_path / "dry")])
    assert not (tmp_path / "dry").exists()
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "other.txt").write_text("x")
    with pytest.raises(SystemExit, match="not empty"):
        _build(tmp_path / "busy", "77_915")
    (tmp_path / "plan").mkdir()
    (tmp_path / "plan" / "plan.json").write_text(json.dumps({"seed": 1}))
    with pytest.raises(SystemExit, match="another plan"):
        _build(tmp_path / "plan", "77_915")
    (tmp_path / "done").mkdir()
    (tmp_path / "done" / "set.json").write_text("{}")
    with pytest.raises(SystemExit, match="finished set"):
        _build(tmp_path / "done", "77_915")
    monkeypatch.setattr(ms, "_free_bytes", lambda p: 1000)
    with pytest.raises(SystemExit, match="needs about"):
        _build(tmp_path / "full", "77_915")
    assert not (tmp_path / "full").exists()
    help_text = io.StringIO()
    with contextlib.redirect_stdout(help_text), pytest.raises(SystemExit):
        ms.main(["--help"])
    assert "hidden per run" in help_text.getvalue()


def test_workers(tiny, tmp_path):
    out = _build(tmp_path / "w1", "89_433", workers=1)
    assert _files(out) == _files(tiny["89_433"]) and _set_md5(out) == _set_md5(tiny["89_433"])


def test_resume(tiny, tmp_path):
    ref = tiny["89_915"]
    with pytest.raises(RuntimeError, match="stopped after 1"):
        _build(tmp_path / "r", "89_915", workers=1, stop_after=1)
    done = sorted(p.name for p in (tmp_path / "r").glob("*.done.json"))
    assert done == ["R00.done.json"] and not (tmp_path / "r" / "set.json").exists()
    (tmp_path / "r" / "R01_x.npy.part").write_bytes(b"left by a stopped worker")
    _build(tmp_path / "r", "89_915")
    assert _files(tmp_path / "r") == _files(ref) and _set_md5(tmp_path / "r") == _set_md5(ref)
    assert not list((tmp_path / "r").glob("*.part"))
    cut = tmp_path / "c"
    shutil.copytree(ref, cut)
    (cut / "set.json").unlink()
    (cut / "R01.done.json").unlink()
    (cut / "R01_x.npy").write_bytes((cut / "R01_x.npy").read_bytes()[:1000])
    (cut / "R01_truth.json.part").write_bytes(b"{")
    _build(cut, "89_915")
    assert _files(cut) == _files(ref) and _set_md5(cut) == _set_md5(ref)


N_JOINT = 20000


def _family_z(n_tests, alpha=1e-3):
    """Two-sided normal limit for n_tests checks at family-wise alpha (Bonferroni)."""
    return float(scipy.stats.norm.isf(alpha / (2 * n_tests)))


def _fleet_moments(config):
    keys = ms.fleet(config)["keys"]
    own = np.array([ms.fleet(config)["own"][k] for k in keys])           # parts x 24 radios
    S = np.cov(own, ddof=1)
    sd = np.sqrt(np.diag(S))
    return keys, own, own.mean(1), sd, S / np.outer(sd, sd)


@pytest.fixture(scope="module")
def joint():
    return {c: [ms.radio_fp(0, i, c) for i in range(N_JOINT)] for c in ms.CONFIGS}


@pytest.mark.parametrize("config", ms.CONFIGS)
def test_joint_normal(joint, config):
    """P12: 20 000 radios of the config (design only). The draws' means and covariance match the 24 radios' (a tied
    part's correlations inside the config times sqrt(1 - r^2), two tied parts' r1 r2 R_anchor + sqrt(1 - r1^2)
    sqrt(1 - r2^2) R), each within a family-wise limit at 1e-3 (SE of a covariance (s_ii s_jj + s_ij^2) / n); the normal
    is not cut (largest |z| of every part at least 3.5); the start angle is uniform (KS p > 1e-3); at 89_433 the cubic
    a reader fits, 0.969 b + 2.171 b5 (the reader's direction as measured on one set, review 2026-12-09), has the fleet's
    sd within 3 SE (sd / sqrt(2 (n - 1)))."""
    keys, own, mu, sd, R = _fleet_moments(config)
    tie, Rexp = ms.ties(config), R.copy()
    for a, ka in enumerate(keys):
        for b, kb in enumerate(keys):
            ta, tb = tie.get(ka), tie.get(kb)
            if a == b or not (ta or tb):
                continue
            sa = math.sqrt(1 - ta["pearson"] ** 2) if ta else 1.0
            sb = math.sqrt(1 - tb["pearson"] ** 2) if tb else 1.0
            Rexp[a, b] = sa * sb * R[a, b]
            if ta and tb:
                ak, _, _, _, RA = _fleet_moments(ta["anchor"])
                Rexp[a, b] += ta["pearson"] * tb["pearson"] * RA[ak.index(ka), ak.index(kb)]
    Sexp = Rexp * np.outer(sd, sd)
    X = np.array([[v[k] for k in keys] for v in joint[config]]).T
    n = X.shape[1]
    zf = _family_z(len(keys) + len(keys) * (len(keys) + 1) // 2)
    assert np.all(np.abs(X.mean(1) - mu) <= zf * sd / math.sqrt(n)), (X.mean(1) - mu) / (sd / math.sqrt(n))
    se = np.sqrt((np.outer(np.diag(Sexp), np.diag(Sexp)) + Sexp ** 2) / n)
    dev = np.abs(np.cov(X, ddof=1) - Sexp) / se
    assert dev.max() <= zf, (dev.max(), zf)
    assert np.all(np.max(np.abs((X - mu[:, None]) / sd[:, None]), 1) >= 3.5)
    angle = np.array([v["leak_angle_rad"] for v in joint[config]]) / (2 * math.pi)
    assert scipy.stats.kstest(angle, "uniform").pvalue > 1e-3
    if config == "89_433":
        w = np.zeros(len(keys))
        w[keys.index("pa_b_re")], w[keys.index("pa_b5_re")] = 0.969, 2.171
        s_fleet, s_draw = np.std(w @ own, ddof=1), np.std(w @ X, ddof=1)
        assert abs(s_draw - s_fleet) <= 3 * s_fleet / math.sqrt(2 * (n - 1)), (s_draw, s_fleet)


def test_ties(joint):
    """The tied parts across configs have the stored Pearson within 3 (1 - r^2) / sqrt(n - 1); every other part shared
    by two configs is uncorrelated within a family-wise limit at 1e-3."""
    n, tied, untied = N_JOINT, {(c, k): a for c, k, a in ms.TIES}, []
    for c, k, a in ms.TIES:
        r = ms.ties(c)[k]["pearson"]
        got = np.corrcoef([v[k] for v in joint[a]], [v[k] for v in joint[c]])[0, 1]
        assert abs(got - r) <= 3 * (1 - r * r) / math.sqrt(n - 1), (c, k, got, r)
    for i, a in enumerate(ms.CONFIGS):
        for b in ms.CONFIGS[i + 1:]:
            untied += [(a, b, k) for k in ms.FP[a] if k in ms.FP[b] and tied.get((b, k)) != a]
    zf = _family_z(len(untied))
    for a, b, k in untied:
        got = np.corrcoef([v[k] for v in joint[a]], [v[k] for v in joint[b]])[0, 1]
        assert abs(got) <= zf / math.sqrt(n - 1), (a, b, k, got)


def test_stream_keys(tmp_path, monkeypatch):
    """Every key the design and the runs use (50 radios x 2 sessions, one run of one burst per cell, four configs):
    under a tag with keys of two lengths none is shorter than 4 words (numpy pads a shorter key with zeros), and the
    distinct keys give distinct SeedSequence states and distinct first draws."""
    real, seen = np.random.default_rng, []

    def record(*a, **k):
        key = a[0] if a else k.get("seed")
        if isinstance(key, list) and len(key) > 1 and key[1] in ms.TAGS.values():
            seen.append(tuple(key))
        return real(*a, **k)
    monkeypatch.setattr(np.random, "default_rng", record)
    for c in ms.CONFIGS:
        d = ms.design(c, 50, 2, 0)
        tpl = ms._fleet_profiles(c)[1][0]
        for i, r in enumerate(d["radios"]):
            cells = [x for x in d["cells"] if x["radio"] == r]
            (tmp_path / c).mkdir(exist_ok=True)
            with contextlib.redirect_stdout(io.StringIO()):
                ms._radio_job((str(tmp_path / c), r, i, c, cells, tpl, 0, 1, 1, False, True))
    monkeypatch.setattr(np.random, "default_rng", real)
    keys = sorted(set(seen))
    for tag in ms.TAGS.values():
        lengths = {len(k) for k in keys if k[1] == tag}
        assert len(lengths) <= 1 or min(lengths) >= 4, (tag, lengths)
    assert {k[1] for k in keys} == set(ms.TAGS.values())
    states = {tuple(np.random.SeedSequence(list(k)).generate_state(4).tolist()) for k in keys}
    firsts = {float(np.random.default_rng(list(k)).uniform()) for k in keys}
    assert len(states) == len(firsts) == len(keys), (len(keys), len(states), len(firsts))


@pytest.mark.parametrize("config", ms.CONFIGS)
def test_parts_not_proportional(config):
    """No two nuisances' session parts (over 20 sessions), nor own parts (over 120 cells), follow each other."""
    d, tab = ms.design(config, 6, 20, 0), ms.nuisance_table(config)
    for which, col, cells in (("common", 1, [c for c in d["cells"] if c["radio"] == "R00"]), ("own", 2, d["cells"])):
        u = {k: np.array([(c[which][k] + tab[k][col]) / (2 * tab[k][col]) for c in cells]) for k in tab}
        names = list(u)
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                ua, ub = u[names[a]], u[names[b]]
                assert abs(np.corrcoef(ua, ub)[0, 1]) < 0.9, (which, names[a], names[b])


@pytest.mark.parametrize("config", ms.CONFIGS)
def test_noise_budget(config):
    """Every run of a 50 x 2 x 20 design: the noise synth_run makes (its accounting, written out here) equals the drawn
    noise to 1e-9 relative and is never cut to its floor."""
    d, tpl = ms.design(config, 50, 2, 0), ms._fleet_profiles(config)[1][0]
    tail_retain = float(np.sum(ms.sd._setting("RX_FIR_TAIL") ** 2))        # the chain's rx_fir is 'tail'
    for cell in d["cells"]:
        prof, var = ms.cell_profile(tpl, config, cell)
        assert prof["rx_fir"] == "tail" and ms.noise_retain(prof) == tail_retain
        for leak, noise in ms.run_levels(0, config, d["radios"].index(cell["radio"]), cell, 20):
            ms.set_run_levels(prof, var, leak, noise)
            tot = 10 ** (-prof["snr_db"] / 10) / tail_retain
            eff = tot - 10 ** (prof["lo_leak_dbc"] / 10) - prof["rx_dc_frac"] ** 2
            assert eff * tail_retain == pytest.approx(10 ** (-noise / 10), rel=1e-9) and eff > tot * 1e-3
            assert prof["lo_leak_dbc"] == leak and var["snr_db"]["mu"] == prof["snr_db"]


@pytest.mark.parametrize("config", ["89_433", "77_915"])
def test_tail_noise(config):
    """From the bursts, leak at -45 dBc (above the noise at 50 dB, where the whole-tail reading cut the noise) and the
    carrier offset at 0 (the leak then stands still in the tail, so each burst's tail mean takes it off): the null
    tail's variance reads the drawn noise SNR within 0.3 dB at 40 and 50 dB, and the two differ by 10 dB within 0.3
    (slope -1)."""
    cell, tpl = ms.design(config, 1, 1, 0)["cells"][0], ms._fleet_profiles(config)[1][0]
    got = {}
    for noise in (40.0, 50.0):
        prof, var = ms.cell_profile(tpl, config, cell)
        prof["ref_ppm"], var["ref_ppm"] = 0.0, {"kind": "fixed"}
        ms.set_run_levels(prof, var, -45.0, noise)
        with contextlib.redirect_stdout(io.StringIO()):
            tx, rx, _ = ms.sd.synth_run(prof, var, np.random.default_rng(1), {}, 22)
        tail = ms.cut(rx, tx, 20)[0].astype(np.complex128)[:, ms.DE + 150:ms.L - 50]
        got[noise] = 10 * np.log10(np.mean(np.abs(tail - tail.mean(1, keepdims=True)) ** 2))
        assert abs(got[noise] + noise) <= 0.3, (noise, got[noise])
    assert abs(got[50.0] - got[40.0] + 10) <= 0.3, got


def test_load(tiny):
    x, y, s, r = ms.load(tiny["77_433"], ["R02"])
    assert x.shape == (16, ms.L) and set(y.tolist()) == {2} and s.tolist() == [1] * 8 + [2] * 8 and r[-1] == 4


def test_no_private_path():
    bad = ["D" + ":/", "D" + ":\\", "re" + "view/", "generalisation" + "_work", "analysis" + "_scripts", "held" + "out",
           "build_burst" + "_dataset", "build_crossed" + "_set", "vngu" + "6249", "One" + "Drive"]
    texts = {"script": (G / "examples" / "multi_session_bursts.py").read_text(encoding="utf-8"),
             "test": Path(__file__).read_text(encoding="utf-8")}
    readme = (G / "README.md").read_text(encoding="utf-8")
    texts["README"] = "\n".join(ln for ln in readme.splitlines() if "multi_session_bursts" in ln)
    log = (G / "CHANGELOG.md").read_text(encoding="utf-8")
    texts["CHANGELOG"] = "\n".join(ln for ln in log.splitlines() if "multi_session" in ln)
    for name, text in texts.items():
        for b in bad:
            assert b not in text, (name, b)
