"""examples/labelled_bursts.py, the example for machine-learning users (2026-12-06, ninth update).

Named inputs and expected outputs (TINY = 30BF779, 30BF7B6, 30ECB80 at 89_433, 2 runs of 4 bursts, seed 0):
  1 files per radio: _x.npy (8, BURST_LEN) complex64, _run.npy 1 1 1 1 2 2 2 2, _tx.npy (2, BURST_LEN) complex64,
    _txrun.npy 1 2; set.json lists the radios in serial order; load() gives x (24, BURST_LEN) complex64 and y int64,
    eight each of 0, 1, 2
  2 the spreads in set.json: sd = std over the 24 radios (ddof 0) of Re b, Im b and each radio's own curve level at
    1 kHz, computed here from profile_from_log
  3 bit for bit: each radio's bursts and transmitted bursts equal the fixed-slot cut of synth_run with
    default_rng([0, i]), i its place among the 24 radios, and the spec widened by 0.7 and 1 x those spreads, computed
    here without the example's functions; the three radios' run-1 iq_amp_db, iq_phase_deg, snr_db and phi0_rad differ
  4 --widen-pa 0 --widen-pn 0: the bursts equal synth_run with the spec as profile_from_log gives it
    python -m pytest -q tests/test_labelled_bursts.py
"""
import contextlib
import copy
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
sys.path.insert(0, str(G / "examples"))
import labelled_bursts as example  # noqa: E402
import synth_dataset as sd  # noqa: E402

TINY = ("30BF779", "30BF7B6", "30ECB80")
pytestmark = pytest.mark.slow        # 24 profiles (about 7 s) per example run


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """The 24 profiles at 89_433, and the tiny set made with the default widening and with none."""
    with contextlib.redirect_stdout(io.StringIO()):
        every = list(sd._radio_configs())
        profiles = {r: sd.profile_from_log(r, "89_433") for r in every}
        widened, plain = tmp_path_factory.mktemp("widened"), tmp_path_factory.mktemp("plain")
        example.main(["--tiny", "--out", str(widened / "set")])
        example.main(["--tiny", "--widen-pa", "0", "--widen-pn", "0", "--out", str(plain / "set")])
    return every, profiles, widened / "set", plain / "set"


def _spreads(profiles):
    b = np.array([complex(p["pa_b_re"], p["pa_b_im"]) for p, _ in profiles.values()])
    own = [p.get("pn_curve_fitted") or p["pn_curve"] for p, _ in profiles.values()]
    lv = [np.interp(3.0, np.log10([f for f, _ in c]), [v for _, v in c]) for c in own]
    # sd = k x std over the 24 radios, ddof 0 (the builder's --widen unit)
    return np.std(b.real), np.std(b.imag), np.std(lv)


def _expected(every, profiles, radio, k_pa, k_pn):
    prof, var = copy.deepcopy(profiles[radio])
    re_sd, im_sd, pn_sd = _spreads(profiles)
    if k_pa:
        var["pa_b_re"], var["pa_b_im"] = {"kind": "gauss", "sd": k_pa * re_sd}, {"kind": "gauss", "sd": k_pa * im_sd}
    if k_pn:
        var["pn_level_db"] = {"kind": "gauss", "sd": k_pn * pn_sd}
    rng, state, xs, txs, drawn = np.random.default_rng([0, every.index(radio)]), {}, [], [], []
    for _ in range(2):
        tx, rx, p = sd.synth_run(prof, var, rng, state, 4)
        xs.append(rx.reshape(4, sd.BURST_SPACING)[:, :sd.BURST_LEN])
        txs.append(tx[:sd.BURST_LEN])
        drawn.append(p)
    return np.concatenate(xs), np.stack(txs), drawn


def test_files_and_labels(made):
    _, _, out, _ = made
    s = json.loads((out / "set.json").read_text())
    assert s["radios"] == sorted(TINY)
    for r in TINY:
        x, tx = np.load(out / f"{r}_x.npy"), np.load(out / f"{r}_tx.npy")
        assert x.shape == (8, sd.BURST_LEN) and x.dtype == np.complex64
        assert tx.shape == (2, sd.BURST_LEN) and tx.dtype == np.complex64
        assert np.load(out / f"{r}_run.npy").tolist() == [1, 1, 1, 1, 2, 2, 2, 2]
        assert np.load(out / f"{r}_txrun.npy").tolist() == [1, 2]
    x, y = example.load(out)
    assert x.shape == (24, sd.BURST_LEN) and x.dtype == np.complex64 and y.dtype == np.int64
    assert np.bincount(y).tolist() == [8, 8, 8]


def test_spreads(made):
    _, profiles, out, _ = made
    sds = json.loads((out / "set.json").read_text())["between_radio_sd"]
    np.testing.assert_allclose([sds["pa_b_re"], sds["pa_b_im"], sds["pn_level_1k_db"]], _spreads(profiles),
                               rtol=1e-12)


@pytest.mark.parametrize("k", [(0.7, 1.0), (0.0, 0.0)])
def test_bit_for_bit(made, k):
    every, profiles, widened, plain = made
    out = widened if k[0] else plain
    first = []
    for r in TINY:
        x, tx, drawn = _expected(every, profiles, r, *k)
        assert np.array_equal(np.load(out / f"{r}_x.npy"), x), r
        assert np.array_equal(np.load(out / f"{r}_tx.npy"), tx), r
        if not k[0]:
            assert all(p["pa_b_re"] == profiles[r][0]["pa_b_re"] for p in drawn)
        first.append(drawn[0])
    for f in ("iq_amp_db", "iq_phase_deg", "snr_db", "phi0_rad"):
        assert len({p[f] for p in first}) == 3, f
