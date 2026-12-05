"""Regression: tiny fixed-seed runs of synth_dataset.py compared by md5 with regression_hashes.json.

Per case: the default run matches "current", and the opt-out flag restores "before_<date>"
(profile.json then also holds the opt-out's own key, which is dropped before comparing)."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy

G = Path(__file__).resolve().parents[1]
STORED = json.loads((Path(__file__).with_name("regression_hashes.json")).read_text())
CASES = STORED["cases"]


@pytest.fixture(autouse=True)
def _same_versions():
    if (np.__version__, scipy.__version__) != (STORED["numpy"], STORED["scipy"]):
        pytest.skip(f"hashes recorded with numpy {STORED['numpy']} / scipy {STORED['scipy']}; "
                    f"this is numpy {np.__version__} / scipy {scipy.__version__}")


def _json_md5(path, drop=None):
    """md5 of the JSON content (sorted keys, compact), so line endings do not matter; `drop` is a
    profile key that must be present and true, removed first."""
    d = json.loads(Path(path).read_text())
    if drop:
        assert d["profile"].pop(drop) is True
    return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()


def _check_reads(c):
    for f, want in c.get("reads", {}).items():
        got = hashlib.md5((G / f).read_bytes()).hexdigest()
        assert got == want, f"hashes recorded with {f} md5 {want}; it is now {got}"


def run_hashes(args, out, drop=None):
    """md5 of the one run's tx and rx sigmf-data, profile.json and ground_truth.json."""
    env = dict(os.environ, **STORED["env"])
    r = subprocess.run([sys.executable, str(G / "synth_dataset.py"), *STORED["common_args"], *args, "--out", str(out)],
                       check=False, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    (cfg,) = Path(out).iterdir()
    v = cfg / "run_001" / "valid"
    return {"tx": hashlib.md5(next(v.glob("4qam_srrc_syn_tx_*.sigmf-data")).read_bytes()).hexdigest(),
            "rx": hashlib.md5(next(v.glob("capture_*_combined.sigmf-data")).read_bytes()).hexdigest(),
            "profile": _json_md5(cfg / "profile.json", drop),
            "ground_truth": _json_md5(cfg / "ground_truth.json")}


def _before(c):
    (b,) = [v for k, v in c.items() if k.startswith("before_")]
    return b


@pytest.mark.parametrize("name", [n for n, c in CASES.items() if "current" in c])
def test_default_output(name, tmp_path):
    _check_reads(CASES[name])
    assert run_hashes(CASES[name]["args"], tmp_path) == CASES[name]["current"]


@pytest.mark.parametrize("name", [n for n, c in CASES.items() if "opt_out" in c])
def test_opt_out_restores_earlier_output(name, tmp_path):
    c = CASES[name]
    _check_reads(c)
    flag, key = c["opt_out"]
    assert run_hashes([*c["args"], flag], tmp_path, drop=key) == _before(c)


@pytest.mark.parametrize("name", [n for n, c in CASES.items() if "opt_out" in c])
def test_stored_change_is_rx_only(name):
    c, before = CASES[name], _before(CASES[name])
    assert (c["current"]["rx"] != before["rx"]) == c["output_changed"]
    assert {k: v for k, v in c["current"].items() if k != "rx"} == {k: v for k, v in before.items() if k != "rx"}


FUNCS = STORED["function_cases"]


def _lib_md5(c, **kw):
    """md5 of the bundled add_phase_noise output for a stored call."""
    sys.path.insert(0, str(G / "PA_modelling_with_GMP"))
    from cel_signal_gen_lib.impairments import hardware as hw
    assert Path(hw.__file__).resolve().is_relative_to(G.resolve())
    y = hw.add_phase_noise(np.ones(c["n"], complex), phase_noise_mask=[tuple(m) for m in c["phase_noise_mask"]],
                           sample_rate=c["sample_rate"], rng=np.random.default_rng(11), **kw)
    return hashlib.md5(y.tobytes()).hexdigest()


@pytest.mark.parametrize("name", list(FUNCS))
def test_function_output(name):
    assert _lib_md5(FUNCS[name]) == FUNCS[name]["current"]


@pytest.mark.parametrize("name", [n for n, c in FUNCS.items() if "opt_out" in c])
def test_function_opt_out_restores_earlier_output(name):
    c = FUNCS[name]
    assert _lib_md5(c, **{c["opt_out"]: True}) == c["before_2026_11_21"]
    assert (c["current"] != c["before_2026_11_21"]) == c["output_changed"]
