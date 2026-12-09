"""Regression: tiny fixed-seed runs of synth_dataset.py compared by md5 with regression_hashes.json.

Per case: the default run matches "current", and "before_<date>" is restored by every opt-out dated on or after that
date (profile.json then also holds each opt-out's own key, which is dropped before comparing). "records" names profile
keys that an update dated on or after that date added without a flag; they are dropped too, where present. "changes"
names, per date, the parts that differ between that state and the next later one."""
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


def _json_md5(path, drop=(), records=()):
    """md5 of the JSON content (sorted keys, compact), so line endings do not matter; `drop`: profile
    keys (one name or several) that must be present and true, removed first; `records`: profile keys removed where
    present (true where present)."""
    d = json.loads(Path(path).read_text())
    for k in ([drop] if isinstance(drop, str) else drop):
        assert d["profile"].pop(k) is True, k
    for k in records:
        assert d["profile"].pop(k, True) is True, k
    return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()


def _check_reads(c):
    """md5 of each data file the case reads, its CRLF read as LF: git stores LF, a Windows checkout may hold CRLF."""
    for f, want in c.get("reads", {}).items():
        got = hashlib.md5((G / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        assert got == want, f"hashes recorded with {f} md5 {want}; it is now {got}"


def run_hashes(args, out, drop=(), records=()):
    """md5 of the one run's tx and rx sigmf-data, profile.json and ground_truth.json."""
    env = dict(os.environ, **STORED["env"])
    r = subprocess.run([sys.executable, str(G / "synth_dataset.py"), *STORED["common_args"], *args, "--out", str(out)],
                       check=False, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    (radio,) = Path(out).iterdir()                  # <out>/<radio>/<config> since the ninth update of 2026-12-06
    (cfg,) = radio.iterdir()
    v = cfg / "run_001" / "valid"
    return {"tx": hashlib.md5(next(v.glob("4qam_srrc_syn_tx_*.sigmf-data")).read_bytes()).hexdigest(),
            "rx": hashlib.md5(next(v.glob("capture_*_combined.sigmf-data")).read_bytes()).hexdigest(),
            "profile": _json_md5(cfg / "profile.json", drop, records),
            "ground_truth": _json_md5(cfg / "ground_truth.json")}


def _dates(c):
    """The case's before_<date> states, oldest first, as "YYYY-MM-DD"."""
    return sorted(k[len("before_"):].replace("_", "-") for k in c if k.startswith("before_"))


def _state(c, date):
    return c["before_" + date.replace("-", "_")]


# one gain-89 and one gain-77 case in the fast set; every case and every earlier state with -m slow (about 1.5 s a run)
FAST = ("default_3_bursts", "default_77_433_3_bursts")


@pytest.mark.parametrize("name", [n if n in FAST else pytest.param(n, marks=pytest.mark.slow)
                                  for n, c in CASES.items() if "current" in c])
def test_default_output(name, tmp_path):
    _check_reads(CASES[name])
    assert run_hashes(CASES[name]["args"], tmp_path) == CASES[name]["current"]


@pytest.mark.slow
@pytest.mark.parametrize("name,date", [(n, d) for n, c in CASES.items() for d in _dates(c)])
def test_opt_outs_restore_earlier_output(name, date, tmp_path):
    c = CASES[name]
    _check_reads(c)
    oo = [(flag, key) for d, flag, key in c["opt_outs"] if d >= date]
    rec = [key for d, key in c.get("records", []) if d >= date]
    assert run_hashes([*c["args"], *(f for f, _ in oo)], tmp_path, drop=[k for _, k in oo],
                      records=rec) == _state(c, date)


@pytest.mark.parametrize("name", [n for n, c in CASES.items() if _dates(c)])
def test_stored_changes(name):
    c = CASES[name]
    states = [_state(c, d) for d in _dates(c)] + [c["current"]]
    assert sorted(c["changes"]) == _dates(c)
    for d, a, b in zip(_dates(c), states, states[1:]):
        assert sorted(k for k in a if a[k] != b[k]) == sorted(c["changes"][d]), d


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
