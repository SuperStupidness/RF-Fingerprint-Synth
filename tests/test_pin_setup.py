"""pin_setup: the setup a stored md5 holds on, and the skip on any other (2026-12-11).

Named inputs and expected outputs:
  1 the three records (regression_hashes.json, multi_session_hashes.json, test_rx_spur_default.PIN_SETUP) are one setup
    and name every part in pin_setup.KEYS
  2 mismatch(current()) is None; a record that differs in one part alone gives a reason naming that part, with the
    stored and the present value
  3 read at run time: a child process with NPY_DISABLE_CPU_FEATURES="AVX2 FMA3" reports numpy_simd without them (on a
    CPU that has them), and one with MKL_ENABLE_INSTRUCTIONS=SSE4_2 reports it in blas_env; either one is a mismatch
    python -m pytest -q tests/test_pin_setup.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

T = Path(__file__).resolve().parent
sys.path.insert(0, str(T))
import pin_setup  # noqa: E402
import test_rx_spur_default  # noqa: E402

RECORDS = {name: json.loads((T / name).read_text()) for name in ("regression_hashes.json", "multi_session_hashes.json")}
RECORDS["test_rx_spur_default.PIN_SETUP"] = test_rx_spur_default.PIN_SETUP


def test_records_name_one_setup():
    setups = {name: {k: r[k] for k in pin_setup.KEYS} for name, r in RECORDS.items()}
    first = next(iter(setups.values()))
    assert all(s == first for s in setups.values()), setups


def test_mismatch_names_the_part():
    here = pin_setup.current()
    assert pin_setup.mismatch(here) is None
    for k in pin_setup.KEYS:
        other = {"x": "1"} if k == "blas_env" else "other"
        reason = pin_setup.mismatch({**here, k: other})
        assert reason is not None and f"{k} {other!r} there, {here[k]!r} here" in reason, (k, reason)
        assert reason.count(" there, ") == 1, reason


def _child(**env):
    code = "import json, pin_setup; print(json.dumps(pin_setup.current()))"
    e = {k: v for k, v in os.environ.items() if k not in ("NPY_DISABLE_CPU_FEATURES", *pin_setup.BLAS_ENV)}
    r = subprocess.run([sys.executable, "-c", code], cwd=T, env=dict(e, **env), capture_output=True, text=True,
                       check=True)
    return json.loads(r.stdout)


def test_read_at_run_time():
    base = _child()
    if not {"AVX2", "FMA3"} <= set(base["numpy_simd"].split()):
        pytest.skip("this CPU has no AVX2 and FMA3 to switch off")
    off = _child(NPY_DISABLE_CPU_FEATURES="AVX2 FMA3")
    assert set(base["numpy_simd"].split()) - set(off["numpy_simd"].split()) == {"AVX2", "FMA3"}
    sse = _child(MKL_ENABLE_INSTRUCTIONS="SSE4_2")
    assert sse["blas_env"] == {"MKL_ENABLE_INSTRUCTIONS": "SSE4_2"} and base["blas_env"] == {}
    for child, part in ((off, "numpy_simd"), (sse, "blas_env")):
        assert [k for k in pin_setup.KEYS if child[k] != base[k]] == [part]
