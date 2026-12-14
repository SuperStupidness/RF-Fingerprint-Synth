"""The setup a stored md5 holds on, and the skip on any other (2026-12-11).

The last bits depend on more than the numpy and scipy versions. On the machine the md5 were checked on, switching off
numpy's AVX2 paths (NPY_DISABLE_CPU_FEATURES="AVX2 FMA3") or holding MKL to SSE4.2 (MKL_ENABLE_INSTRUCTIONS=SSE4_2)
each changed 52 of the 67 stored runs. A record therefore names the versions, the BLAS numpy and scipy were built
with, the SIMD paths numpy takes on this CPU, and the environment variables that set the BLAS kernels. The kernel level
the BLAS picks by itself from the CPU cannot be read here; the skip reason says so."""
import os

import numpy as np
import pytest
import scipy

BLAS_ENV = ("MKL_ENABLE_INSTRUCTIONS", "MKL_CBWR", "MKL_DEBUG_CPU_TYPE", "OPENBLAS_CORETYPE")
KEYS = ("numpy", "scipy", "numpy_blas", "scipy_blas", "numpy_simd", "blas_env")


def _blas(mod) -> str:
    try:
        b = mod.show_config(mode="dicts")["Build Dependencies"]["blas"]
    except Exception:                       # numpy before 1.26, scipy before 1.11: no dict form
        return "unknown"
    return f"{b.get('name')} {b.get('version')}"


def _simd() -> str:
    try:
        try:
            from numpy._core import _multiarray_umath as m
        except ImportError:                 # numpy 1.x
            from numpy.core import _multiarray_umath as m
        return " ".join(k for k in (*m.__cpu_baseline__, *m.__cpu_dispatch__) if m.__cpu_features__.get(k))
    except (ImportError, AttributeError):   # a numpy without the feature table: a skip, not an error
        return "unknown"


def current() -> dict:
    return dict(numpy=np.__version__, scipy=scipy.__version__, numpy_blas=_blas(np), scipy_blas=_blas(scipy),
                numpy_simd=_simd(), blas_env={k: os.environ[k] for k in BLAS_ENV if k in os.environ})


def mismatch(recorded: dict) -> "str | None":
    """None on the recorded setup, else the reason to skip, naming each part that differs."""
    here = current()
    diff = [k for k in KEYS if recorded.get(k) != here[k]]
    if not diff:
        return None
    return ("md5 stored for another setup: " + "; ".join(f"{k} {recorded.get(k)!r} there, {here[k]!r} here"
                                                        for k in diff)
            + ". Not compared: the kernel level the BLAS picks from the CPU (AVX2 where the md5 were stored)")


def skip_unless_recorded(recorded: dict) -> None:
    reason = mismatch(recorded)
    if reason:
        pytest.skip(reason)
