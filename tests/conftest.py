"""Session-wide BLAS thread pinning and environment fingerprinting for byte-parity tests."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

BLAS_THREAD_ENV_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
PINNED_BLAS_THREADS = 1
REGENERATE_CMD = "python tests/tools/regenerate_parity.py"

# Capture whether numpy was already imported before conftest could pin BLAS threads,
# then force a deterministic BLAS thread count before any test imports numpy.
_NUMPY_IMPORTED_BEFORE_CONFTEST = "numpy" in sys.modules
for _var in BLAS_THREAD_ENV_VARS:
    os.environ[_var] = str(PINNED_BLAS_THREADS)


def parity_fingerprint(blas_threads: int = PINNED_BLAS_THREADS) -> dict[str, Any]:
    """Return the NumPy/BLAS environment fingerprint stored alongside parity fixtures.

    Float32 bytes depend on the BLAS kernel chosen at run time and on NumPy's SIMD loops,
    not only on the build, so both run-time values are part of the fingerprint.
    """
    import numpy as np

    def _blas_runtime_core():
        """OpenBLAS kernel selected at run time (DYNAMIC_ARCH), or None if not OpenBLAS."""
        import ctypes

        paths = []
        try:
            with open("/proc/self/maps", encoding="utf-8") as fh:
                for line in fh:
                    path = line.split()[-1] if line.strip() else ""
                    if "openblas" in path.lower() and path not in paths:
                        paths.append(path)
        except OSError:
            pass
        libs = Path(np.__file__).resolve().parent.parent / "numpy.libs"
        paths += [str(p) for p in sorted(libs.glob("*openblas*")) if str(p) not in paths]
        for path in paths:
            try:
                lib = ctypes.CDLL(path)
            except OSError:
                continue
            for sym in (
                "scipy_openblas_get_corename64_",
                "scipy_openblas_get_corename",
                "openblas_get_corename64_",
                "openblas_get_corename",
            ):
                fn = getattr(lib, sym, None)
                if fn is not None:
                    fn.restype = ctypes.c_char_p
                    name = fn()
                    return name.decode() if name else None
        return None

    cfg = np.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    openblas_config = blas.get("openblas configuration")
    if not openblas_config:
        name = blas.get("name", "unknown")
        version = blas.get("version", "unknown")
        openblas_config = f"{name} {version}"
    return {
        "numpy_version": np.__version__,
        "openblas_configuration": openblas_config,
        "blas_runtime_core": _blas_runtime_core(),
        "simd_found": sorted(cfg.get("SIMD Extensions", {}).get("found", [])),
        "blas_threads": int(blas_threads),
    }


def _describe_mismatch(expected: dict[str, Any], actual: dict[str, Any]) -> str:
    keys = sorted(set(expected) | set(actual))
    return "; ".join(
        f"{k}: fixture={expected.get(k)!r} != current={actual.get(k)!r}"
        for k in keys
        if expected.get(k) != actual.get(k)
    )


@pytest.fixture(scope="session")
def require_parity_env() -> Callable[[dict[str, Any] | None], None]:
    """Return a validator that skips byte-parity tests on environment mismatch."""

    def _check(expected_env: dict[str, Any] | None) -> None:
        if _NUMPY_IMPORTED_BEFORE_CONFTEST:
            pytest.skip(
                "numpy was already imported before tests/conftest.py could pin BLAS threads "
                f"to {PINNED_BLAS_THREADS}; re-run pytest without pre-importing numpy."
            )
        actual = parity_fingerprint()
        if not isinstance(expected_env, dict) or expected_env != actual:
            detail = (
                "fixture is missing an environment fingerprint"
                if not isinstance(expected_env, dict)
                else _describe_mismatch(expected_env, actual)
            )
            pytest.skip(
                f"Byte-parity environment mismatch ({detail}). "
                f"Regenerate fixtures for this environment with: {REGENERATE_CMD}"
            )

    return _check
