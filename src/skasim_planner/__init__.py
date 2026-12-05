"""skasim-planner: fast radio interferometry observation planner and SKASim configuration tool."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

__version__ = "0.1.0"

if TYPE_CHECKING:
    from .estimate import (
        ObservationEstimate,
        compute_psf_detail,
        compute_uv_detail,
        estimate_observation,
        render_preview,
    )
    from .provenance import DiagnosticCheck, MeasuredValue, Provenance
    from .registry import get_array, list_telescopes
    from .skasim_adapter import ResolvedRun, SimConfig, resolve_run

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DiagnosticCheck": (".provenance", "DiagnosticCheck"),
    "MeasuredValue": (".provenance", "MeasuredValue"),
    "ObservationEstimate": (".estimate", "ObservationEstimate"),
    "Provenance": (".provenance", "Provenance"),
    "ResolvedRun": (".skasim_adapter", "ResolvedRun"),
    "SimConfig": (".skasim_adapter", "SimConfig"),
    "compute_psf_detail": (".estimate", "compute_psf_detail"),
    "compute_uv_detail": (".estimate", "compute_uv_detail"),
    "estimate_observation": (".estimate", "estimate_observation"),
    "get_array": (".registry", "get_array"),
    "list_telescopes": (".registry", "list_telescopes"),
    "render_preview": (".estimate", "render_preview"),
    "resolve_run": (".skasim_adapter", "resolve_run"),
}

__all__ = [
    "DiagnosticCheck",
    "MeasuredValue",
    "ObservationEstimate",
    "Provenance",
    "ResolvedRun",
    "SimConfig",
    "__version__",
    "compute_psf_detail",
    "compute_uv_detail",
    "estimate_observation",
    "get_array",
    "list_telescopes",
    "render_preview",
    "resolve_run",
]


def __getattr__(name: str):
    """Lazily resolve top-level exports so importing `skasim_planner.cli` does not import numpy."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_EXPORTS})
