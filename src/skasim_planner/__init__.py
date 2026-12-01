"""skasim-planner: fast radio interferometry observation planner and SKASim configuration tool."""

__version__ = "0.1.0"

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
