"""Provenance and diagnostics shared by the planner's core modules."""

from enum import Enum
from typing import Any

from pydantic import BaseModel


class Provenance(str, Enum):  # noqa: UP042
    SKASIM_RULE = "skasim_rule"
    ESTIMATE = "estimate"
    PLACEHOLDER = "placeholder"
    FULL_SIM_NEEDED = "full_sim_needed"


class MeasuredValue(BaseModel):
    value: Any
    unit: str | None = None
    provenance: Provenance
    source: str
    formula: str | None = None


class CheckSeverity(str, Enum):  # noqa: UP042
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class DiagnosticCheck(BaseModel):
    severity: CheckSeverity
    source: str
    message: str
    field: str | None = None
    code: str | None = None
