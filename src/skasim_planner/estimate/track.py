"""Elevation along a sidereal track."""

from dataclasses import dataclass

import numpy as np

from ..provenance import DiagnosticCheck
from ..skasim_adapter import SIDEREAL_DAY_S


@dataclass
class ElevationTrack:
    ha_rad: np.ndarray
    elevation_deg: np.ndarray
    transit_deg: float
    fraction_below_limit: float
    checks: tuple[DiagnosticCheck, ...]


def compute_elevation_track(
    lat_deg,
    dec_deg,
    duration_s,
    track_mode="centred",
    min_el_deg=15.0,
    n_samples=200,
    *,
    ha_start_rad=None,
):
    sweep = 2 * np.pi * duration_s / SIDEREAL_DAY_S
    if ha_start_rad is None:
        if track_mode not in ("centred", "skasim_culmination_start"):
            raise ValueError("Explicit tracks require ha_start_rad")
        ha_start_rad = -sweep / 2 if track_mode == "centred" else 0
    ha = ha_start_rad + np.linspace(0, sweep, n_samples)
    lat, dec = np.deg2rad([lat_deg, dec_deg])
    el = np.rad2deg(
        np.arcsin(
            np.clip(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha), -1, 1)
        )
    )
    transit = 90 - abs(lat_deg - dec_deg)
    fraction = float(np.mean(el < min_el_deg))
    checks = []
    if transit <= 0 or fraction:
        checks.append(
            DiagnosticCheck(
                severity="error" if transit <= 0 else "warning",
                source="Planner",
                code="never_rises" if transit <= 0 else "low_elevation",
                message="Target never rises."
                if transit <= 0
                else f"{fraction:.1%} of the track lies below {min_el_deg:g} degrees.",
            )
        )
    return ElevationTrack(ha, el, transit, fraction, tuple(checks))
