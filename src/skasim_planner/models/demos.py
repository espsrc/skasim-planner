"""Deterministic in-memory versions of the planner PoC's three demo models."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from numpy.typing import NDArray

from ..presets import LINEF
from ..registry import C_M_S
from .schemas import CatalogSource, SkyModelDescriptor


def _random_values(seed: int) -> Iterator[float]:
    """Mulberry32 from the PoC, with explicit unsigned 32-bit arithmetic."""
    mask = 0xFFFFFFFF
    while True:
        seed = (seed + 0x6D2B79F5) & mask
        value = ((seed ^ (seed >> 15)) * (1 | seed)) & mask
        product = ((value ^ (value >> 7)) * (61 | value)) & mask
        value ^= (value + product) & mask
        yield (value ^ (value >> 14)) / 2**32


def _offset(
    ra: float,
    dec: float,
    east_deg: float,
    north_deg: float,
) -> tuple[float, float]:
    if abs(dec) < 89:
        return (ra + east_deg / math.cos(math.radians(dec))) % 360, dec + north_deg
    center = SkyCoord(ra, dec, unit="deg")
    position = center.spherical_offsets_by(f"{east_deg}d", f"{north_deg}d")
    return float(position.ra.deg), float(position.dec.deg)


def _wcs(n: int, cell_arcsec: float, ra: float, dec: float) -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ("RA---SIN", "DEC--SIN")
    wcs.wcs.cunit = ("deg", "deg")
    wcs.wcs.crval = (ra, dec)
    wcs.wcs.crpix = (n / 2 + 0.5, n / 2 + 0.5)
    wcs.wcs.cdelt = (-cell_arcsec / 3600, cell_arcsec / 3600)
    wcs.array_shape = (n, n)
    return wcs


def demo_catalogue(
    center_ra_deg: float = 150.0,
    center_dec_deg: float = -30.0,
) -> SkyModelDescriptor:
    random = _random_values(11)
    sources = []
    min_flux, max_flux = 2e-5, 0.04
    for _ in range(140):
        radius, theta = 0.55 * math.sqrt(next(random)), 2 * math.pi * next(random)
        ra, dec = _offset(
            center_ra_deg,
            center_dec_deg,
            radius * math.sin(theta),
            radius * math.cos(theta),
        )
        flux = min_flux * (1 - next(random) * (1 - (min_flux / max_flux) ** 1.5)) ** (-1 / 1.5)
        extended = next(random) < 0.3
        major = 2 + 10 * next(random) if extended else 0
        minor = major * (0.4 + 0.6 * next(random)) if extended else 0
        u1, u2 = next(random), next(random)
        normal = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
        sources.append(
            CatalogSource(
                ra=ra,
                dec=dec,
                I=float(f"{flux:.4g}"),
                Q=0,
                U=0,
                V=0,
                ref_freq=1.4e9,
                spec_index=round(-0.7 + 0.25 * normal, 2),
                rot_meas=0,
                major_axis=round(major, 2),
                minor_axis=round(minor, 2),
                pa=round(180 * next(random), 1),
                true_redshift=0,
                obs_redshift=0,
            )
        )
    return SkyModelDescriptor(
        kind="component_sky_model",
        name="Field component catalogue",
        path="models/field_catalogue.json",
        sources=tuple(sources),
        demo=True,
    )


def _rotated_grid(n: int, pa_deg: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    y, x = np.indices((n, n), dtype=float) - n / 2 + 0.5
    angle = math.radians(pa_deg)
    cos_pa, sin_pa = math.cos(angle), math.sin(angle)
    return x * cos_pa + y * sin_pa, -x * sin_pa + y * cos_pa


def demo_frii(center_ra_deg: float = 150.0, center_dec_deg: float = -30.0) -> SkyModelDescriptor:
    n = 160
    p, q = _rotated_grid(n, 35)
    distance = np.abs(p)

    def gaussian(x: NDArray[np.float64], x0: float, sx: float, sy: float) -> NDArray[np.float64]:
        return np.exp(-0.5 * (((x - x0) / sx) ** 2 + (q / sy) ** 2))

    lobe = (
        gaussian(distance, 46, 11, 8)
        + 0.9 * gaussian(distance, 56, 2.4, 2.4)
        + 0.18 * gaussian(distance, 24, 20, 2.2)
    )
    core = 1.6 * gaussian(p, 0, 1.2, 1.2)
    brightness = lobe + core
    data = (brightness * (0.12 / brightness.sum())).astype(np.float32)
    alpha = np.where(core > lobe, -0.05, -0.75 - 0.6 * np.clip(1 - distance / 56, 0, 1))
    wcs = _wcs(n, 0.5, *_offset(center_ra_deg, center_dec_deg, 5 / 60, 3 / 60))
    alpha_model = SkyModelDescriptor(
        kind="alpha",
        name="FR II spectral index",
        path="models/frii_alpha.fits",
        data=alpha.astype(np.float32),
        wcs=wcs.deepcopy(),
        demo=True,
    )
    return SkyModelDescriptor(
        kind="continuum_i_alpha",
        name="FR II radio galaxy",
        path="models/frii_stokes_i.fits",
        data=data,
        wcs=wcs,
        bunit="Jy/pixel",
        alpha=alpha_model,
        reference_frequency_hz=1.4e9,
        demo=True,
    )


def demo_hi(center_ra_deg: float = 150.0, center_dec_deg: float = -30.0) -> SkyModelDescriptor:
    n, n_channels = 64, 128
    redshift, width = 0.0195, 25e3
    nu0 = LINEF["HI 21 cm"] * 1e6 / (1 + redshift)
    edges = nu0 + (np.arange(n_channels + 1) - n_channels / 2) * width
    frequencies = edges[:-1] + width / 2
    x, y = _rotated_grid(n, 30)
    inc = math.radians(60)
    radius = np.hypot(x, y / math.cos(inc))
    density = np.exp(-radius / 10) * np.where(radius < 4, 0.5 + radius / 8, 1)
    density[radius > 26] = 0
    rotation = 180 * (-np.expm1(-radius / 6))
    projection = np.divide(x, radius, out=np.zeros_like(radius), where=radius > 0)
    velocity = rotation * math.sin(inc) * projection
    c_km_s = C_M_S / 1e3
    channel_velocity = c_km_s * (nu0 - frequencies[:, None, None]) / nu0
    brightness = density * np.exp(-0.5 * ((channel_velocity - velocity) / 10) ** 2)
    target_sum = 2.0 * nu0 / (c_km_s * width)  # 2 Jy km/s integrated line flux.
    data = (brightness * (target_sum / brightness.sum())).astype(np.float32)
    return SkyModelDescriptor(
        kind="spectral_cube",
        name="HI disc galaxy (z = 0.0195)",
        path="models/hi_disc_cube.fits",
        data=data,
        wcs=_wcs(n, 3, *_offset(center_ra_deg, center_dec_deg, -5 / 60, -4 / 60)),
        bunit="Jy/pixel",
        frequencies_hz=frequencies,
        frequency_edges_hz=edges,
        specsys="BARYCENT",
        demo=True,
    )


DEMOS = {"cat": demo_catalogue, "frii": demo_frii, "hi": demo_hi}
