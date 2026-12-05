"""Spherical geometry and WCS transforms for re-centring sky models in memory."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from astropy.wcs.utils import wcs_to_celestial_frame
from numpy.typing import NDArray

from ..estimate.projection import (
    _is_standard_icrs_radec,
    lm_to_radec,
    off_deg,
    wcs_pixel_to_icrs_deg,
)
from .loaders import _matching_celestial_wcs
from .schemas import SkyModelDescriptor


def _normalize_ra_deg(ra_deg: float) -> float:
    ra = float(ra_deg % 360.0)
    return 0.0 if ra >= 360.0 else ra


def _local_enr(
    ra_rad: NDArray[np.float64] | float,
    dec_rad: NDArray[np.float64] | float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Right-handed orthonormal (East, North, Radial) unit vectors on the celestial sphere.

    Well-defined at all declinations including the celestial poles (``dec = ±90°``).
    """
    ra = np.asarray(ra_rad, dtype=np.float64)
    dec = np.asarray(dec_rad, dtype=np.float64)
    sr, cr = np.sin(ra), np.cos(ra)
    sd, cd = np.sin(dec), np.cos(dec)
    east = np.stack((-sr, cr, np.zeros_like(sr)), axis=-1)
    north = np.stack((-sd * cr, -sd * sr, cd), axis=-1)
    radial = np.stack((cd * cr, cd * sr, sd), axis=-1)
    return east, north, radial


def _basis_matrix(ra_deg: float, dec_deg: float) -> NDArray[np.float64]:
    """3×3 orthogonal matrix ``[East, North, Radial]`` in SO(3) at ``(ra_deg, dec_deg)``."""
    e, n, r = _local_enr(math.radians(ra_deg), math.radians(dec_deg))
    return np.column_stack((e, n, r))


def model_intrinsic_geometry(
    d: SkyModelDescriptor,
) -> tuple[float | None, float | None, str | None, float | None]:
    """Return a model's intrinsic ``(ra_deg, dec_deg, center_str, fov_deg)`` in ICRS."""
    ra_deg: float | None = None
    dec_deg: float | None = None
    fov_deg: float | None = None
    if d.wcs is not None and d.spatial_shape is not None:
        ny, nx = d.spatial_shape
        center = d.wcs.pixel_to_world((nx - 1) / 2, (ny - 1) / 2).icrs
        if np.isfinite(center.ra.deg) and np.isfinite(center.dec.deg):
            ra_deg = _normalize_ra_deg(float(center.ra.deg))
            dec_deg = float(np.clip(center.dec.deg, -90.0, 90.0))
            cx = np.array(
                [-0.5, (nx - 1) / 2, nx - 0.5, nx - 0.5, nx - 0.5, (nx - 1) / 2, -0.5, -0.5]
            )
            cy = np.array(
                [-0.5, -0.5, -0.5, (ny - 1) / 2, ny - 0.5, ny - 0.5, ny - 0.5, (ny - 1) / 2]
            )
            ra_e, dec_e = wcs_pixel_to_icrs_deg(d.wcs, cx, cy)
            l_deg, m_deg = off_deg(ra_e, dec_e, ra_deg, dec_deg)
            valid = np.isfinite(l_deg) & np.isfinite(m_deg)
            if valid.any():
                half_span = float(max(np.max(np.abs(l_deg[valid])), np.max(np.abs(m_deg[valid]))))
                if half_span > 0:
                    fov_deg = float(np.clip(2.0 * half_span, 0.001, 180.0))
    elif d.kind == "component_sky_model" and d.source_columns is not None:
        cols = d.source_columns
        ra_arr = cols.ra % 360.0
        dec_arr = cols.dec
        ra_rad = np.deg2rad(ra_arr)
        dec_rad = np.deg2rad(dec_arr)
        vx = float(np.mean(np.cos(dec_rad) * np.cos(ra_rad)))
        vy = float(np.mean(np.cos(dec_rad) * np.sin(ra_rad)))
        vz = float(np.mean(np.sin(dec_rad)))
        xy = math.hypot(vx, vy)
        norm = math.hypot(xy, vz)
        if norm > 1e-9:
            ra_mean = _normalize_ra_deg(math.degrees(math.atan2(vy, vx)))
            dec_mean = float(np.clip(math.degrees(math.atan2(vz, xy)), -90.0, 90.0))
        else:
            ra_mean = _normalize_ra_deg(float(ra_arr[0]))
            dec_mean = float(np.clip(dec_arr[0], -90.0, 90.0))
        l_deg, m_deg = off_deg(ra_arr, dec_arr, ra_mean, dec_mean)
        valid = np.isfinite(l_deg) & np.isfinite(m_deg)
        if valid.any():
            lv, mv = l_deg[valid], m_deg[valid]
            l_min, l_max = float(np.min(lv)), float(np.max(lv))
            m_min, m_max = float(np.min(mv)), float(np.max(mv))
            mid_ra, mid_dec = lm_to_radec(
                0.5 * (l_min + l_max), 0.5 * (m_min + m_max), ra_mean, dec_mean
            )
            if np.isfinite(mid_ra) and np.isfinite(mid_dec):
                ra_deg = _normalize_ra_deg(float(mid_ra))
                dec_deg = float(np.clip(mid_dec, -90.0, 90.0))
            else:
                ra_deg, dec_deg = ra_mean, dec_mean
            span = max(l_max - l_min, m_max - m_min)
            if span >= 1e-4:
                fov_deg = float(np.clip(span, 0.001, 180.0))
            else:
                # Single extended Gaussian (zero position spread): frame ~3× FWHM.
                max_maj_deg = float(np.max(cols.major_axis[valid])) / 3600.0
                if max_maj_deg >= 1e-4:
                    fov_deg = float(np.clip(3.0 * max_maj_deg, 0.001, 180.0))
        else:
            ra_deg, dec_deg = ra_mean, dec_mean
    if ra_deg is None or dec_deg is None:
        return None, None, None, None
    center_str = SkyCoord(ra_deg, dec_deg, unit="deg").to_string("hmsdms", precision=2)
    return ra_deg, dec_deg, center_str, fov_deg


def _rotate_with_convergence(
    ra_deg: NDArray[np.float64],
    dec_deg: NDArray[np.float64],
    from_ra_deg: float,
    from_dec_deg: float,
    to_ra_deg: float,
    to_dec_deg: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Rotated ``(ra, dec)`` plus each point's local change of North ``delta_psi`` (degrees)."""
    ra_arr = np.asarray(ra_deg, dtype=np.float64)
    dec_arr = np.asarray(dec_deg, dtype=np.float64)
    if ra_arr.shape != dec_arr.shape:
        raise ValueError("ra_deg and dec_deg must have the same shape.")

    rot = _basis_matrix(to_ra_deg, to_dec_deg) @ _basis_matrix(from_ra_deg, from_dec_deg).T

    ra_rad = np.deg2rad(ra_arr)
    dec_rad = np.deg2rad(dec_arr)
    _, n_old, u_old = _local_enr(ra_rad, dec_rad)

    u_new = u_old @ rot.T
    xy = np.hypot(u_new[..., 0], u_new[..., 1])
    new_dec_rad = np.arctan2(u_new[..., 2], xy)
    new_ra_rad = np.arctan2(u_new[..., 1], u_new[..., 0])

    new_ra_deg = np.rad2deg(new_ra_rad) % 360.0
    new_ra_deg = np.where(new_ra_deg >= 360.0, 0.0, new_ra_deg)
    new_dec_deg = np.clip(np.rad2deg(new_dec_rad), -90.0, 90.0)

    e_new, n_new, _ = _local_enr(np.deg2rad(new_ra_deg), np.deg2rad(new_dec_deg))
    n_rot = n_old @ rot.T
    # Local rotation of old North relative to new North, measured North through East.
    delta_psi_deg = np.rad2deg(
        np.arctan2(np.sum(n_rot * e_new, axis=-1), np.sum(n_rot * n_new, axis=-1))
    )
    return new_ra_deg, new_dec_deg, delta_psi_deg


def rotate_spherical_coords(
    ra_deg: NDArray[np.float64],
    dec_deg: NDArray[np.float64],
    from_ra_deg: float,
    from_dec_deg: float,
    to_ra_deg: float,
    to_dec_deg: float,
    pa_deg: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
    """Rotate spherical coordinates so ``(from_ra, from_dec)`` maps to ``(to_ra, to_dec)``.

    Uses the unique North-preserving SO(3) rotation ``R = B(to) @ B(from)^T`` that maps
    the local ``(East, North, Radial)`` tangent frame at ``from`` to the local frame at ``to``.
    Angular separations between all pairs are preserved to floating-point precision, and
    position angles (North through East) are rotated by the exact local change of North.
    """
    new_ra_deg, new_dec_deg, delta_psi_deg = _rotate_with_convergence(
        ra_deg, dec_deg, from_ra_deg, from_dec_deg, to_ra_deg, to_dec_deg
    )
    if pa_deg is None:
        return new_ra_deg, new_dec_deg, None
    new_pa_deg = (np.asarray(pa_deg, dtype=np.float64) + delta_psi_deg) % 180.0
    new_pa_deg = np.where(new_pa_deg >= 180.0, 0.0, new_pa_deg)
    return new_ra_deg, new_dec_deg, new_pa_deg


# Zenithal projections without parameters are rotation-covariant about their reference point, so
# a centred image in one of these keeps its exact geometry when moved; anything else (CAR and other
# cylindricals, conics, slant SIN/NCP, ZPN, TPV, ...) is re-expressed as a centred SIN projection.
_KEEP_PROJECTIONS = frozenset({"SIN", "TAN", "ARC", "STG", "ZEA"})


def _icrs_en_jacobian(
    cel: WCS, x0: float, y0: float, step_px: float = 0.25
) -> tuple[float, float, NDArray[np.float64]]:
    """ICRS position and local ``(East, North)`` Jacobian (deg/pixel) of ``cel`` at ``(x0, y0)``.

    Columns are the two celestial pixel axes, rows are the East and North offsets measured on the
    tangent plane at the evaluation point (central differences, error ``O((step * scale)^2)``).
    """
    xs = np.array([x0, x0 + step_px, x0 - step_px, x0, x0])
    ys = np.array([y0, y0, y0, y0 + step_px, y0 - step_px])
    ra, dec = wcs_pixel_to_icrs_deg(cel, xs, ys)
    if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(dec))):
        raise ValueError("The image centre is outside the WCS projection domain.")
    ra0, dec0 = float(ra[0]), float(dec[0])
    east, north = off_deg(ra, dec, ra0, dec0)
    jac = np.array(
        [
            [(east[1] - east[2]) / (2 * step_px), (east[3] - east[4]) / (2 * step_px)],
            [(north[1] - north[2]) / (2 * step_px), (north[3] - north[4]) / (2 * step_px)],
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(jac)) or abs(float(np.linalg.det(jac))) <= 0.0:
        raise ValueError("The WCS has a degenerate pixel scale at the image centre.")
    return _normalize_ra_deg(ra0), dec0, jac


def _icrs_to_native_en(native_frame, ra_deg: float, dec_deg: float) -> NDArray[np.float64]:
    """2×2 map from ICRS ``(East, North)`` offsets to native-frame ``(East, North)`` offsets."""
    eps = 1e-5  # rad; central differences keep the error at O(eps²)
    e, n, r = _local_enr(math.radians(ra_deg), math.radians(dec_deg))
    pts = np.stack([r, r + eps * e, r - eps * e, r + eps * n, r - eps * n])
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    sc = SkyCoord(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], frame="icrs", representation_type="cartesian"
    ).transform_to(native_frame)
    v = sc.cartesian.xyz.value.T
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    sph = sc.spherical
    lon0 = float(sph.lon.rad[0])
    lat0 = float(sph.lat.rad[0])
    e_n, n_n, _ = _local_enr(lon0, lat0)
    d_east = (v[1] - v[2]) / (2 * eps)
    d_north = (v[3] - v[4]) / (2 * eps)
    return np.array(
        [[d_east @ e_n, d_north @ e_n], [d_east @ n_n, d_north @ n_n]], dtype=np.float64
    )


def move_celestial_wcs(
    wcs: WCS,
    spatial_shape: tuple[int, int],
    target_ra_deg: float,
    target_dec_deg: float,
) -> WCS:
    """Return a copy of ``wcs`` re-centred so the image centre pixel maps to the target.

    The local on-sky geometry at the image centre is preserved for any celestial WCS: the
    original's ``(East, North)`` Jacobian (pixel scale, skew, handedness and orientation
    relative to ICRS North) at the centre pixel becomes the linear transform of a projection
    centred on the target. Centred parameter-free zenithal projections (SIN, TAN, ARC, STG, ZEA)
    are kept, which moves the whole image exactly; other projections (e.g. Paper II CAR maps with
    ``CRVAL2 = 0``, or cutouts whose ``CRPIX`` lies far from the image centre) become a centred
    SIN projection. Any non-celestial axes (spectral, Stokes) of ``wcs`` are left untouched; the
    two celestial pixel axes are assumed to be the image ``(x, y) = (nx, ny)`` axes.
    """
    if not (math.isfinite(target_ra_deg) and math.isfinite(target_dec_deg)):
        raise ValueError("Target coordinates must be finite.")
    if not -90.0 <= target_dec_deg <= 90.0:
        raise ValueError("target_dec_deg must be in [-90, 90].")
    ny, nx = spatial_shape
    new_wcs = wcs.deepcopy()
    lng = new_wcs.wcs.lng
    lat = new_wcs.wcs.lat
    if lng < 0 or lat < 0:
        raise ValueError("WCS does not have both celestial longitude and latitude axes.")
    new_wcs.wcs.set()
    cel = new_wcs.celestial
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    _, _, jac_icrs = _icrs_en_jacobian(cel, cx, cy)

    target_ra = _normalize_ra_deg(target_ra_deg)
    target_dec = float(np.clip(target_dec_deg, -90.0, 90.0))
    if _is_standard_icrs_radec(cel):
        lon_deg, lat_deg = target_ra, target_dec
        jac = jac_icrs
    else:
        native_frame = wcs_to_celestial_frame(cel)
        target_native = SkyCoord(target_ra, target_dec, unit="deg", frame="icrs").transform_to(
            native_frame
        )
        lon_deg = _normalize_ra_deg(float(target_native.spherical.lon.deg))
        lat_deg = float(np.clip(target_native.spherical.lat.deg, -90.0, 90.0))
        jac = _icrs_to_native_en(native_frame, target_ra, target_dec) @ jac_icrs

    # Celestial axes in WCS order (pixel axis i <-> world axis i): the first is the image x axis.
    axes = sorted((lng, lat))
    # Rows of the celestial block follow the world axes; East is the longitude row.
    block = np.vstack([jac[0] if ax == lng else jac[1] for ax in axes])

    ctype = list(new_wcs.wcs.ctype)
    proj = ctype[lng][5:8].upper() if len(ctype[lng]) >= 8 else ""
    pv_cel = [pv for pv in new_wcs.wcs.get_pv() if pv[0] - 1 in (lng, lat)]
    keep_proj = proj in _KEEP_PROJECTIONS and not any(abs(pv[2]) > 0 for pv in pv_cel)
    new_proj = proj if keep_proj else "SIN"
    for ax in (lng, lat):
        ctype[ax] = f"{ctype[ax][:4]}-{new_proj}"
    new_wcs.wcs.ctype = ctype
    new_wcs.wcs.set_pv([pv for pv in new_wcs.wcs.get_pv() if pv[0] - 1 not in (lng, lat)])

    cdelt = np.array(new_wcs.wcs.get_cdelt(), dtype=np.float64)
    pc = np.array(new_wcs.wcs.get_pc(), dtype=np.float64)
    old_block = cdelt[axes][:, None] * pc[np.ix_(axes, axes)]
    scale = float(np.max(np.abs(old_block)))
    if not (keep_proj and np.allclose(block, old_block, rtol=0.0, atol=1e-8 * scale)):
        # Write the new celestial rows in PC + CDELT form with a conventional CDELT pair.
        s = math.sqrt(abs(float(np.linalg.det(jac))))
        east_sign = -1.0 if float(np.linalg.det(jac)) < 0 else 1.0
        full = cdelt[:, None] * pc
        for row, ax in zip(block, axes, strict=True):
            full[ax, axes] = row
            cdelt[ax] = east_sign * s if ax == lng else s
        pc = full / cdelt[:, None]
        if new_wcs.wcs.has_cd():
            del new_wcs.wcs.cd
        if new_wcs.wcs.has_crota():
            del new_wcs.wcs.crota
        new_wcs.wcs.pc = pc
        new_wcs.wcs.cdelt = cdelt

    crval = list(new_wcs.wcs.crval)
    crval[lng] = lon_deg
    crval[lat] = lat_deg
    new_wcs.wcs.crval = crval
    # 0-based centre pixel ((nx - 1) / 2, (ny - 1) / 2) in FITS 1-based CRPIX.
    crpix = list(new_wcs.wcs.crpix)
    crpix[axes[0]] = nx / 2.0 + 0.5
    crpix[axes[1]] = ny / 2.0 + 0.5
    new_wcs.wcs.crpix = crpix
    # Zenithal: +y is local North at the reference point, including exactly at a pole.
    new_wcs.wcs.lonpole = 180.0
    new_wcs.wcs.latpole = 90.0
    new_wcs.sip = None
    new_wcs.cpdis1 = None
    new_wcs.cpdis2 = None
    new_wcs.det2im1 = None
    new_wcs.det2im2 = None
    new_wcs.wcs.set()
    if new_wcs.naxis == 2:
        new_wcs.array_shape = (ny, nx)
    return new_wcs


def move_model_to_center(
    model: SkyModelDescriptor,
    target_ra_deg: float,
    target_dec_deg: float,
) -> SkyModelDescriptor:
    """Return a new ``SkyModelDescriptor`` re-centred on ``(target_ra_deg, target_dec_deg)``.

    Never mutates ``model`` or any files on disk.
    """
    if not (math.isfinite(target_ra_deg) and math.isfinite(target_dec_deg)):
        raise ValueError("Target coordinates must be finite.")
    if not -90.0 <= target_dec_deg <= 90.0:
        raise ValueError("target_dec_deg must be in [-90, 90].")
    target_ra = _normalize_ra_deg(target_ra_deg)
    target_dec = float(np.clip(target_dec_deg, -90.0, 90.0))

    if model.kind == "component_sky_model":
        cols = model.source_columns
        if cols is None or len(model.sources) == 0:
            raise ValueError(f"{model.name}: cannot move an empty component catalogue.")
        from_ra, from_dec, _, _ = model_intrinsic_geometry(model)
        if from_ra is None or from_dec is None:
            raise ValueError(f"{model.name}: cannot determine model centre.")
        new_ra, new_dec, delta_psi = _rotate_with_convergence(
            cols.ra, cols.dec, from_ra, from_dec, target_ra, target_dec
        )
        new_pa = (cols.pa + delta_psi) % 180.0
        new_pa = np.where(new_pa >= 180.0, 0.0, new_pa)
        # Linear polarisation angle (North through East) turns with the source: (Q, U) by 2Δψ.
        c2, s2 = np.cos(np.deg2rad(2.0 * delta_psi)), np.sin(np.deg2rad(2.0 * delta_psi))
        new_q = cols.flux_q * c2 - cols.flux_u * s2
        new_u = cols.flux_q * s2 + cols.flux_u * c2
        # Values are already validated (rotation keeps dec in [-90, 90]); skip re-validation.
        moved_sources = tuple(
            src.model_copy(
                update={
                    "ra": float(new_ra[i]),
                    "dec": float(new_dec[i]),
                    "pa": float(new_pa[i]),
                    "Q": float(new_q[i]),
                    "U": float(new_u[i]),
                }
            )
            for i, src in enumerate(model.sources)
        )
        return replace(model, sources=moved_sources)

    if model.wcs is not None and model.spatial_shape is not None:
        moved_wcs = move_celestial_wcs(model.wcs, model.spatial_shape, target_ra, target_dec)
        moved_alpha: SkyModelDescriptor | None = None
        if model.alpha is not None:
            alpha = model.alpha
            if alpha.wcs is None or (
                alpha.spatial_shape == model.spatial_shape
                and _matching_celestial_wcs(alpha.wcs, model.wcs)
            ):
                # Same pixel grid as Stokes I: share the moved WCS so the maps stay aligned.
                alpha_wcs = moved_wcs.deepcopy()
            elif alpha.spatial_shape is not None:
                alpha_wcs = move_celestial_wcs(
                    alpha.wcs, alpha.spatial_shape, target_ra, target_dec
                )
            else:
                alpha_wcs = moved_wcs.deepcopy()
            moved_alpha = replace(alpha, wcs=alpha_wcs)
        return replace(model, wcs=moved_wcs, alpha=moved_alpha)

    raise ValueError(f"{model.name}: model has neither components nor a celestial WCS.")
