"""SIN offsets in degrees and zero-based image pixels on FITS SIN/TAN grids."""

import numpy as np
from astropy.coordinates import SkyCoord


def _is_standard_icrs_radec(wcs) -> bool:
    ct = wcs.wcs.ctype
    rs = str(getattr(wcs.wcs, "radesys", "") or "").strip().upper()
    eq = getattr(wcs.wcs, "equinox", np.nan)
    if rs == "" and np.isfinite(eq) and abs(float(eq) - 2000.0) > 1e-3:
        return False
    return (
        len(ct) == 2
        and str(ct[0]).upper().startswith("RA--")
        and str(ct[1]).upper().startswith("DEC-")
        and rs in ("ICRS", "")
    )


def wcs_pixel_to_icrs_deg(wcs, x, y):
    """Convert 0-based pixel coordinates `(x, y)` to ICRS `(ra_deg, dec_deg)`."""
    if _is_standard_icrs_radec(wcs):
        ra, dec = wcs.pixel_to_world_values(x, y)
        return np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
    sc = wcs.pixel_to_world(x, y).icrs
    return np.asarray(sc.ra.deg, dtype=np.float64), np.asarray(sc.dec.deg, dtype=np.float64)


def wcs_icrs_deg_to_pixel(wcs, ra_deg, dec_deg):
    """Convert ICRS `(ra_deg, dec_deg)` to 0-based pixel coordinates `(x, y)`."""
    if _is_standard_icrs_radec(wcs):
        x, y = wcs.world_to_pixel_values(ra_deg, dec_deg)
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ra_arr, dec_arr = np.broadcast_arrays(
        np.asarray(ra_deg, dtype=np.float64),
        np.asarray(dec_deg, dtype=np.float64),
    )
    valid = np.isfinite(ra_arr) & np.isfinite(dec_arr)
    if not valid.any():
        return np.full(ra_arr.shape, np.nan), np.full(ra_arr.shape, np.nan)
    if valid.all():
        sc = SkyCoord(ra_arr, dec_arr, unit="deg", frame="icrs")
        x, y = wcs.world_to_pixel(sc)
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    fx = np.full(ra_arr.shape, np.nan, dtype=np.float64)
    fy = np.full(ra_arr.shape, np.nan, dtype=np.float64)
    sc = SkyCoord(ra_arr[valid], dec_arr[valid], unit="deg", frame="icrs")
    xv, yv = wcs.world_to_pixel(sc)
    fx[valid] = xv
    fy[valid] = yv
    return fx, fy


def off_deg(ra, dec, ra0, dec0):
    da = np.deg2rad(np.asarray(ra) - ra0)
    d, d0 = np.deg2rad(dec), np.deg2rad(dec0)
    front = np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(da) > 0
    return (
        np.where(front, np.rad2deg(np.cos(d) * np.sin(da)), np.nan),
        np.where(
            front, np.rad2deg(np.sin(d) * np.cos(d0) - np.cos(d) * np.sin(d0) * np.cos(da)), np.nan
        ),
    )


def lm_to_radec(l_deg, m_deg, ra0, dec0):
    east, north, d0 = np.deg2rad(l_deg), np.deg2rad(m_deg), np.deg2rad(dec0)
    n = np.sqrt(np.where(east**2 + north**2 <= 1, 1 - east**2 - north**2, np.nan))
    return (
        (ra0 + np.rad2deg(np.arctan2(east, n * np.cos(d0) - north * np.sin(d0)))) % 360,
        np.rad2deg(np.arcsin(np.clip(north * np.cos(d0) + n * np.sin(d0), -1, 1))),
    )


def pix_sky(wcs_dict, x, y):
    w = {k.lower(): v for k, v in wcs_dict.items()}
    a = w["cdelt1"] * (np.asarray(x) + 1 - w["crpix1"])
    b = w["cdelt2"] * (np.asarray(y) + 1 - w["crpix2"])
    if "TAN" in w.get("ctype1", "").upper():
        norm = np.sqrt(1 + np.deg2rad(a) ** 2 + np.deg2rad(b) ** 2)
        a, b = a / norm, b / norm
    return lm_to_radec(a, b, w["crval1"], w["crval2"])


def sky_pix(wcs_dict, ra, dec):
    w = {k.lower(): v for k, v in wcs_dict.items()}
    a, b = off_deg(ra, dec, w["crval1"], w["crval2"])
    d, d0 = np.deg2rad(dec), np.deg2rad(w["crval2"])
    n = np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(
        np.deg2rad(np.asarray(ra) - w["crval1"])
    )
    if "TAN" in w.get("ctype1", "").upper():
        a, b = a / n, b / n
    return (
        np.where(n > 0, a / w["cdelt1"] + w["crpix1"] - 1, np.nan),
        np.where(n > 0, b / w["cdelt2"] + w["crpix2"] - 1, np.nan),
    )
