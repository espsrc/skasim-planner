"""Read sky-model files and report SKASim's image and catalogue checks."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Sequence
from dataclasses import replace
from io import BytesIO, StringIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
from astropy import units as u
from astropy.coordinates import Angle, SkyCoord, SpectralCoord
from astropy.io import fits
from astropy.io.votable import parse as parse_votable
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_area
from numpy.typing import NDArray
from pydantic import TypeAdapter, ValidationError

from ..provenance import CheckSeverity as Severity
from ..provenance import DiagnosticCheck, Provenance
from .schemas import CatalogSource, ModelKind, SkyModelDescriptor

FITSInput = str | Path | bytes | BinaryIO
DEFAULT_FITS_MAX_BYTES = 1024 * 1024 * 1024
_WSCLEAN_MODEL_NAME = re.compile(r"-model(?:-pb)?\.fits$", re.IGNORECASE)
_C_M_S = 299_792_458.0
_JY_PER_PIXEL = frozenset(
    {
        "jy/pixel",
        "jy pix-1",
        "jy/pix",
        "jy",
        "jy px-1",
        "jy/px",
        "jy pixels-1",
        "jy pixel-1",
        "jy pixel^-1",
        "jy pix^-1",
        "jy px^-1",
    }
)
_DIMENSIONLESS = frozenset({"", "1", "dimensionless", "none"})
_VELOCITY_TYPES = ("VRAD", "VOPT", "VELO", "FELO", "ZOPT", "VELOCITY")
_CATALOGUE = TypeAdapter(list[CatalogSource])


def _check(
    model: SkyModelDescriptor,
    severity: Severity,
    code: str,
    message: str,
    source: str = "SKASim runtime",
) -> DiagnosticCheck:
    return DiagnosticCheck(
        severity=severity,
        source=source,
        message=f"{model.name} — {message}",
        field=model.path,
        code=code,
    )


class FITSByteLimitError(ValueError):
    """Decoded FITS array exceeds the configured byte limit."""


def _declared_fits_array_bytes(header: fits.Header) -> int:
    naxis = int(header.get("ZNAXIS", header.get("NAXIS", 0)) or 0)
    if naxis <= 0:
        return 0
    voxels = 1
    for ax in range(1, naxis + 1):
        dim = int(header.get(f"ZNAXIS{ax}", header.get(f"NAXIS{ax}", 0)) or 0)
        if dim <= 0:
            return 0
        voxels *= dim
    return voxels * 4


def _first_image_hdu(hdus: fits.HDUList, *, max_bytes: int | None = None):
    for h in hdus:
        if isinstance(h, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
            decl = _declared_fits_array_bytes(h.header)
            if decl > 0:
                if max_bytes is not None and decl > max_bytes:
                    raise FITSByteLimitError(
                        f"Decoded FITS array ({decl / (1024 * 1024):.1f} MB) "
                        "exceeds maximum allowed model memory."
                    )
                if getattr(h, "data", None) is not None:
                    return h
    hdu = next((h for h in hdus if getattr(h, "data", None) is not None), None)
    if hdu is None:
        raise ValueError("The FITS file has no image data.")
    decl = _declared_fits_array_bytes(hdu.header)
    if max_bytes is not None and decl > max_bytes:
        raise FITSByteLimitError(
            f"Decoded FITS array ({decl / (1024 * 1024):.1f} MB) "
            "exceeds maximum allowed model memory."
        )
    return hdu


def _read_fits(
    source: FITSInput, *, max_bytes: int | None = DEFAULT_FITS_MAX_BYTES
) -> tuple[NDArray[np.float32], fits.Header, str | None, bool]:
    """Data, header, path, and whether the image is where SKASim looks for it: in the first HDU."""
    path = str(Path(source).expanduser()) if isinstance(source, (str, Path)) else None
    if isinstance(source, bytes):
        stream = BytesIO(source)
    elif path is None:
        stream = BytesIO(source.read())
    else:
        stream = path
    with fits.open(stream, memmap=False) as hdus:
        hdu = _first_image_hdu(hdus, max_bytes=max_bytes)
        raw = hdu.data
        if max_bytes is not None and raw.size * 4 > max_bytes:
            raise FITSByteLimitError("Decoded FITS array exceeds maximum allowed model memory.")
        blank = hdu.header.get("BLANK")
        data = np.array(raw, dtype=np.float32)
        if blank is not None and np.issubdtype(raw.dtype, np.integer):
            data[raw == blank] = np.nan
        if not np.isfinite(data).any():
            raise ValueError("The image contains only blank pixels.")
        np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        plain = hdu is hdus[0] and not isinstance(hdu, fits.CompImageHDU)
        return data, hdu.header.copy(), path, plain


def _celestial_wcs(header: fits.Header) -> WCS:
    celestial = WCS(header).celestial
    if celestial.pixel_n_dim != 2 or not celestial.has_celestial:
        raise ValueError("FITS image requires a two-dimensional celestial WCS.")
    return celestial


#: Flux units the planner converts: an optional prefix, then Jy per beam or per pixel.
_FLUX_UNIT = re.compile(
    r"([muµμn]?)(?:Jy|jy|JY)(?:\s*/\s*|[\s.]+)(?i:(beam)|pixels?|pix|px)(?:\^?-1)?"
)
_FLUX_PREFIX = {"": 1.0, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "n": 1e-9}


def _is_wsclean_model_image(header: fits.Header, name: str) -> bool:
    """True for WSClean CLEAN model images, which store Jy/pixel despite BUNIT='JY/BEAM'."""
    origin = str(header.get("ORIGIN") or "").strip().lower()
    return origin == "wsclean" and bool(_WSCLEAN_MODEL_NAME.search(name))


def finish_image(
    model: SkyModelDescriptor,
    beam_deg: tuple[float, float] | None,
    *,
    plain: bool = True,
    wsclean_model: bool = False,
) -> SkyModelDescriptor:
    """Bring an image to Jy/pixel and add its checks.

    ``beam_deg`` is the restoring beam (major, minor FWHM) in the file, if any. ``plain=False``
    means that SKASim cannot read the file's layout. ``wsclean_model=True`` marks a WSClean
    ``-model.fits`` / ``-model-pb.fits`` product whose pixels are already in Jy/pixel even when
    its header declares ``BUNIT='JY/BEAM'``. In all converted cases exports write a new file.
    """
    unit = model.bunit.strip()
    notes = []
    if model.kind != "alpha" and unit and unit.lower() not in _JY_PER_PIXEL:
        match = _FLUX_UNIT.fullmatch(unit)
        if match is None:
            raise ValueError(
                f"{model.name} is in {unit}. Sky models must be in Jy/pixel, or in Jy/beam with "
                "the beam in the header."
            )
        scale = _FLUX_PREFIX[match[1]]
        if match[2] and wsclean_model:
            note = (
                f"WSClean model images store flux in Jy/pixel even when BUNIT says {unit}; "
                "pixel values were kept in Jy/pixel without dividing by the beam"
            )
        else:
            note = f"The image was converted from {unit} to Jy/pixel"
            if match[2]:
                if beam_deg is None or not min(beam_deg) > 0:
                    raise ValueError(
                        f"{model.name} is in {unit}, but its header does not give the beam "
                        "(BMAJ and BMIN), so its flux is unknown. Convert it to Jy/pixel first."
                    )
                assert model.wcs is not None
                beam_area = np.pi * beam_deg[0] * beam_deg[1] / (4 * np.log(2))
                scale *= float(proj_plane_pixel_area(model.wcs.celestial)) / beam_area
                note += f" with its beam of {beam_deg[0] * 3600:.4g}″ × {beam_deg[1] * 3600:.4g}″"
        assert model.data is not None
        data = (
            model.data
            if scale == 1.0
            else (model.data * np.float32(scale)).astype(np.float32, copy=False)
        )
        model = replace(model, data=data, bunit="Jy/pixel")
        notes.append(f"{note}.")
    if not plain:
        notes.append("SKASim cannot read an image stored in this form.")
    checks = _image_checks(model)
    if notes:
        text = " ".join([*notes, "Exports contain a new FITS file."])
        checks += (_check(model, Severity.INFO, "image_converted", text, "Planner"),)
    return replace(model, converted=bool(notes), checks=checks)


def _header_beam(header: fits.Header) -> tuple[float, float] | None:
    major, minor = header.get("BMAJ"), header.get("BMIN")
    if not isinstance(major, (int, float)) or not isinstance(minor, (int, float)):
        return None
    return float(major), float(minor)


def _image_checks(model: SkyModelDescriptor) -> tuple[DiagnosticCheck, ...]:
    checks = []
    unit = model.bunit.strip().lower()
    if model.kind == "alpha":
        if unit not in _DIMENSIONLESS:
            checks.append(
                _check(
                    model,
                    Severity.ERROR,
                    "alpha_bunit",
                    f"The alpha map must be dimensionless. BUNIT is {model.bunit!r}.",
                )
            )
        return tuple(checks)
    # SKASim supplies Jy/px as the default for cubes with an omitted BUNIT.
    if unit not in _JY_PER_PIXEL and not (model.kind == "spectral_cube" and not unit):
        checks.append(
            _check(
                model,
                Severity.ERROR,
                "image_bunit",
                f"Declare a Jy/pixel-compatible BUNIT. The file has {model.bunit!r}.",
            )
        )
    assert model.spatial_shape is not None
    ny, nx = model.spatial_shape
    if nx != ny:
        checks.append(
            _check(
                model,
                Severity.WARNING,
                "non_square_image",
                f"The image is {nx} × {ny} pixels. WSClean prediction uses a square.",
            )
        )
    if model.kind == "spectral_cube" and min(nx, ny) < 64:
        checks.append(
            _check(
                model,
                Severity.ERROR,
                "cube_spatial_size",
                f"A spectral cube requires at least 64 pixels on each spatial axis. "
                f"This cube is {nx} × {ny}.",
            )
        )
    return tuple(checks)


def _check_stokes_header_card(header: fits.Header) -> None:
    """Reject FITS files whose scalar STOKES card denotes a non-I polarization."""
    if "STOKES" not in header:
        return
    raw = header["STOKES"]
    if raw is None or isinstance(raw, fits.card.Undefined):
        return
    if isinstance(raw, (int, float, np.integer, np.floating)):
        if not np.isclose(float(raw), 1.0):
            raise ValueError(f"Expected a Stokes I FITS image, found STOKES={raw!r}.")
        return
    text = str(raw).strip().upper()
    if text and text not in ("I", "1", "1.0"):
        raise ValueError(f"Expected a Stokes I FITS image, found STOKES={raw!r}.")


def _squeeze_image_plane(
    data: NDArray[np.float32], header: fits.Header, kind: ModelKind
) -> tuple[NDArray[np.float32], WCS]:
    if data.ndim < 2:
        raise ValueError(f"{kind} requires a 2D FITS image. Found shape {data.shape}.")
    if data.ndim == 2:
        if kind != "alpha":
            _check_stokes_header_card(header)
        return data, _celestial_wcs(header)
    full_wcs = WCS(header)
    axis_types = full_wcs.get_axis_types()
    spatial_axes = [
        i for i, axis in enumerate(axis_types) if axis.get("coordinate_type") == "celestial"
    ]
    if len(spatial_axes) != 2:
        raise ValueError("FITS image requires a two-dimensional celestial WCS.")
    idx: list[int | slice] = [slice(None)] * data.ndim
    has_stokes_axis = False
    for ax_fits in range(data.ndim):
        if ax_fits in spatial_axes:
            continue
        np_ax = data.ndim - 1 - ax_fits
        ctype_ax = str(header.get(f"CTYPE{ax_fits + 1}", "")).strip().upper()
        length = data.shape[np_ax]
        if ctype_ax.startswith("STOKES"):
            has_stokes_axis = True
            stokes_vals = np.atleast_1d(
                full_wcs.sub(["stokes"]).pixel_to_world_values(np.arange(length, dtype=float))
            )
            matches = np.flatnonzero(np.isclose(stokes_vals, 1.0))
            if not len(matches):
                raise ValueError("The FITS Stokes axis must contain Stokes I.")
            idx[np_ax] = int(matches[0])
        elif length == 1:
            idx[np_ax] = 0
        else:
            raise ValueError(f"{kind} requires a 2D FITS image. Found shape {data.shape}.")
    if not has_stokes_axis and kind != "alpha":
        _check_stokes_header_card(header)
    plane = data[tuple(idx)]
    x_np = data.ndim - 1 - spatial_axes[0]
    y_np = data.ndim - 1 - spatial_axes[1]
    if y_np > x_np:
        plane = np.ascontiguousarray(plane.T, dtype=np.float32)
    else:
        plane = np.ascontiguousarray(plane, dtype=np.float32)
    return plane, _celestial_wcs(header)


def _matching_celestial_wcs(wcs_a: WCS, wcs_b: WCS) -> bool:
    a, b = wcs_a.celestial, wcs_b.celestial
    return bool(
        list(a.wcs.ctype) == list(b.wcs.ctype)
        and np.allclose(a.wcs.crval, b.wcs.crval, rtol=0, atol=1e-9)
        and np.allclose(a.wcs.crpix, b.wcs.crpix, rtol=0, atol=1e-7)
        and np.allclose(a.pixel_scale_matrix, b.pixel_scale_matrix, rtol=1e-9, atol=1e-14)
        and a.wcs.radesys == b.wcs.radesys
    )


def _load_image(
    source: FITSInput,
    kind: ModelKind,
    name: str | None,
    *,
    max_bytes: int | None = DEFAULT_FITS_MAX_BYTES,
) -> SkyModelDescriptor:
    data, header, path, plain = _read_fits(source, max_bytes=max_bytes)
    plane, celestial = _squeeze_image_plane(data, header, kind)
    model = SkyModelDescriptor(
        kind=kind,
        name=name or (Path(path).name if path else kind),
        path=path,
        data=plane,
        wcs=celestial,
        bunit=str(header.get("BUNIT") or ""),
    )
    return finish_image(
        model,
        _header_beam(header),
        plain=plain and data.ndim == 2,
        wsclean_model=_is_wsclean_model_image(header, model.name),
    )


def load_stokes_i_fits(
    source: FITSInput, *, name: str | None = None, max_bytes: int | None = DEFAULT_FITS_MAX_BYTES
) -> SkyModelDescriptor:
    return _load_image(source, "static_stokes_maps", name, max_bytes=max_bytes)


def load_alpha_fits(
    source: FITSInput, *, name: str | None = None, max_bytes: int | None = DEFAULT_FITS_MAX_BYTES
) -> SkyModelDescriptor:
    return _load_image(source, "alpha", name, max_bytes=max_bytes)


def load_continuum_i_alpha(
    stokes_i: FITSInput,
    alpha: FITSInput,
    reference_frequency_hz: float,
    *,
    name: str | None = None,
    max_bytes: int | None = DEFAULT_FITS_MAX_BYTES,
) -> SkyModelDescriptor:
    if not np.isfinite(reference_frequency_hz) or reference_frequency_hz <= 0:
        raise ValueError("reference_frequency_hz must be finite and positive.")
    model = load_stokes_i_fits(stokes_i, name=name, max_bytes=max_bytes)
    alpha_map = load_alpha_fits(alpha, max_bytes=max_bytes)
    checks = [*model.checks, *alpha_map.checks]
    if model.spatial_shape != alpha_map.spatial_shape:
        checks.append(
            _check(
                model,
                Severity.ERROR,
                "alpha_shape",
                "Stokes I and alpha require matching spatial dimensions.",
            )
        )
    assert model.wcs is not None and alpha_map.wcs is not None
    if not _matching_celestial_wcs(model.wcs, alpha_map.wcs):
        checks.append(
            _check(
                model,
                Severity.ERROR,
                "alpha_wcs",
                "Stokes I and alpha require matching celestial WCS.",
            )
        )
    return replace(
        model,
        kind="continuum_i_alpha",
        alpha=alpha_map,
        reference_frequency_hz=reference_frequency_hz,
        checks=tuple(checks),
    )


def _spectral_samples(
    header: fits.Header,
    wcs: WCS,
    n_channels: int,
    velocity: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    spectral = wcs.spectral
    pixels = np.arange(2 * n_channels + 1, dtype=float) / 2 - 0.5
    ctype = spectral.wcs.ctype[0]
    if ctype.startswith("ZOPT"):
        rest_hz = float(spectral.wcs.restfrq)
        if not rest_hz and spectral.wcs.restwav > 0:
            rest_hz = (spectral.wcs.restwav * u.m).to_value(u.Hz, equivalencies=u.spectral())
        if not rest_hz:
            raise ValueError("Redshift axes require RESTFRQ or RESTWAV to derive frequencies.")
        frequencies = rest_hz / (1 + spectral.pixel_to_world_values(pixels))
    else:
        values = spectral.pixel_to_world(pixels)
        if velocity and not values.unit.is_equivalent(u.Hz):
            rest = header.get("RESTFRQ", header.get("RESTFREQ"))
            rest_quantity = rest * u.Hz if rest else (header.get("RESTWAV", 0) * u.m)
            if rest_quantity.value <= 0:
                raise ValueError("Velocity axes require RESTFRQ or RESTWAV to derive frequencies.")
            convention = (
                "radio"
                if ctype.startswith("VRAD")
                else ("optical" if ctype.startswith(("VOPT", "FELO")) else "relativistic")
            )
            values = SpectralCoord(
                values.quantity, doppler_rest=rest_quantity, doppler_convention=convention
            )
        frequencies = values.to_value(u.Hz)
    if not np.all(np.isfinite(frequencies) & (frequencies > 0)):
        raise ValueError("Spectral channels require finite positive frequencies.")
    differences = np.diff(frequencies)
    if not (np.all(differences > 0) or np.all(differences < 0)):
        raise ValueError("Spectral frequencies must be strictly monotonic.")
    return frequencies[1::2].copy(), frequencies[::2].copy()


def _resolve_legacy_velocity_ctype(header: fits.Header, axis_number: int, ctype: str) -> str:
    """Resolve legacy AIPS ``VELO-*`` / ``VELOCITY`` axes using ``VELREF`` or ``ALTRVAL``.

    When ``VELREF`` is absent on a legacy ``VELO-HEL`` / ``VELO-LSR`` cube (as written by
    pyHIARD/GIPSY/MIRIAD), astropy's ``spcfix`` defaults to ``VELREF=0`` (optical ``VOPT``),
    shifting radio-convention HI cubes by ~0.5 MHz (~100 km/s at z ~ 0.02). If ``ALTRVAL``
    gives the frequency in Hz at ``ALTRPIX`` (or ``CRPIX``), infer whether radio, optical, or
    relativistic Doppler reproduces ``ALTRVAL``.
    """
    if ctype == "VELOCITY":
        return "VELO"
    if not ctype.startswith("VELO-"):
        return ctype
    velref = header.get("VELREF")
    if isinstance(velref, (int, float)) and not isinstance(velref, bool) and int(velref) > 0:
        return "VRAD" if int(velref) > 256 else "VOPT"
    altrval = header.get("ALTRVAL")
    rest = header.get("RESTFRQ", header.get("RESTFREQ"))
    crval = header.get(f"CRVAL{axis_number}")
    cdelt = header.get(f"CDELT{axis_number}")
    if not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
        for v in (altrval, rest, crval, cdelt)
    ):
        return ctype
    altrval_hz = float(altrval)
    rest_hz = float(rest)
    if altrval_hz <= 0 or rest_hz <= 0:
        return ctype
    crpix = float(header.get(f"CRPIX{axis_number}", 1.0))
    altrpix = float(header.get("ALTRPIX", crpix))
    vel_raw = float(crval) + (altrpix - crpix) * float(cdelt)
    cunit = str(header.get(f"CUNIT{axis_number}") or "m/s").strip()
    try:
        vel_m_s = float((vel_raw * u.Unit(cunit)).to_value(u.m / u.s))
    except (ValueError, u.UnitConversionError):
        return ctype
    beta = vel_m_s / _C_M_S
    if abs(beta) >= 1.0:
        return ctype
    candidates = [
        ("VRAD", rest_hz * (1.0 - beta)),
        ("VOPT", rest_hz / (1.0 + beta)),
        ("VELO", rest_hz * float(np.sqrt((1.0 - beta) / (1.0 + beta)))),
    ]
    ranked = sorted(
        ((name, abs(freq - altrval_hz) / altrval_hz) for name, freq in candidates),
        key=lambda item: item[1],
    )
    best_name, best_err = ranked[0]
    second_err = ranked[1][1]
    if best_err < 1e-4 and best_err * 2.0 < second_err:
        return best_name
    return ctype


def load_spectral_cube(
    source: FITSInput, *, name: str | None = None, max_bytes: int | None = DEFAULT_FITS_MAX_BYTES
) -> SkyModelDescriptor:
    """Load data as (channel, y, x), preserving ascending or descending order."""
    data, header, path, plain = _read_fits(source, max_bytes=max_bytes)
    if data.ndim not in {3, 4}:
        raise ValueError(f"A spectral cube must be 3D or 4D. Found shape {data.shape}.")
    ctypes = [str(header.get(f"CTYPE{i + 1}", "")).strip().upper() for i in range(data.ndim)]
    spectral_axes = [
        i for i, label in enumerate(ctypes) if label.startswith(("FREQ", *_VELOCITY_TYPES))
    ]
    if len(spectral_axes) != 1:
        raise ValueError("A spectral cube requires exactly one frequency or velocity axis.")
    spec_axis = spectral_axes[0]
    ctype = ctypes[spec_axis]
    velocity = ctype.startswith(_VELOCITY_TYPES)
    axis_number = spec_axis + 1
    header[f"CTYPE{axis_number}"] = _resolve_legacy_velocity_ctype(header, axis_number, ctype)
    unit_key = f"CUNIT{axis_number}"
    if ctype.startswith("FREQ") and unit_key in header:
        unit = str(header[unit_key]).strip()
        # SKASim's FITS frequency-unit aliases are case-insensitive.
        header[unit_key] = {
            "hz": "Hz",
            "khz": "kHz",
            "mhz": "MHz",
            "ghz": "GHz",
        }.get(unit.lower(), unit)
    wcs = WCS(header)
    axis_types = wcs.get_axis_types()
    spatial_axes = [
        i for i, axis in enumerate(axis_types) if axis.get("coordinate_type") == "celestial"
    ]
    if len(spatial_axes) != 2:
        raise ValueError("A spectral cube requires two celestial axes.")
    x_axis, y_axis = spatial_axes
    numpy_axes = tuple(data.ndim - 1 - i for i in (spec_axis, y_axis, x_axis))
    data = np.moveaxis(data, numpy_axes, (0, 1, 2))
    has_stokes_axis = any(label.startswith("STOKES") for label in ctypes)
    if data.ndim == 4:
        if data.shape[3] != 1:
            raise ValueError("The fourth FITS axis must have length 1 for a Stokes I cube.")
        if has_stokes_axis:
            stokes = wcs.sub(["stokes"]).pixel_to_world_values(0)
            if float(stokes) != 1:
                raise ValueError("The singleton Stokes axis must contain Stokes I.")
        data = data[..., 0]
    if not has_stokes_axis:
        _check_stokes_header_card(header)
    frequencies, edges = _spectral_samples(header, wcs, data.shape[0], velocity)
    model = SkyModelDescriptor(
        kind="spectral_cube",
        name=name or (Path(path).name if path else "Spectral cube"),
        path=path,
        data=data,
        wcs=_celestial_wcs(header),
        bunit=str(header.get("BUNIT") or "Jy/px"),
        frequencies_hz=frequencies,
        frequency_edges_hz=edges,
        specsys=str(header.get("SPECSYS") or "").strip() or None,
    )
    model = finish_image(model, _header_beam(header), plain=plain)
    checks = list(model.checks)
    if velocity:
        checks.append(
            _check(
                model,
                Severity.ERROR,
                "cube_velocity_axis",
                "SKASim requires a FREQ axis. Convert this velocity axis before "
                "using the cube in a simulation.",
            )
        )
    return replace(model, checks=tuple(checks))


def _converted_catalogue(model: SkyModelDescriptor) -> SkyModelDescriptor:
    """Mark a catalogue whose file SKASim cannot read, so that exports write its JSON version."""
    note = _check(
        model,
        Severity.INFO,
        "csv_converted",
        "SKASim cannot read this file as it is. Exports contain the same sources as SKASim JSON.",
        "Planner",
    )
    return replace(model, converted=True, checks=(*model.checks, note))


def _catalogue_error(exc: ValidationError) -> str:
    """Describe the first bad source of a JSON catalogue in one sentence."""
    errors = exc.errors(include_url=False, include_context=False, include_input=False)
    first = errors[0]
    if not first["loc"]:
        return "The catalogue must be a list of sources."
    index = first["loc"][0]
    missing = [
        str(e["loc"][1]) for e in errors if e["type"] == "missing" and e["loc"][:1] == (index,)
    ]
    if missing:
        return (
            f"Source {int(index) + 1} lacks {', '.join(missing)}. SKASim needs all "
            f"{len(CatalogSource.model_fields)} fields in JSON; in a CSV file most are optional."
        )
    field_name = f", {first['loc'][1]}" if len(first["loc"]) > 1 else ""
    return f"Source {int(index) + 1}{field_name}: {first['msg']}."


def load_json_catalogue(text: str | bytes, *, name: str = "Catalogue") -> SkyModelDescriptor:
    """Load the SKASim list of source objects, or one object per line, which SKASim reads too.

    Every row must contain all source fields.
    """
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        lines = [line for line in text.splitlines() if line.strip()]
        try:
            raw = [json.loads(line) for line in lines]
        except json.JSONDecodeError:
            raise exc from None  # not one object per line either: report the file as a whole
    wrapped = isinstance(raw, dict)
    if isinstance(raw, dict):
        if isinstance(raw.get("sources"), list):
            raw = raw["sources"]
        elif isinstance(raw.get("components"), list):
            raw = raw["components"]
        elif any(k in raw for k in ("telescope", "observation", "imaging", "models")):
            hint_paths: list[str] = []
            for m in raw.get("models") or []:
                if isinstance(m, dict):
                    for k in ("path", "cube", "stokes_i", "tt0"):
                        if m.get(k):
                            hint_paths.append(str(m[k]))
            for k in ("sky_file", "fits_image"):
                if raw.get(k):
                    hint_paths.append(str(raw[k]))
            model_hint = (
                f" Its sky model file is {hint_paths[0]!r} — load that file here instead, or "
                if hint_paths
                else " "
            )
            raise ValueError(
                f"{name!r} is a full SKASim observation config, not a source catalogue."
                f"{model_hint}use Export > Open… in the top bar to load the full observation setup."
            )
        elif "config" in raw and "active_tag" in raw:
            raise ValueError(
                f"{name!r} is a saved planner session, not a source catalogue — "
                "use Export > Open… in the top bar."
            )
        else:
            raise ValueError(
                f"{name!r} contains a JSON object rather than a list of catalogue sources "
                '([{"ra": ..., "dec": ..., "I": ...}, ...]).'
            )
    try:
        sources = _CATALOGUE.validate_python(raw)
    except ValidationError as exc:
        raise ValueError(_catalogue_error(exc)) from exc
    if not sources:
        raise ValueError("A component catalogue requires at least one source.")
    model = SkyModelDescriptor(kind="component_sky_model", name=name, sources=tuple(sources))
    return _converted_catalogue(model) if wrapped else model


_CSV_ALIASES = {
    "ra": (
        "ra",
        "ra_deg",
        "raj2000",
        "_raj2000",
        "ra_icrs",
        "ra_j2000",
        "ra2000",
        "alpha_j2000",
    ),
    "dec": (
        "dec",
        "dec_deg",
        "dej2000",
        "_dej2000",
        "de_icrs",
        "dec_j2000",
        "de2000",
        "delta_j2000",
    ),
    "I": (
        "i",
        "flux",
        "s",
        "flux_jy",
        "stokes_i",
        "s_int",
        "sint",
        "total_flux",
        "int_flux",
        "s_peak",
        "speak",
        "peak_flux",
        "f_int",
        "fint",
        "s1.4",
        "f1.4",
        "s_1.4",
        "flux_mjy",
        "flux_ujy",
        "s_mjy",
        "s_ujy",
        "sint_mjy",
        "sint_ujy",
        "f_mjy",
        "f_ujy",
        "i_mjy",
        "i_ujy",
        "s1.4_mjy",
        "f1.4_mjy",
    ),
    "Q": ("q", "stokes_q"),
    "U": ("u", "stokes_u"),
    "V": ("v", "stokes_v"),
    "ref_freq": (
        "ref_freq",
        "freq",
        "reference_frequency",
        "reference_frequency_hz",
        "freq_hz",
        "freq_mhz",
        "freq_ghz",
    ),
    "spec_index": ("spec_index", "alpha", "spidx", "si"),
    "rot_meas": ("rot_meas", "rm"),
    "major_axis": ("major_axis", "majaxis", "maj", "bmaj", "fwhm_maj", "a"),
    "minor_axis": ("minor_axis", "minaxis", "min", "bmin", "fwhm_min", "b"),
    "pa": ("pa", "bpa", "posang"),
    "true_redshift": ("true_redshift",),
    "obs_redshift": ("obs_redshift", "z", "redshift"),
}

_NULL_TOKENS = frozenset({"", "-", "--", "---", "null", "none", "nan", "n/a", "na"})
_FLUX_UNIT_SCALE = {"jy": 1.0, "mjy": 1e-3, "ujy": 1e-6, "µjy": 1e-6, "njy": 1e-9}
_FREQ_UNIT_SCALE = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}
_ANGLE_ARCSEC_SCALE = {"arcsec": 1.0, "asec": 1.0, "mas": 1e-3, "arcmin": 60.0, "deg": 3600.0}
_COORD_UNITS = frozenset(
    {
        "deg",
        "d",
        "°",
        "rad",
        "radian",
        "radians",
        "h",
        "hr",
        "hour",
        "hours",
        "hourangle",
        "hms",
        "dms",
        "h:m:s",
        "d:m:s",
        "sexagesimal",
    }
)
_HEADER_UNIT_RE = re.compile(r"^(.*?)\s*[\(\[]\s*([^\)\]]+?)\s*[\)\]]\s*$")
_BEAM_SUFFIX_RE = re.compile(r"(?:\s*/\s*beam|\s*beam\s*(?:\*\*\s*-1|\^-1|-1))$", re.I)
_SEXAGESIMAL_RE = re.compile(r"[:hHdDmMsS\s]")
_SEXAGESIMAL_INT_RE = re.compile(r"^[+-]?\d+$")
_SEXAGESIMAL_MIN_RE = re.compile(r"^\d{1,2}$")
_SEXAGESIMAL_SEC_RE = re.compile(r"^\d{1,2}(?:\.\d+)?$")
CATALOGUE_SUFFIXES = frozenset({".json", ".csv", ".txt", ".tsv", ".vot", ".votable", ".xml"})


def _split_header_and_unit(raw_header: str) -> tuple[str, str | None]:
    cleaned = raw_header.strip().lstrip("\ufeff")
    match = _HEADER_UNIT_RE.match(cleaned)
    if match:
        return match.group(1).strip().lower(), match.group(2).strip().lower()
    lower = cleaned.lower()
    for suffix, unit in (
        ("_mjy", "mjy"),
        ("_ujy", "ujy"),
        ("_njy", "njy"),
        ("_jy", "jy"),
        ("_ghz", "ghz"),
        ("_mhz", "mhz"),
        ("_khz", "khz"),
        ("_hz", "hz"),
        ("_arcmin", "arcmin"),
        ("_arcsec", "arcsec"),
        ("_mas", "mas"),
    ):
        if lower.endswith(suffix) and len(lower) > len(suffix):
            return lower[: -len(suffix)], unit
    return lower, None


def _unit_scale(field_name: str, unit_str: str | None) -> float:
    if not unit_str:
        return 1.0
    raw = unit_str.strip().strip("\"'")
    if not raw or raw in ("-", "--", "---"):
        return 1.0
    norm = raw.replace("µ", "u").replace("μ", "u")
    if field_name in ("I", "Q", "U", "V"):
        base = _BEAM_SUFFIX_RE.sub("", norm).strip()
        tok = base.lower().replace(" ", "")
        if tok in _FLUX_UNIT_SCALE:
            return _FLUX_UNIT_SCALE[tok]
        for fmt in ("cds", None):
            try:
                parsed = u.Unit(base, format=fmt) if fmt else u.Unit(base)
                return float((1.0 * parsed).to_value(u.Jy))
            except (ValueError, u.UnitConversionError):
                continue
        raise ValueError(f"Unrecognized flux unit {unit_str!r} for {field_name}.")
    if field_name == "ref_freq":
        tok = norm.lower().replace(" ", "")
        if tok in _FREQ_UNIT_SCALE:
            return _FREQ_UNIT_SCALE[tok]
        for fmt in ("cds", None):
            try:
                parsed = u.Unit(norm, format=fmt) if fmt else u.Unit(norm)
                return float((1.0 * parsed).to_value(u.Hz))
            except (ValueError, u.UnitConversionError):
                continue
        raise ValueError(f"Unrecognized frequency unit {unit_str!r} for {field_name}.")
    if field_name in ("major_axis", "minor_axis"):
        tok = norm.lower().replace(" ", "")
        if tok in _ANGLE_ARCSEC_SCALE:
            return _ANGLE_ARCSEC_SCALE[tok]
        for fmt in ("cds", None):
            try:
                parsed = u.Unit(norm, format=fmt) if fmt else u.Unit(norm)
                return float((1.0 * parsed).to_value(u.arcsec))
            except (ValueError, u.UnitConversionError):
                continue
        raise ValueError(f"Unrecognized angular unit {unit_str!r} for {field_name}.")
    if field_name == "pa":
        tok = norm.lower().replace(" ", "")
        if tok in ("deg", "degree", "degrees", "°"):
            return 1.0
        for fmt in ("cds", None):
            try:
                parsed = u.Unit(norm, format=fmt) if fmt else u.Unit(norm)
                return float((1.0 * parsed).to_value(u.deg))
            except (ValueError, u.UnitConversionError):
                continue
        raise ValueError(f"Unrecognized position-angle unit {unit_str!r}.")
    return 1.0


def _normalize_gaussian_axes(fields: dict[str, float]) -> None:
    """Normalize Gaussian axes: blank MinAxis becomes circular; reject minor > major."""
    maj = float(fields.get("major_axis", 0.0))
    min_ = float(fields.get("minor_axis", 0.0))
    if maj > 0.0 and min_ == 0.0:
        fields["minor_axis"] = maj
    elif min_ > 0.0 and maj == 0.0:
        fields["major_axis"] = min_
    elif min_ > maj:
        raise ValueError(f"minor_axis ({min_:g}) must not exceed major_axis ({maj:g}).")


def _parse_coord_deg(raw: str, *, is_ra: bool, unit_hint: str | None = None) -> float:
    text = raw.strip().replace("−", "-").replace("–", "-")
    if not text:
        raise ValueError("missing coordinate")
    hint = unit_hint.strip().strip("\"'").lower() if unit_hint else ""
    if hint and hint not in _COORD_UNITS:
        raise ValueError(f"Unrecognized coordinate unit {unit_hint!r}.")
    try:
        val = float(text)
    except ValueError:
        pass
    else:
        if hint in ("rad", "radian", "radians"):
            val = float(np.degrees(val))
        elif is_ra and hint in ("h", "hr", "hour", "hours", "hourangle"):
            val *= 15.0
        return val
    if not _SEXAGESIMAL_RE.search(text):
        raise ValueError(f"could not parse coordinate {raw!r}")
    if is_ra:
        has_deg = "d" in text.lower() or "°" in text or hint in ("deg", "d")
        unit = u.deg if has_deg else u.hourangle
        return float(Angle(text, unit=unit).wrap_at(360 * u.deg).deg)
    return float(Angle(text, unit=u.deg).deg)


def _is_separator_row(row: Sequence[str]) -> bool:
    non_empty = [cell.strip() for cell in row if cell.strip()]
    return bool(non_empty) and all(
        set(cell) <= {"-", "=", "+", ":"} and any(ch in cell for ch in ("-", "="))
        for cell in non_empty
    )


def _extract_unit_row(row: Sequence[str], columns: dict[str, int]) -> dict[str, str] | None:
    """Detect a VizieR-style second header line containing column units (e.g. deg, mJy, hms)."""
    found: dict[str, str] = {}
    for field_name, col_idx in columns.items():
        if col_idx >= len(row):
            continue
        cell = row[col_idx].strip().strip("\"'()[]")
        low = cell.lower()
        if not low or low in ("-", "--", "---"):
            continue
        # Reject data-like numbers or sexagesimal coordinates immediately.
        try:
            float(low)
        except ValueError:
            pass
        else:
            return None
        if field_name in ("ra", "dec"):
            if low in _COORD_UNITS or low in ('"', "''"):
                found[field_name] = cell
                continue
            return None
        if low in ("deg", "rad", '"', "''"):
            found[field_name] = cell
            continue
        if field_name in ("I", "Q", "U", "V", "ref_freq", "major_axis", "minor_axis", "pa"):
            try:
                _unit_scale(field_name, cell)
            except ValueError:
                return None
            found[field_name] = cell
            continue
        if ":" in low or any(ch.isdigit() for ch in low):
            return None
    return found if found else None


def _looks_sexagesimal_triplet(tokens: Sequence[str]) -> bool:
    if len(tokens) != 3:
        return False
    t0 = tokens[0].replace("−", "-").replace("–", "-")
    return bool(
        _SEXAGESIMAL_INT_RE.match(t0)
        and _SEXAGESIMAL_MIN_RE.match(tokens[1])
        and _SEXAGESIMAL_SEC_RE.match(tokens[2])
    )


def _reassemble_whitespace_row(
    row: list[str], n_headers: int, columns: dict[str, int]
) -> list[str]:
    """Reassemble 3-token sexagesimal RA/Dec triplets in whitespace-delimited tables or reject."""
    if len(row) == n_headers:
        return row
    ra_idx = columns["ra"]
    dec_idx = columns["dec"]
    if len(row) == n_headers + 4:
        first_idx, second_idx = sorted((ra_idx, dec_idx))
        shift_second = second_idx + 2
        if (
            first_idx + 3 <= len(row)
            and shift_second + 3 <= len(row)
            and _looks_sexagesimal_triplet(row[first_idx : first_idx + 3])
            and _looks_sexagesimal_triplet(row[shift_second : shift_second + 3])
        ):
            merged = (
                row[:first_idx]
                + [" ".join(row[first_idx : first_idx + 3])]
                + row[first_idx + 3 : shift_second]
                + [" ".join(row[shift_second : shift_second + 3])]
                + row[shift_second + 3 :]
            )
            if len(merged) == n_headers:
                return merged
    elif len(row) == n_headers + 2:
        candidates = []
        for idx in (ra_idx, dec_idx):
            if idx + 3 <= len(row) and _looks_sexagesimal_triplet(row[idx : idx + 3]):
                merged = row[:idx] + [" ".join(row[idx : idx + 3])] + row[idx + 3 :]
                if len(merged) == n_headers:
                    candidates.append(merged)
        if len(candidates) == 1:
            return candidates[0]
    raise ValueError(f"Expected {n_headers} whitespace-separated columns, got {len(row)}.")


def load_csv_catalogue(text: str, *, name: str = "Catalogue") -> SkyModelDescriptor:
    """Convert CSV, TSV, semicolon-, pipe-, or whitespace-separated sources to SKASim rows.

    Accepts VizieR conventions: ``RAJ2000``/``DEJ2000`` columns, sexagesimal coordinates,
    flux/frequency/size unit suffixes or parenthetical headers (e.g. ``mJy``, ``uJy``, ``MHz``),
    optional VizieR unit/rule lines below the header, and blank optional cells.
    """
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError("The catalogue is empty.")
    first = lines[0]
    is_whitespace = False
    if "\t" in first:
        rows = csv.reader(StringIO("\n".join(lines)), delimiter="\t")
    elif "," in first:
        rows = csv.reader(StringIO("\n".join(lines)), delimiter=",")
    elif ";" in first:
        rows = csv.reader(StringIO("\n".join(lines)), delimiter=";")
    elif "|" in first:
        rows = csv.reader(StringIO("\n".join(lines)), delimiter="|")
    else:
        is_whitespace = True
        rows = iter([line.split() for line in lines])
    raw_headers = next(rows)
    parsed_headers = [_split_header_and_unit(h) for h in raw_headers]
    header_names = [h for h, _ in parsed_headers]
    header_units = [unit for _, unit in parsed_headers]

    columns: dict[str, int] = {}
    col_units: dict[str, str | None] = {}
    for key, aliases in _CSV_ALIASES.items():
        for alias in aliases:
            if alias in header_names:
                idx = header_names.index(alias)
                columns[key] = idx
                col_units[key] = header_units[idx]
                break
    # Fallback: recognise custom flux columns like "S1400 (mJy)" or "F_tot_mJy".
    if "I" not in columns:
        for idx, (hname, hunit) in enumerate(parsed_headers):
            if idx in columns.values():
                continue
            if re.match(r"^(?:s|f|flux|i|stokes_i|sint|s_int)[a-z0-9._-]*$", hname) and (
                hunit is not None
                and _BEAM_SUFFIX_RE.sub("", hunit.replace("µ", "u").replace("μ", "u"))
                .strip()
                .replace(" ", "")
                in _FLUX_UNIT_SCALE
                or hname.endswith(("_mjy", "_ujy", "_jy"))
            ):
                columns["I"] = idx
                col_units["I"] = hunit
                break

    if not {"ra", "dec", "I"} <= columns.keys():
        raise ValueError(
            "Catalogue requires RA (or RAJ2000), Dec (or DEJ2000), and I/flux columns."
        )
    raw_rows = list(rows)
    start_row = 2
    while raw_rows and _is_separator_row(raw_rows[0]):
        raw_rows.pop(0)
        start_row += 1
    if raw_rows and (row_units := _extract_unit_row(raw_rows[0], columns)):
        for field_name, unit_str in row_units.items():
            if not col_units.get(field_name):
                col_units[field_name] = unit_str
        raw_rows.pop(0)
        start_row += 1
        while raw_rows and _is_separator_row(raw_rows[0]):
            raw_rows.pop(0)
            start_row += 1

    defaults = dict.fromkeys(CatalogSource.model_fields, 0.0)
    defaults.update(ref_freq=1.4e9, spec_index=-0.7)
    required = {"ra", "dec", "I"}
    parsed_dicts = []
    for index, row in enumerate(raw_rows, start=start_row):
        if _is_separator_row(row) or not any(c.strip() for c in row):
            continue
        fields = defaults.copy()
        try:
            if is_whitespace:
                row = _reassemble_whitespace_row(list(row), len(raw_headers), columns)
            for field_name, column in columns.items():
                raw_cell = row[column].strip() if column < len(row) else ""
                if field_name not in required and raw_cell.lower() in _NULL_TOKENS:
                    continue
                if field_name == "ra":
                    fields["ra"] = _parse_coord_deg(
                        raw_cell, is_ra=True, unit_hint=col_units.get("ra")
                    )
                elif field_name == "dec":
                    fields["dec"] = _parse_coord_deg(
                        raw_cell, is_ra=False, unit_hint=col_units.get("dec")
                    )
                else:
                    fields[field_name] = float(raw_cell) * _unit_scale(
                        field_name, col_units.get(field_name)
                    )
            _normalize_gaussian_axes(fields)
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Invalid catalogue row {index}. {exc}") from exc
        parsed_dicts.append(fields)
    if not parsed_dicts:
        raise ValueError("A component catalogue requires at least one source.")
    try:
        sources = _CATALOGUE.validate_python(parsed_dicts)
    except Exception:
        sources = []
        for index, fields in enumerate(parsed_dicts, start=start_row):
            try:
                sources.append(CatalogSource.model_validate(fields))
            except ValueError as exc:
                raise ValueError(f"Invalid catalogue row {index}. {exc}") from exc
    model = SkyModelDescriptor(kind="component_sky_model", name=name, sources=tuple(sources))
    return _converted_catalogue(model)


_VOTABLE_UCD_PREFIXES: dict[str, tuple[str, ...]] = {
    "ra": ("pos.eq.ra",),
    "dec": ("pos.eq.dec",),
    "I": ("phot.flux.density",),
    "spec_index": ("spect.index",),
    "major_axis": ("phys.angsize.smajaxis",),
    "minor_axis": ("phys.angsize.sminaxis",),
    "pa": ("pos.posang",),
    "ref_freq": ("em.freq",),
    "obs_redshift": ("src.redshift",),
}


def load_votable_catalogue(data: str | bytes, *, name: str = "Catalogue") -> SkyModelDescriptor:
    """Load a VOTable (.vot/.xml) source catalogue (e.g. from VizieR) into SKASim format."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    try:
        vot = parse_votable(BytesIO(raw))
        table = vot.get_first_table().to_table()
    except Exception as exc:
        raise ValueError(f"{name}: could not parse VOTable ({exc}).") from exc
    if len(table) == 0:
        raise ValueError("A component catalogue requires at least one source.")

    col_names = list(table.colnames)
    lower_names = [_split_header_and_unit(c)[0] for c in col_names]
    ucds = [
        str(getattr(table[c].meta, "get", lambda *_: "")("ucd") or "").lower() for c in col_names
    ]
    # Also read field UCDs directly from VOTable Field objects when astropy strips them from meta.
    vot_fields = list(vot.get_first_table().fields)
    for idx, field in enumerate(vot_fields):
        if idx < len(ucds) and not ucds[idx] and field.ucd:
            ucds[idx] = str(field.ucd).lower()

    columns: dict[str, str] = {}
    for key, aliases in _CSV_ALIASES.items():
        for alias in aliases:
            if alias in lower_names:
                columns[key] = col_names[lower_names.index(alias)]
                break
    for key, prefixes in _VOTABLE_UCD_PREFIXES.items():
        if key in columns:
            continue
        for idx, ucd in enumerate(ucds):
            if any(ucd.startswith(p) for p in prefixes) and col_names[idx] not in columns.values():
                columns[key] = col_names[idx]
                break

    if not {"ra", "dec", "I"} <= columns.keys():
        raise ValueError(
            "VOTable requires RA (or RAJ2000 / pos.eq.ra), Dec (or DEJ2000 / pos.eq.dec), "
            "and flux (I / phot.flux.density) columns."
        )

    defaults = dict.fromkeys(CatalogSource.model_fields, 0.0)
    defaults.update(ref_freq=1.4e9, spec_index=-0.7)
    required = {"ra", "dec", "I"}
    parsed_dicts = []
    for row_idx in range(len(table)):
        fields = defaults.copy()
        try:
            for field_name, col_name in columns.items():
                col = table[col_name]
                val = col[row_idx]
                if np.ma.is_masked(val):
                    if field_name in required:
                        raise ValueError(f"missing required column {col_name!r}")
                    continue
                unit_obj = col.unit
                unit_str = (
                    str(unit_obj) if unit_obj is not None else _split_header_and_unit(col_name)[1]
                )
                if isinstance(val, (bytes, np.bytes_)):
                    val = val.decode("utf-8", errors="replace")
                if isinstance(val, str):
                    sval = val.strip()
                    if field_name not in required and sval.lower() in _NULL_TOKENS:
                        continue
                    if field_name in ("ra", "dec"):
                        fields[field_name] = _parse_coord_deg(
                            sval, is_ra=(field_name == "ra"), unit_hint=unit_str
                        )
                    else:
                        fields[field_name] = float(sval) * _unit_scale(field_name, unit_str)
                else:
                    fval = float(val)
                    if not np.isfinite(fval):
                        if field_name in required:
                            raise ValueError(f"non-finite value in column {col_name!r}")
                        continue
                    if field_name == "ra":
                        if unit_obj is not None:
                            if unit_obj in (u.hour, u.hourangle) or str(
                                unit_obj
                            ).strip().lower() in ("h", "hr", "hour", "hours", "hourangle"):
                                fields["ra"] = fval * 15.0
                            else:
                                fields["ra"] = float((fval * unit_obj).to_value(u.deg))
                        elif unit_str:
                            fields["ra"] = _parse_coord_deg(
                                str(fval), is_ra=True, unit_hint=unit_str
                            )
                        else:
                            fields["ra"] = fval
                    elif field_name == "dec":
                        if unit_obj is not None:
                            fields["dec"] = float((fval * unit_obj).to_value(u.deg))
                        elif unit_str:
                            fields["dec"] = _parse_coord_deg(
                                str(fval), is_ra=False, unit_hint=unit_str
                            )
                        else:
                            fields["dec"] = fval
                    elif field_name in ("I", "Q", "U", "V") and unit_obj is not None:
                        try:
                            fields[field_name] = float((fval * unit_obj).to_value(u.Jy))
                        except (ValueError, u.UnitConversionError):
                            fields[field_name] = fval * _unit_scale(field_name, str(unit_obj))
                    elif field_name == "ref_freq" and unit_obj is not None:
                        try:
                            fields[field_name] = float((fval * unit_obj).to_value(u.Hz))
                        except (ValueError, u.UnitConversionError):
                            fields[field_name] = fval * _unit_scale(field_name, str(unit_obj))
                    elif field_name in ("major_axis", "minor_axis") and unit_obj is not None:
                        try:
                            fields[field_name] = float((fval * unit_obj).to_value(u.arcsec))
                        except (ValueError, u.UnitConversionError):
                            fields[field_name] = fval * _unit_scale(field_name, str(unit_obj))
                    else:
                        fields[field_name] = fval * _unit_scale(field_name, unit_str)
            _normalize_gaussian_axes(fields)
        except (ValueError, u.UnitConversionError) as exc:
            raise ValueError(f"Invalid VOTable row {row_idx + 1}. {exc}") from exc
        parsed_dicts.append(fields)

    try:
        sources = _CATALOGUE.validate_python(parsed_dicts)
    except Exception:
        sources = []
        for idx, fields in enumerate(parsed_dicts, start=1):
            try:
                sources.append(CatalogSource.model_validate(fields))
            except ValueError as exc:
                raise ValueError(f"Invalid VOTable row {idx}. {exc}") from exc
    model = SkyModelDescriptor(kind="component_sky_model", name=name, sources=tuple(sources))
    return _converted_catalogue(model)


def _looks_like_votable(text: str) -> bool:
    head = text.lstrip()[:512].lower()
    return "<votable" in head or (head.startswith("<?xml") and "votable" in head)


def load_catalogue(path: str | Path, *, name: str | None = None) -> SkyModelDescriptor:
    """Load a JSON, CSV, TSV, TXT, or VOTable catalogue. ``path`` is the .json export path."""
    file = Path(path).expanduser()
    name = name or file.name
    suffix = file.suffix.lower()
    raw_bytes = file.read_bytes()
    is_vot_xml = suffix == ".xml" and b"VOTABLE" in raw_bytes[:2048].upper()
    if suffix in (".vot", ".votable") or is_vot_xml:
        model = load_votable_catalogue(raw_bytes, name=name)
        return replace(model, path=str(file.with_suffix(".json")))
    text = raw_bytes.decode("utf-8-sig")
    if _looks_like_votable(text):
        model = load_votable_catalogue(raw_bytes, name=name)
        return replace(model, path=str(file.with_suffix(".json")))
    has_json_suffix = suffix == ".json"
    if not has_json_suffix and not text.lstrip().startswith("["):
        model = load_csv_catalogue(text, name=name)
    else:
        model = load_json_catalogue(text, name=name)
        if not has_json_suffix:  # SKASim chooses its reader by the file suffix.
            model = _converted_catalogue(model)
    return replace(model, path=str(file if has_json_suffix else file.with_suffix(".json")))


def footprint_radius_deg(model: SkyModelDescriptor, center: SkyCoord) -> float:
    """Find the farthest pixel-edge corner from the phase centre."""
    if model.wcs is None or model.spatial_shape is None:
        raise ValueError("A footprint requires an image with a celestial WCS.")
    ny, nx = model.spatial_shape
    corners = model.wcs.pixel_to_world(
        [-0.5, nx - 0.5, nx - 0.5, -0.5],
        [-0.5, -0.5, ny - 0.5, ny - 0.5],
    )
    return float(corners.separation(center).deg.max())


def cube_misses_band(model: SkyModelDescriptor, frequency_mhz: float, bandwidth_mhz: float) -> bool:
    """Whether a cube has no frequency in common with the band. SKASim stops on such a cube."""
    bounds = model.frequency_range_hz if model.kind == "spectral_cube" else None
    if bounds is None:
        return False
    low, high = (edge / 1e6 for edge in bounds)
    return high <= frequency_mhz - bandwidth_mhz / 2 or low >= frequency_mhz + bandwidth_mhz / 2


def validate_models(
    models: Sequence[SkyModelDescriptor],
    *,
    center: SkyCoord | None = None,
    frequency_mhz: float | None = None,
    bandwidth_mhz: float | None = None,
    channel_width_mhz: float | None = None,
    simulation_fov_deg: float | None = None,
    power_fwhm_deg: float | None = None,
    pb_provenance: Provenance = Provenance.SKASIM_RULE,
) -> list[DiagnosticCheck]:
    """Collect file checks and checks that depend on the resolved observation."""
    checks = []
    n_components = sum(model.kind == "component_sky_model" for model in models)
    if n_components > 1:
        # SKASim accepts one component_sky_model; the planner's export merges them by default
        # (models/combined_catalogue.json) and refuses the export only when merging is off.
        checks.append(
            DiagnosticCheck(
                severity=Severity.INFO,
                source="SKASim schema",
                field="models",
                code="multiple_component_models",
                message=(
                    f"{n_components} component catalogues are selected. SKASim accepts one "
                    "component_sky_model, so the export merges them into "
                    "models/combined_catalogue.json."
                ),
            )
        )
    for model in models:
        checks.extend(model.checks)
        if model.kind == "continuum_i_alpha" and model.alpha is None:
            checks.append(
                _check(
                    model,
                    Severity.ERROR,
                    "missing_alpha",
                    "A continuum_i_alpha model requires an alpha map.",
                )
            )
        if model.kind == "spectral_cube":
            bounds = model.frequency_range_hz
            if bounds is not None and frequency_mhz is not None and bandwidth_mhz is not None:
                low, high = (edge / 1e6 for edge in bounds)
                obs_low = frequency_mhz - bandwidth_mhz / 2
                obs_high = frequency_mhz + bandwidth_mhz / 2
                tol = 0.01 * bandwidth_mhz
                ranges = (
                    f"Cube range [{low:.6g}, {high:.6g}] MHz {{}} the "
                    f"observing band [{obs_low:.6g}, {obs_high:.6g}] MHz. {{}}"
                )
                if cube_misses_band(model, frequency_mhz, bandwidth_mhz):
                    text = ranges.format("does not overlap", "SKASim stops on this.")
                    checks.append(_check(model, Severity.ERROR, "cube_outside_band", text))
                elif low < obs_low - tol or high > obs_high + tol:
                    text = ranges.format(
                        "extends beyond", "The channels outside are not simulated."
                    )
                    checks.append(_check(model, Severity.WARNING, "cube_outside_band", text))
            edges = model.frequency_edges_hz
            if edges is not None and channel_width_mhz is not None:
                if channel_width_mhz * 1e6 > np.min(np.abs(np.diff(edges))) * (1 + 1e-6):
                    checks.append(
                        _check(
                            model,
                            Severity.WARNING,
                            "cube_channel_smoothing",
                            "MS channels are wider than cube channels. Rebinning smooths the line.",
                        )
                    )
        if model.specsys and model.specsys.strip().upper() not in ("TOPOCENT", "TOPO"):
            checks.append(
                _check(
                    model,
                    Severity.WARNING,
                    "cube_specsys_topocentric",
                    f"Model spectral frame is {model.specsys!r}; no Doppler conversion is "
                    "performed and SKASim treats channel frequencies as TOPOCENT.",
                    "Planner",
                )
            )
        if frequency_mhz is not None:
            cols = model.source_columns
            references = set(cols.unique_ref_freqs) if cols is not None else set()
            if model.reference_frequency_hz:
                references.add(model.reference_frequency_hz)
            for ref in sorted(references):
                if ref > 0 and not 0.5 <= frequency_mhz * 1e6 / ref <= 2:
                    checks.append(
                        _check(
                            model,
                            Severity.WARNING,
                            "model_frequency_extrapolation",
                            f"Fluxes at {ref / 1e6:g} MHz are extrapolated by more "
                            "than a factor of two in frequency.",
                            "Planner",
                        )
                    )
        if center is None or model.wcs is None:
            continue
        radius = footprint_radius_deg(model, center)
        if not np.isfinite(radius) or radius >= 90:
            checks.append(
                _check(
                    model,
                    Severity.ERROR,
                    "model_footprint",
                    "All image corners must project within 90° of the phase centre.",
                )
            )
        elif simulation_fov_deg is not None and radius > simulation_fov_deg / 2:
            checks.append(
                _check(
                    model,
                    Severity.WARNING,
                    "model_beyond_field",
                    f"The {radius:g}° footprint radius exceeds the simulation field.",
                )
            )
        elif power_fwhm_deg is not None and radius > power_fwhm_deg / 2:
            checks.append(
                _check(
                    model,
                    Severity.INFO,
                    "model_beyond_half_power",
                    "The footprint extends past the beam half-power radius.",
                    "SKASim runtime" if pb_provenance == Provenance.SKASIM_RULE else "Planner",
                )
            )
    return checks
