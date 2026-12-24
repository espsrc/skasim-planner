"""Pure-Python reader for CASA pagedimage directories (.model, .image, .tt0, .tt1)."""

from __future__ import annotations

import math
import struct
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from astropy import units as u
from astropy.wcs import WCS
from numpy.typing import NDArray

from .schemas import SkyModelDescriptor


def is_casa_image_dir(path: str | Path) -> bool:
    """Return True if `path` looks like a CASA pagedimage table directory."""
    p = Path(path).expanduser()
    return p.is_dir() and (p / "table.dat").is_file() and (p / "table.f0").is_file()


class _AipsReader:
    """Minimal big-endian casacore AipsIO reader for TableRecord & TiledStMan headers."""

    _MAX_DEPTH = 16
    _MAX_FIELDS = 1024
    _MAX_NDIM = 8
    _MAX_STRING_BYTES = 1_048_576
    _MAX_ARRAY_ELEMS = 256_000_000

    def __init__(self, buf: bytes, pos: int = 0) -> None:
        self.buf = buf
        self.pos = pos

    def _need(self, n: int) -> None:
        if n < 0 or self.pos < 0 or self.pos + n > len(self.buf):
            raise ValueError("Truncated CASA AipsIO record.")

    def bool(self) -> bool:
        self._need(1)
        v = self.buf[self.pos] != 0
        self.pos += 1
        return v

    def i8(self) -> int:
        self._need(1)
        (v,) = struct.unpack_from(">b", self.buf, self.pos)
        self.pos += 1
        return int(v)

    def u8(self) -> int:
        self._need(1)
        v = self.buf[self.pos]
        self.pos += 1
        return int(v)

    def i16(self) -> int:
        self._need(2)
        (v,) = struct.unpack_from(">h", self.buf, self.pos)
        self.pos += 2
        return int(v)

    def u16(self) -> int:
        self._need(2)
        (v,) = struct.unpack_from(">H", self.buf, self.pos)
        self.pos += 2
        return int(v)

    def i32(self) -> int:
        self._need(4)
        (v,) = struct.unpack_from(">i", self.buf, self.pos)
        self.pos += 4
        return int(v)

    def u32(self) -> int:
        self._need(4)
        (v,) = struct.unpack_from(">I", self.buf, self.pos)
        self.pos += 4
        return int(v)

    def i64(self) -> int:
        self._need(8)
        (v,) = struct.unpack_from(">q", self.buf, self.pos)
        self.pos += 8
        return int(v)

    def f32(self) -> float:
        self._need(4)
        (v,) = struct.unpack_from(">f", self.buf, self.pos)
        self.pos += 4
        return float(v)

    def f64(self) -> float:
        self._need(8)
        (v,) = struct.unpack_from(">d", self.buf, self.pos)
        self.pos += 8
        return float(v)

    def string(self) -> str:
        n = self.u32()
        if n > self._MAX_STRING_BYTES:
            raise ValueError(f"CASA AipsIO string length {n} exceeds limit.")
        self._need(n)
        raw = self.buf[self.pos : self.pos + n]
        self.pos += n
        return raw.decode("latin1").rstrip("\x00")

    def obj_head(self, *, top: bool = False) -> tuple[str, int, int]:
        if top:
            magic = self.u32()
            if magic != 0xBEBEBEBE:
                raise ValueError("Invalid CASA AipsIO magic header.")
        length = self.u32()
        if length < 8:
            raise ValueError(f"Invalid CASA AipsIO object length {length}.")
        end = self.pos - 4 + length
        if end < self.pos or end > len(self.buf):
            raise ValueError("Truncated CASA AipsIO object.")
        otype = self.string()
        ver = self.u32()
        if self.pos > end:
            raise ValueError("CASA AipsIO header exceeded object boundary.")
        return otype, ver, end

    def iposition(self) -> tuple[int, ...]:
        otype, ver, end = self.obj_head()
        if otype != "IPosition":
            raise ValueError(f"Expected IPosition, found {otype!r}")
        ndim = self.u32()
        if ndim > self._MAX_NDIM:
            raise ValueError(f"CASA IPosition rank {ndim} exceeds limit.")
        vals = tuple(self.i64() if ver >= 2 else self.i32() for _ in range(ndim))
        if self.pos > end:
            raise ValueError("CASA IPosition exceeded object boundary.")
        self.pos = end
        return vals

    def array(self, dt: int) -> NDArray[Any]:
        _, _, end = self.obj_head()
        ndim = self.u32()
        if ndim > self._MAX_NDIM:
            raise ValueError(f"CASA array rank {ndim} exceeds limit.")
        shape = tuple(self.u32() for _ in range(ndim))
        nelem = self.u32()
        if nelem > self._MAX_ARRAY_ELEMS:
            raise ValueError(f"CASA array element count {nelem} exceeds limit.")
        expected = math.prod(shape) if ndim > 0 else 0
        if ndim > 0 and expected != nelem:
            raise ValueError(f"CASA array shape {shape} inconsistent with element count {nelem}.")
        if dt == 13:
            nbytes = (nelem + 7) // 8
            self._need(nbytes)
            raw = np.frombuffer(self.buf, dtype=np.uint8, count=nbytes, offset=self.pos)
            arr: NDArray[Any] = np.unpackbits(raw, bitorder="little")[:nelem].astype(bool)
        elif dt == 24:
            arr = np.array([self.string() for _ in range(nelem)], dtype=object)
        else:
            np_dt = {
                14: ">i1",
                15: ">u1",
                16: ">i2",
                17: ">u2",
                18: ">i4",
                19: ">u4",
                20: ">f4",
                21: ">f8",
                22: ">c8",
                23: ">c16",
                30: ">i8",
            }.get(dt)
            if np_dt is None:
                raise ValueError(f"Unsupported CASA array data type {dt}")
            itemsize = np.dtype(np_dt).itemsize
            self._need(nelem * itemsize)
            arr = np.frombuffer(self.buf, dtype=np_dt, count=nelem, offset=self.pos).astype(
                np_dt.replace(">", "=")
            )
        if self.pos > end:
            raise ValueError("CASA array exceeded object boundary.")
        self.pos = end
        return arr.reshape(shape[::-1]).T if ndim > 1 else arr

    def record_desc(self, depth: int = 0) -> list[tuple[str, int, Any]]:
        if depth > self._MAX_DEPTH:
            raise ValueError("CASA RecordDesc nesting depth exceeded.")
        otype, ver, end = self.obj_head()
        if otype != "RecordDesc":
            raise ValueError(f"Expected RecordDesc, found {otype!r}")
        nfields = self.i32()
        if not 0 <= nfields <= self._MAX_FIELDS:
            raise ValueError(f"Invalid CASA RecordDesc field count {nfields}.")
        fields = []
        array_dts = {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 30}
        for _ in range(nfields):
            name = self.string()
            dt = self.i32()
            sub: Any = None
            if dt == 12:
                sub = self.string()
            elif dt in array_dts:
                sub = self.iposition()
                if ver == 1:
                    _ = self.string()
            elif dt == 25:
                sub = self.record_desc(depth + 1)
            if ver == 1 and dt not in array_dts:
                _ = self.string()
            elif ver >= 2:
                _ = self.string()
            fields.append((name, dt, sub))
        if self.pos > end:
            raise ValueError("CASA RecordDesc exceeded object boundary.")
        self.pos = end
        return fields

    def table_record(self, depth: int = 0) -> dict[str, Any]:
        if depth > self._MAX_DEPTH:
            raise ValueError("CASA TableRecord nesting depth exceeded.")
        otype, _, end = self.obj_head()
        if otype not in ("TableRecord", "Record"):
            raise ValueError(f"Expected TableRecord, found {otype!r}")
        fields = self.record_desc(depth)
        _ = self.i32()
        out: dict[str, Any] = {}
        for name, dt, _sub in fields:
            if dt == 0:
                out[name] = self.bool()
            elif dt == 1:
                out[name] = self.i8()
            elif dt == 2:
                out[name] = self.u8()
            elif dt == 3:
                out[name] = self.i16()
            elif dt == 4:
                out[name] = self.u16()
            elif dt == 5:
                out[name] = self.i32()
            elif dt == 6:
                out[name] = self.u32()
            elif dt == 7:
                out[name] = self.f32()
            elif dt == 8:
                out[name] = self.f64()
            elif dt == 9:
                out[name] = complex(self.f32(), self.f32())
            elif dt == 10:
                out[name] = complex(self.f64(), self.f64())
            elif dt == 11:
                out[name] = self.string()
            elif dt == 12:
                out[name] = self.string()
            elif dt == 25:
                out[name] = self.table_record(depth + 1)
            elif dt == 29:
                out[name] = self.i64()
            else:
                out[name] = self.array(dt)
        if self.pos > end:
            raise ValueError("CASA TableRecord exceeded object boundary.")
        self.pos = end
        return out


def _read_casa_keywords(table_dir: Path) -> dict[str, Any]:
    buf = (table_dir / "table.dat").read_bytes()
    marker = b"\x00\x00\x00\x0bTableRecord"
    hit = buf.find(marker)
    if hit < 4:
        raise ValueError(f"No TableRecord keywords found in {table_dir / 'table.dat'}")
    try:
        return _AipsReader(buf, hit - 4).table_record()
    except ValueError:
        raise
    except (struct.error, IndexError, KeyError, OverflowError, UnicodeDecodeError) as exc:
        raise ValueError(f"Corrupt CASA keyword table in {table_dir / 'table.dat'}: {exc}") from exc


def _read_casa_tiled_array(table_dir: Path) -> NDArray[np.float32]:
    f0 = (table_dir / "table.f0").read_bytes()
    marker = b"\x00\x00\x00\x0aTiledStMan"
    idx = f0.find(marker)
    if idx < 0:
        raise ValueError(f"{table_dir} does not use a CASA TiledStMan image column.")
    try:
        pos = idx + len(marker)
        (ver,) = struct.unpack_from(">I", f0, pos)
        pos += 4
        big_endian = True
        if ver >= 2:
            big_endian = f0[pos] != 0
            pos += 1
        _seqnr, nrrow, _nrcol, dtype = struct.unpack_from(">IIII", f0, pos)
        if nrrow != 1:
            raise ValueError(f"Unsupported multi-row CASA image table (nrows={nrrow}).")
        ipos: list[tuple[int, ...]] = []
        search = pos
        ip_marker = b"\x00\x00\x00\x09IPosition"
        while True:
            hit = f0.find(ip_marker, search)
            if hit < 0:
                break
            iver, ndim = struct.unpack_from(">II", f0, hit + len(ip_marker))
            if ndim == 0 or ndim > _AipsReader._MAX_NDIM:
                search = hit + len(ip_marker) + 8
                continue
            fmt = f">{ndim}q" if iver >= 2 else f">{ndim}i"
            end_pos = hit + len(ip_marker) + 8 + struct.calcsize(fmt)
            if end_pos > len(f0):
                break
            vals = tuple(int(x) for x in struct.unpack_from(fmt, f0, hit + len(ip_marker) + 8))
            ipos.append(vals)
            search = end_pos
        if len(ipos) < 2:
            raise ValueError(f"Could not read cube/tile shape from {table_dir / 'table.f0'}")
        cube_shape, tile_shape = ipos[-2], ipos[-1]
        if (
            len(cube_shape) != len(tile_shape)
            or not cube_shape
            or any(s <= 0 for s in cube_shape)
            or any(t <= 0 for t in tile_shape)
        ):
            raise ValueError(f"Inconsistent CASA tile geometry in {table_dir}")

        tsm_files = sorted(table_dir.glob("table.f0_TSM*"))
        if not tsm_files:
            raise ValueError(f"Missing pixel data file table.f0_TSM0 in {table_dir}")
        np_code = {7: "f4", 8: "f8", 5: "i4", 6: "u4", 3: "i2", 4: "u2"}.get(dtype)
        if np_code is None:
            raise ValueError(f"Unsupported CASA image pixel data type code {dtype}")
        endian_ch = ">" if big_endian else "<"
        c_cube = cube_shape[::-1]
        c_tile = tile_shape[::-1]
        c_ntiles = tuple(math.ceil(s / t) for s, t in zip(c_cube, c_tile, strict=True))
        n_total = math.prod(c_ntiles) * math.prod(c_tile)
        if n_total > _AipsReader._MAX_ARRAY_ELEMS:
            raise ValueError(f"CASA image array size {n_total} exceeds maximum allowed elements.")
        tsm_bytes = tsm_files[0].read_bytes()
        dt_obj = np.dtype(endian_ch + np_code)
        if len(tsm_bytes) < n_total * dt_obj.itemsize:
            raise ValueError(f"Truncated CASA pixel tile file {tsm_files[0].name}.")
        raw = np.frombuffer(tsm_bytes, dtype=dt_obj, count=n_total)
        d = len(c_cube)
        perm = [ax for pair in range(d) for ax in (pair, pair + d)]
        padded = tuple(nt * t for nt, t in zip(c_ntiles, c_tile, strict=True))
        sliced = (
            raw.reshape(*c_ntiles, *c_tile)
            .transpose(perm)
            .reshape(padded)[tuple(slice(0, s) for s in c_cube)]
        )
        out = np.array(sliced, dtype=np.float32, copy=True)
        np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return out
    except ValueError:
        raise
    except (struct.error, IndexError, KeyError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"Corrupt CASA tiled image data in {table_dir}: {exc}") from exc


def _extract_casa_wcs_and_axes(
    coords: dict[str, Any], c_shape: tuple[int, ...]
) -> tuple[WCS, int, int, int | None, int | None, int, dict[str, Any] | None]:
    ndim = len(c_shape)
    dir_idx: int | None = None
    dir_rec: dict[str, Any] | None = None
    stokes_axis_np: int | None = None
    stokes_i_index = 0
    spec_axis_np: int | None = None
    spec_rec: dict[str, Any] | None = None

    for key, val in coords.items():
        if not isinstance(val, dict):
            continue
        if key.startswith("direction"):
            dir_idx = int(key.replace("direction", ""))
            dir_rec = val
        elif key.startswith("stokes"):
            s_idx = int(key.replace("stokes", ""))
            labels = [str(s).strip().upper() for s in val.get("stokes", [])]
            if labels and "I" not in labels:
                raise ValueError(f"CASA image Stokes axis {labels} does not contain Stokes I.")
            pmap = coords.get(f"pixelmap{s_idx}")
            if pmap is not None and len(pmap) == 1 and int(pmap[0]) >= 0:
                stokes_axis_np = ndim - 1 - int(pmap[0])
                if "I" in labels:
                    stokes_i_index = labels.index("I")
        elif key.startswith("spectral"):
            sp_idx = int(key.replace("spectral", ""))
            spec_rec = val
            pmap = coords.get(f"pixelmap{sp_idx}")
            if pmap is not None and len(pmap) == 1 and int(pmap[0]) >= 0:
                spec_axis_np = ndim - 1 - int(pmap[0])

    if dir_rec is None or dir_idx is None:
        raise ValueError("CASA image lacks a celestial direction coordinate.")
    dir_pmap = coords.get(f"pixelmap{dir_idx}")
    if dir_pmap is None or len(dir_pmap) != 2:
        raise ValueError("CASA direction coordinate requires two spatial pixel axes.")
    x_axis_np = ndim - 1 - int(dir_pmap[0])
    y_axis_np = ndim - 1 - int(dir_pmap[1])

    proj = str(dir_rec.get("projection", "SIN")).strip() or "SIN"
    units_raw = [str(x).strip() for x in dir_rec.get("units", ("rad", "rad"))]
    u0, u1 = u.Unit(units_raw[0]), u.Unit(units_raw[1])
    crval = np.asarray(dir_rec["crval"], dtype=float)
    cdelt = np.asarray(dir_rec["cdelt"], dtype=float)
    crpix = np.asarray(dir_rec["crpix"], dtype=float)

    system = str(dir_rec.get("system", "J2000")).strip().upper()
    wcs = WCS(naxis=2)
    if system in ("GALACTIC", "GAL"):
        wcs.wcs.ctype = [f"GLON-{proj}", f"GLAT-{proj}"]
    elif system == "B1950":
        wcs.wcs.ctype = [f"RA---{proj}", f"DEC--{proj}"]
        wcs.wcs.radesys = "FK4"
        wcs.wcs.equinox = 1950.0
    elif system in ("J2000", "ICRS"):
        # Radio-interferometric CASA/WSClean "J2000" phase centres share the ICRF/ICRS tie
        # with FITS headers lacking RADESYS and SKASim sky catalogues (avoiding a ~23 mas FK5 bias).
        wcs.wcs.ctype = [f"RA---{proj}", f"DEC--{proj}"]
        wcs.wcs.radesys = "ICRS"
    elif system == "FK5":
        wcs.wcs.ctype = [f"RA---{proj}", f"DEC--{proj}"]
        wcs.wcs.radesys = "FK5"
        wcs.wcs.equinox = 2000.0
    else:
        raise ValueError(f"Unsupported CASA direction coordinate system {system!r}.")
    wcs.wcs.crval = [
        float((crval[0] * u0).to_value(u.deg)),
        float((crval[1] * u1).to_value(u.deg)),
    ]
    wcs.wcs.cdelt = [
        float((cdelt[0] * u0).to_value(u.deg)),
        float((cdelt[1] * u1).to_value(u.deg)),
    ]
    # CASA crpix is 0-based; FITS WCS crpix is 1-based.
    wcs.wcs.crpix = [float(crpix[0]) + 1.0, float(crpix[1]) + 1.0]
    if "pc" in dir_rec:
        pc = np.asarray(dir_rec["pc"], dtype=float)
        if pc.shape == (2, 2):
            wcs.wcs.pc = pc
    if "longpole" in dir_rec:
        wcs.wcs.lonpole = float(dir_rec["longpole"])
    if "latpole" in dir_rec:
        wcs.wcs.latpole = float(dir_rec["latpole"])

    return wcs, x_axis_np, y_axis_np, stokes_axis_np, spec_axis_np, stokes_i_index, spec_rec


def _casa_beam(keywords: dict) -> tuple[float, float] | None:
    """Restoring beam (major, minor FWHM in deg) of a CASA image, if it has a single one."""
    info = keywords.get("imageinfo")
    beam = info.get("restoringbeam") if isinstance(info, dict) else None
    try:
        major, minor = (
            u.Quantity(float(beam[key]["value"]), str(beam[key]["unit"])).to_value(u.deg)
            for key in ("major", "minor")
        )
    except (KeyError, TypeError, ValueError):
        return None
    return major, minor


def load_casa_image(
    source_dir: str | Path,
    *,
    tt1_dir: str | Path | None = None,
    reference_frequency_hz: float | None = None,
    name: str | None = None,
) -> SkyModelDescriptor:
    """Load a CASA pagedimage directory (.model, .image, .tt0) as a SkyModelDescriptor."""
    from ..provenance import CheckSeverity as Severity
    from .loaders import _check, _matching_celestial_wcs, finish_image

    path = Path(source_dir).expanduser().resolve()
    if not is_casa_image_dir(path):
        raise ValueError(
            f"{path} is not a valid CASA image directory (missing table.dat/table.f0)."
        )

    kw = _read_casa_keywords(path)
    arr = _read_casa_tiled_array(path)
    coords = kw.get("coords")
    if not isinstance(coords, dict):
        raise ValueError(f"{path} has no CASA coordinate record.")
    bunit = str(kw.get("units") or "Jy/pixel").strip() or "Jy/pixel"

    beam = _casa_beam(kw)

    wcs, x_ax, y_ax, stokes_ax, spec_ax, stokes_i, spec_rec = _extract_casa_wcs_and_axes(
        coords, arr.shape
    )

    # Extract spectral sampling in Hz
    ref_hz = reference_frequency_hz
    spec_crval_hz = 1.4e9
    spec_cdelt_hz = 1.0e6
    spec_crpix_0 = 0.0
    specsys: str | None = None
    if isinstance(spec_rec, dict):
        unit_hz = u.Unit(str(spec_rec.get("unit") or "Hz").strip()).to(u.Hz)
        specsys = str(spec_rec.get("system") or "").strip() or None
        swcs = spec_rec.get("wcs")
        if isinstance(swcs, dict):
            spec_crval_hz = float(swcs.get("crval", 1.4e9)) * unit_hz
            spec_cdelt_hz = float(swcs.get("cdelt", 1.0e6)) * unit_hz
            spec_crpix_0 = float(swcs.get("crpix", 0.0))
            if ref_hz is None and spec_crval_hz > 0:
                ref_hz = spec_crval_hz

    # Select Stokes I and reorder remaining axes to (y, x) or (freq, y, x)
    n_chan = arr.shape[spec_ax] if spec_ax is not None else 1
    idx: list[int | slice] = [0] * arr.ndim
    idx[x_ax] = slice(None)
    idx[y_ax] = slice(None)
    if stokes_ax is not None:
        idx[stokes_ax] = min(stokes_i, arr.shape[stokes_ax] - 1)
    if spec_ax is not None and n_chan > 1:
        idx[spec_ax] = slice(None)
        rem = [ax for ax in range(arr.ndim) if ax in (spec_ax, y_ax, x_ax)]
        sub = arr[tuple(idx)]
        order = [rem.index(spec_ax), rem.index(y_ax), rem.index(x_ax)]
        cube = np.ascontiguousarray(np.transpose(sub, order), dtype=np.float32)
        ch = np.arange(n_chan, dtype=np.float64)
        freqs = spec_crval_hz + (ch - spec_crpix_0) * spec_cdelt_hz
        edges = (
            spec_crval_hz
            + (np.arange(n_chan + 1, dtype=np.float64) - 0.5 - spec_crpix_0) * spec_cdelt_hz
        )
        model = SkyModelDescriptor(
            kind="spectral_cube",
            name=name or path.name,
            path=str(path),
            data=cube,
            wcs=wcs,
            bunit=bunit,
            frequencies_hz=freqs,
            frequency_edges_hz=edges,
            specsys=specsys,
        )
        return finish_image(model, beam, plain=False)  # SKASim reads cubes from FITS only

    sub_2d = arr[tuple(idx)]
    rem_2d = [ax for ax in range(arr.ndim) if ax in (y_ax, x_ax)]
    if rem_2d != [y_ax, x_ax]:
        sub_2d = sub_2d.T
    model = finish_image(
        SkyModelDescriptor(
            kind="casa_taylor_terms",
            name=name or path.name,
            path=str(path),
            data=np.ascontiguousarray(sub_2d, dtype=np.float32),
            wcs=wcs,
            bunit=bunit,
            reference_frequency_hz=ref_hz or 1.4e9,
        ),
        beam,
    )
    data_2d = model.data
    assert data_2d is not None

    alpha_desc: SkyModelDescriptor | None = None
    tt1_clean: NDArray[np.float32] | None = None
    extra_checks = []
    if tt1_dir is not None:
        tt1_path = Path(tt1_dir).expanduser().resolve()
        tt1_desc = load_casa_image(tt1_path, name=tt1_path.name)
        if tt1_desc.spatial_shape != data_2d.shape:
            raise ValueError(
                f"CASA tt1 shape {tt1_desc.spatial_shape} does not match tt0 shape {data_2d.shape}."
            )
        assert tt1_desc.data is not None
        tt1_clean = np.array(tt1_desc.data, dtype=np.float32, copy=True)
        np.nan_to_num(tt1_clean, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            raw_alpha = np.where(np.abs(data_2d) > 0, tt1_clean / data_2d, 0.0)
        raw_alpha = np.nan_to_num(raw_alpha, copy=False, nan=0.0, posinf=50.0, neginf=-50.0)
        alpha_arr = np.clip(raw_alpha, -50.0, 50.0).astype(np.float32)
        alpha_desc = SkyModelDescriptor(
            kind="alpha",
            name=tt1_path.name,
            path=str(tt1_path),
            data=alpha_arr,
            wcs=tt1_desc.wcs or wcs,
            bunit="",
        )

    model = replace(model, alpha=alpha_desc, tt1_data=tt1_clean)
    if tt1_dir is not None and alpha_desc is not None and alpha_desc.wcs is not None:
        if not _matching_celestial_wcs(wcs, alpha_desc.wcs):
            extra_checks.append(
                _check(
                    model,
                    Severity.ERROR,
                    "alpha_wcs",
                    "CASA tt0 and tt1 require matching celestial WCS.",
                )
            )
    return replace(model, checks=(*model.checks, *extra_checks))
