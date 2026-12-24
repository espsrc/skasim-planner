"""Unit and API tests for pure-Python CASA pagedimage (.model / .image / .tt0 / .tt1) support."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from skasim_planner.api.app import create_app
from skasim_planner.models import (
    is_casa_image_dir,
    load_casa_image,
    load_spectral_cube,
    load_stokes_i_fits,
)


def _aips_str(s: str) -> bytes:
    raw = s.encode("latin1")
    return struct.pack(">I", len(raw)) + raw


def _aips_obj(otype: str, ver: int, body: bytes) -> bytes:
    payload = _aips_str(otype) + struct.pack(">I", ver) + body
    return struct.pack(">I", len(payload) + 4) + payload


def _aips_ipos(vals: tuple[int, ...]) -> bytes:
    return _aips_obj("IPosition", 1, struct.pack(f">I{len(vals)}i", len(vals), *vals))


def _encode_record(fields: dict[str, Any]) -> bytes:
    desc_parts = [struct.pack(">i", len(fields))]
    val_parts: list[bytes] = []

    for name, val in fields.items():
        if isinstance(val, str):
            desc_parts.append(_aips_str(name) + struct.pack(">i", 11) + _aips_str(""))
            val_parts.append(_aips_str(val))
        elif isinstance(val, float):
            desc_parts.append(_aips_str(name) + struct.pack(">i", 8) + _aips_str(""))
            val_parts.append(struct.pack(">d", val))
        elif isinstance(val, int):
            desc_parts.append(_aips_str(name) + struct.pack(">i", 5) + _aips_str(""))
            val_parts.append(struct.pack(">i", val))
        elif isinstance(val, dict):
            sub_desc, sub_vals = _encode_record_parts(val)
            desc_parts.append(_aips_str(name) + struct.pack(">i", 25) + sub_desc + _aips_str(""))
            val_parts.append(
                _aips_obj("TableRecord", 1, sub_desc + struct.pack(">i", 0) + sub_vals)
            )
        elif isinstance(val, list) and all(isinstance(x, str) for x in val):
            desc_parts.append(
                _aips_str(name) + struct.pack(">i", 24) + _aips_ipos((len(val),)) + _aips_str("")
            )
            arr_body = struct.pack(">III", 1, len(val), len(val)) + b"".join(
                _aips_str(x) for x in val
            )
            val_parts.append(_aips_obj("Array<String>", 3, arr_body))
        elif isinstance(val, np.ndarray) and val.dtype.kind == "i":
            arr = np.asfortranarray(val, dtype=">i4")
            desc_parts.append(
                _aips_str(name) + struct.pack(">i", 18) + _aips_ipos(arr.shape) + _aips_str("")
            )
            arr_body = struct.pack(f">I{arr.ndim}II", arr.ndim, *arr.shape, arr.size) + arr.tobytes(
                order="F"
            )
            val_parts.append(_aips_obj("Array<Int>", 3, arr_body))
        elif isinstance(val, np.ndarray) and val.dtype.kind == "f":
            arr = np.asfortranarray(val, dtype=">f8")
            desc_parts.append(
                _aips_str(name) + struct.pack(">i", 21) + _aips_ipos(arr.shape) + _aips_str("")
            )
            arr_body = struct.pack(f">I{arr.ndim}II", arr.ndim, *arr.shape, arr.size) + arr.tobytes(
                order="F"
            )
            val_parts.append(_aips_obj("Array<Double>", 3, arr_body))
        else:
            raise TypeError(f"Unsupported test record value: {type(val)}")

    rec_desc = _aips_obj("RecordDesc", 2, b"".join(desc_parts))
    return _aips_obj("TableRecord", 1, rec_desc + struct.pack(">i", 0) + b"".join(val_parts))


def _encode_record_parts(fields: dict[str, Any]) -> tuple[bytes, bytes]:
    full = _encode_record(fields)
    # Strip outer TableRecord header (4-byte len + 4+11 "TableRecord" + 4-byte ver = 23 bytes)
    inner = full[23:]
    (desc_len,) = struct.unpack_from(">I", inner, 0)
    rec_desc = inner[:desc_len]
    rec_vals = inner[desc_len + 4 :]
    return rec_desc, rec_vals


def write_synthetic_casa_image(
    dest_dir: Path,
    image_2d_or_3d: np.ndarray,
    *,
    crval_deg: tuple[float, float] = (150.0, -30.0),
    cdelt_arcsec: float = 1.0,
    ref_freq_hz: float = 5.0e9,
    chan_width_hz: float = 1.0e6,
    tile_xy: tuple[int, int] = (4, 4),
    bunit: str = "Jy/pixel",
    beam_arcsec: tuple[float, float] | None = None,
) -> Path:
    """Write a minimal casacore-compatible pagedimage directory for unit/API testing."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(image_2d_or_3d, dtype=np.float32)
    if arr.ndim == 2:
        ny, nx = arr.shape
        nchan = 1
        c_data = arr[np.newaxis, np.newaxis, :, :]  # (chan=1, stokes=1, dec=ny, ra=nx)
    elif arr.ndim == 3:
        nchan, ny, nx = arr.shape
        c_data = arr[:, np.newaxis, :, :]
    else:
        raise ValueError("Expected 2D or 3D array")

    rad_per_deg = math.pi / 180.0
    step_rad = (cdelt_arcsec / 3600.0) * rad_per_deg
    coords = {
        "direction0": {
            "system": "J2000",
            "projection": "SIN",
            "crval": np.array(
                [crval_deg[0] * rad_per_deg, crval_deg[1] * rad_per_deg], dtype=float
            ),
            "cdelt": np.array([-step_rad, step_rad], dtype=float),
            "crpix": np.array([(nx - 1) / 2.0, (ny - 1) / 2.0], dtype=float),
            "pc": np.eye(2, dtype=float),
            "units": ["rad", "rad"],
            "longpole": 180.0,
            "latpole": 0.0,
        },
        "stokes1": {"stokes": ["I"]},
        "spectral2": {
            "system": "LSRK",
            "restfreq": 1.42040575177e9,
            "wcs": {
                "ctype": "FREQ",
                "crval": float(ref_freq_hz),
                "cdelt": float(chan_width_hz),
                "crpix": 0.0,
                "pc": 1.0,
            },
        },
        "pixelmap0": np.array([0, 1], dtype=np.int32),
        "pixelmap1": np.array([2], dtype=np.int32),
        "pixelmap2": np.array([3], dtype=np.int32),
    }
    fields: dict[str, Any] = {"units": bunit, "coords": coords}
    if beam_arcsec is not None:
        sizes = zip(("major", "minor"), beam_arcsec, strict=True)
        beam = {key: {"value": float(size), "unit": "arcsec"} for key, size in sizes}
        fields["imageinfo"] = {"restoringbeam": beam}
    kw = _encode_record(fields)
    (dest_dir / "table.dat").write_bytes(b"\xbe\xbe\xbe\xbe\x00\x00\x00\x10" + kw)

    cube_shape_f = (nx, ny, 1, nchan)
    tx, ty = tile_xy
    tile_shape_f = (tx, ty, 1, 1)
    f0 = (
        b"\xbe\xbe\xbe\xbe"
        + _aips_str("TiledStMan")
        + struct.pack(">IBIIII", 2, 0, 0, 1, 1, 7)
        + _aips_ipos(cube_shape_f)
        + _aips_ipos(tile_shape_f)
    )
    (dest_dir / "table.f0").write_bytes(f0)

    c_cube = cube_shape_f[::-1]  # (nchan, 1, ny, nx)
    c_tile = tile_shape_f[::-1]  # (1, 1, ty, tx)
    c_ntiles = tuple(math.ceil(s / t) for s, t in zip(c_cube, c_tile, strict=True))
    padded = np.zeros(tuple(nt * t for nt, t in zip(c_ntiles, c_tile, strict=True)), dtype="<f4")
    padded[tuple(slice(0, s) for s in c_cube)] = c_data.astype("<f4")
    # Inverse of untile transpose: (nt0, t0, nt1, t1, nt2, t2, nt3, t3) -> (*c_ntiles, *c_tile)
    split_shape = [dim for nt, t in zip(c_ntiles, c_tile, strict=True) for dim in (nt, t)]
    inv_perm = [0, 2, 4, 6, 1, 3, 5, 7]
    tiled = padded.reshape(split_shape).transpose(inv_perm)
    (dest_dir / "table.f0_TSM0").write_bytes(tiled.tobytes(order="C"))
    return dest_dir


def test_load_casa_continuum_and_taylor_terms_and_cube(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    # Non-multiple of tile size (10x7 in 4x4 tiles) exercises tile unpadding.
    img = rng.uniform(0.0, 2.0, size=(7, 10)).astype(np.float32)
    img[3, 5] = 12.5
    tt0_dir = write_synthetic_casa_image(
        tmp_path / "src.model",
        img,
        crval_deg=(150.0, -30.0),
        cdelt_arcsec=0.5,
        ref_freq_hz=5.0e9,
        tile_xy=(4, 4),
    )
    assert is_casa_image_dir(tt0_dir)
    desc = load_casa_image(tt0_dir)
    assert desc.kind == "casa_taylor_terms"
    assert desc.alpha is None
    assert desc.bunit == "Jy/pixel"
    assert desc.reference_frequency_hz == pytest.approx(5.0e9)
    assert desc.data is not None
    np.testing.assert_allclose(desc.data, img)

    # Verify 0-based CASA crpix -> 1-based Astropy WCS pixel center mapping.
    assert desc.wcs is not None
    ra_c, dec_c = desc.wcs.pixel_to_world_values((10 - 1) / 2.0, (7 - 1) / 2.0)
    assert ra_c == pytest.approx(150.0, abs=1e-7)
    assert dec_c == pytest.approx(-30.0, abs=1e-7)

    # Companion tt1 directory -> alpha = where(tt0 != 0, tt1 / tt0, 0).
    alpha_true = np.full_like(img, -0.7)
    tt1_img = img * alpha_true
    tt1_img[0, 0] = 0.0
    img_zero = img.copy()
    img_zero[0, 0] = 0.0
    write_synthetic_casa_image(tt0_dir, img_zero, ref_freq_hz=5.0e9)
    tt1_dir = write_synthetic_casa_image(tmp_path / "src.tt1", tt1_img, ref_freq_hz=5.0e9)
    desc2 = load_casa_image(tt0_dir, tt1_dir=tt1_dir)
    assert desc2.alpha is not None
    assert desc2.alpha.data is not None
    assert desc2.alpha.data[0, 0] == 0.0
    assert desc2.alpha.data[3, 5] == pytest.approx(-0.7, rel=1e-5)

    # 3D CASA spectral cube.
    cube = rng.uniform(0.0, 1.0, size=(4, 6, 8)).astype(np.float32)
    cube_dir = write_synthetic_casa_image(
        tmp_path / "line.image", cube, ref_freq_hz=1.42e9, chan_width_hz=2.5e5
    )
    cube_desc = load_casa_image(cube_dir)
    assert cube_desc.kind == "spectral_cube"
    assert cube_desc.data is not None and cube_desc.data.shape == (4, 6, 8)
    assert cube_desc.frequencies_hz is not None and len(cube_desc.frequencies_hz) == 4
    np.testing.assert_allclose(cube_desc.data, cube)


def test_api_upload_casa_dir_local_path_preview_and_export(tmp_path: Path) -> None:
    img = np.zeros((16, 16), dtype=np.float32)
    img[8, 8] = 1.5
    model_dir = write_synthetic_casa_image(
        tmp_path / "Arp299_test.model",
        img,
        crval_deg=(150.0, -30.0),
        cdelt_arcsec=0.5,
        ref_freq_hz=5.0e9,
    )
    tt1_dir = write_synthetic_casa_image(
        tmp_path / "Arp299_test.tt1",
        img * -0.8,
        crval_deg=(150.0, -30.0),
        cdelt_arcsec=0.5,
        ref_freq_hz=5.0e9,
    )

    with TestClient(create_app(allow_local_paths=True)) as client:
        presets = client.get("/api/presets").json()
        state = presets["default_state"]

        # 1. Uploading bare table.dat via single-file endpoint gives actionable guidance.
        bad_single = client.post(
            "/api/models",
            files={"file": ("table.dat", (model_dir / "table.dat").read_bytes())},
        )
        assert bad_single.status_code == 400
        assert "CASA" in bad_single.json()["detail"]

        # 2. Uploading the full .model folder via /api/models/upload-dir succeeds.
        dir_files = sorted(f for f in model_dir.rglob("*") if f.is_file())
        res = client.post(
            "/api/models/upload-dir",
            files=[
                ("files", (f.name, f.read_bytes(), "application/octet-stream")) for f in dir_files
            ],
            data={"relpaths": [f"{model_dir.name}/{f.relative_to(model_dir)}" for f in dir_files]},
        )
        assert res.status_code == 200, res.text
        payload = res.json()
        sid = payload["session_id"]
        mid = payload["model"]["model_id"]
        assert payload["model"]["kind"] == "casa_taylor_terms"
        assert payload["model"]["name"] == "Arp299_test.model"
        assert payload["model"]["has_alpha"] is False
        assert payload["model"]["center_ra_deg"] == pytest.approx(150.0, abs=1e-4)
        assert payload["model"]["center_dec_deg"] == pytest.approx(-30.0, abs=1e-4)

        # Attach companion .tt1 directory via upload-dir.
        tt1_files = sorted(f for f in tt1_dir.rglob("*") if f.is_file())
        res_tt1 = client.post(
            "/api/models/upload-dir",
            files=[
                ("files", (f.name, f.read_bytes(), "application/octet-stream")) for f in tt1_files
            ],
            data={
                "session_id": sid,
                "attach_to_model_id": mid,
                "relpaths": [f"{tt1_dir.name}/{f.relative_to(tt1_dir)}" for f in tt1_files],
            },
        )
        assert res_tt1.status_code == 200, res_tt1.text
        assert res_tt1.json()["model"]["has_alpha"] is True

        # 3. Loading directly from server disk (both folder path and .../table.dat path).
        local_res = client.post(
            "/api/models/local",
            json={"session_id": sid, "path": str(model_dir / "table.dat")},
        )
        assert local_res.status_code == 200, local_res.text
        local_mid = local_res.json()["model"]["model_id"]
        assert local_res.json()["model"]["name"] == "Arp299_test.model"

        # 4. Estimate + Preview + SKASim Config Export with CASA model.
        req = {
            "config": state["config"],
            "active_tag": state["active_tag"],
            "session_id": sid,
            "model_ids": [mid, local_mid],
        }
        est = client.post("/api/estimate", json=req)
        assert est.status_code == 200, est.text
        assert len(est.json()["detectability"]) == 2

        prev = client.post(
            "/api/preview",
            json={**req, "view": "model", "size": 64, "zoom": 64, "noise": False},
        )
        assert prev.status_code == 200, prev.text
        meta = json.loads(prev.headers["x-preview-meta"])
        assert meta["vmax"] > 0.0
        pixels = np.frombuffer(prev.content, dtype=np.float32)
        assert pixels.size == 64 * 64 and float(pixels.max()) > 0.0

        exp = client.post(
            "/api/config/export",
            json={
                "config": state["config"],
                "session_id": sid,
                "model_ids": [local_mid],
            },
        )
        assert exp.status_code == 200, exp.text
        exported = json.loads(exp.json()["json"])
        assert exported["models"] == [
            {
                "type": "casa_taylor_terms",
                "tt0": str(model_dir.resolve()),
                "reference_frequency_hz": 5.0e9,
            }
        ]


def test_skasim_config_json_rejected_as_catalogue_and_imported_via_config_endpoint(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    cat_file = data_dir / "sky_model.json"
    cat_file.write_text(
        json.dumps(
            [
                {
                    "ra": 150.0,
                    "dec": -30.0,
                    "I": 0.25,
                    "Q": 0.0,
                    "U": 0.0,
                    "V": 0.0,
                    "ref_freq": 175e6,
                    "spec_index": -0.7,
                    "rot_meas": 0.0,
                    "major_axis": 0.0,
                    "minor_axis": 0.0,
                    "pa": 0.0,
                    "true_redshift": 0.0,
                    "obs_redshift": 0.0,
                }
            ]
        )
    )
    cfg_file = tmp_path / "ska_low_case2.json"
    cfg_payload = {
        "title": "Case #2 — Stokes I/V",
        "telescope": "SKA-LOW-AAstar",
        "telescope_version": "SKA_OST_ARRAY_CONFIG_2_3_1",
        "center": "10h00m00s -30d00m00s",
        "models": [{"type": "component_sky_model", "path": "data/sky_model.json"}],
        "observation": {
            "frequency_mhz": 175,
            "bandwidth_mhz": 50,
            "n_channels": 64,
            "observation_time_s": 7200,
            "integration_time_s": 20,
        },
        "imaging": [{"tag": "stokes-i", "imager": "wsclean", "pixels": 900, "fov_deg": 1.0}],
    }
    cfg_file.write_text(json.dumps(cfg_payload))

    with TestClient(create_app(allow_local_paths=True)) as client:
        # Uploading a SKASim config as a sky catalogue gives a hint naming its model file.
        bad = client.post(
            "/api/models",
            files={"file": ("ska_low_case2.json", cfg_file.read_bytes(), "application/json")},
        )
        assert bad.status_code == 400
        detail = bad.json()["detail"]
        assert "SKASim observation config" in detail
        assert "data/sky_model.json" in detail

        # Importing via /api/config/import with config_path maps integration_time_s -> dump_time_s
        # and automatically loads data/sky_model.json into the session.
        imp = client.post("/api/config/import", json={"config_path": str(cfg_file)})
        assert imp.status_code == 200, imp.text
        data = imp.json()
        assert data["dump_time_s"] == 20.0
        assert any(c["code"] == "ignored_integration_time" for c in data["checks"])
        assert len(data["models"]) == 1
        assert data["models"][0]["name"] == "sky_model.json"
        assert data["models"][0]["n_sources"] == 1


def test_auto_pair_stokes_i_alpha_and_tt0_tt1_and_browser_json_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from astropy.io import fits

    def _write_fits(path: Path, arr: np.ndarray, bunit: str) -> Path:
        hdu = fits.PrimaryHDU(arr.astype(np.float32))
        h = hdu.header
        h["CTYPE1"] = "RA---SIN"
        h["CTYPE2"] = "DEC--SIN"
        h["CRVAL1"] = 150.0
        h["CRVAL2"] = -30.0
        h["CDELT1"] = -1.0 / 3600.0
        h["CDELT2"] = 1.0 / 3600.0
        h["CRPIX1"] = 8.5
        h["CRPIX2"] = 8.5
        if bunit:
            h["BUNIT"] = bunit
        hdu.writeto(path, overwrite=True)
        return path

    img = np.ones((16, 16), dtype=np.float32) * 0.5
    alpha = np.full((16, 16), -0.75, dtype=np.float32)
    i_fits = _write_fits(tmp_path / "src_i.fits", img, "Jy/pixel")
    a_fits = _write_fits(tmp_path / "src_alpha.fits", alpha, "")
    tt0_dir = write_synthetic_casa_image(tmp_path / "gal.tt0", img, ref_freq_hz=5.0e9)
    tt1_dir = write_synthetic_casa_image(tmp_path / "gal.tt1", img * -0.7, ref_freq_hz=5.0e9)

    # Also test browser-uploaded SKASim config JSON (raw_json + filename, NO config_path):
    # backend locates sub/run.json from cwd and resolves data/gal.tt0 without errors.
    sub = tmp_path / "case_run"
    (sub / "data").mkdir(parents=True)
    write_synthetic_casa_image(sub / "data" / "gal.model", img, ref_freq_hz=5.0e9)
    cfg_file = sub / "my_run.json"
    cfg_file.write_text(
        json.dumps(
            {
                "title": "Auto-resolved config",
                "telescope": "SKA-MID-AAstar",
                "models": [
                    {
                        "type": "casa_taylor_terms",
                        "tt0": "data/gal.model",
                        "reference_frequency_hz": 5.0e9,
                    }
                ],
                "observation": {"frequency_mhz": 5000.0, "bandwidth_mhz": 1000.0, "n_channels": 8},
                "imaging": [{"tag": "cont", "imager": "wsclean", "pixels": 256, "fov_deg": 0.05}],
            }
        )
    )
    monkeypatch.chdir(tmp_path)

    with TestClient(create_app(allow_local_paths=True)) as client:
        # Reverse order upload: alpha first, then Stokes I -> auto-pairs into 1 model.
        r1 = client.post(
            "/api/models",
            files={"file": ("src_alpha.fits", a_fits.read_bytes(), "application/octet-stream")},
        )
        assert r1.status_code == 200, r1.text
        sid = r1.json()["session_id"]
        r2 = client.post(
            "/api/models",
            data={"session_id": sid},
            files={"file": ("src_i.fits", i_fits.read_bytes(), "application/octet-stream")},
        )
        assert r2.status_code == 200, r2.text
        assert r2.json()["model"]["kind"] == "continuum_i_alpha"
        assert r2.json()["model"]["has_alpha"] is True
        assert len(r2.json()["models"]) == 1

        # Auto-pair CASA .tt0 + .tt1 without explicit attach_to_model_id.
        r3 = client.post("/api/models/local", json={"session_id": sid, "path": str(tt0_dir)})
        assert r3.status_code == 200, r3.text
        r4 = client.post("/api/models/local", json={"session_id": sid, "path": str(tt1_dir)})
        assert r4.status_code == 200, r4.text
        assert r4.json()["model"]["kind"] == "casa_taylor_terms"
        assert r4.json()["model"]["has_alpha"] is True
        assert len(r4.json()["models"]) == 2

        # Browser upload of my_run.json (only raw_json + filename) auto-locates sub/data/gal.model,
        # emits no missing_model_file error, and starts a clean demo-free session with gal.model.
        imp = client.post(
            "/api/config/import",
            json={"raw_json": cfg_file.read_text(), "filename": cfg_file.name},
        )
        assert imp.status_code == 200, imp.text
        body = imp.json()
        assert not any(c["code"] == "missing_model_file" for c in body["checks"])
        assert [m["name"] for m in body["models"]] == ["gal.model"]
        assert "models" not in body["config"]


def test_stokes_v_preview_and_exact_catalogue_fov(tmp_path: Path) -> None:
    # Two polarized sources inside a 1.0 x 1.0 deg box with one bright unpolarized extended
    # source near the edge: Stokes V excludes I, uses -beam-size, and FoV stays ~1 deg.
    rows = [
        {
            "ra": 150.0,
            "dec": -30.0,
            "I": 0.01,
            "Q": 0.0,
            "U": 0.0,
            "V": 0.004,
            "ref_freq": 175e6,
            "spec_index": 0.0,
            "rot_meas": 0.0,
            "major_axis": 0.0,
            "minor_axis": 0.0,
            "pa": 0.0,
            "true_redshift": 0.0,
            "obs_redshift": 0.0,
        },
        {
            "ra": 150.1,
            "dec": -30.1,
            "I": 0.01,
            "Q": 0.0,
            "U": 0.0,
            "V": -0.003,
            "ref_freq": 175e6,
            "spec_index": 0.0,
            "rot_meas": 0.0,
            "major_axis": 0.0,
            "minor_axis": 0.0,
            "pa": 0.0,
            "true_redshift": 0.0,
            "obs_redshift": 0.0,
        },
        # Corners defining a 1.0 x 1.0 deg footprint (cos(-30 deg) = 0.866025), including a
        # 600" extended unpolarized Stokes I source that must NOT bloat model_fov_deg.
        {
            "ra": 150.0 - 0.5 / np.cos(np.deg2rad(-30.0)),
            "dec": -30.5,
            "I": 2.0,
            "Q": 0.0,
            "U": 0.0,
            "V": 0.0,
            "ref_freq": 175e6,
            "spec_index": 0.0,
            "rot_meas": 0.0,
            "major_axis": 600.0,
            "minor_axis": 300.0,
            "pa": 0.0,
            "true_redshift": 0.0,
            "obs_redshift": 0.0,
        },
        {
            "ra": 150.0 + 0.5 / np.cos(np.deg2rad(-30.0)),
            "dec": -29.5,
            "I": 1.5,
            "Q": 0.0,
            "U": 0.0,
            "V": 0.0,
            "ref_freq": 175e6,
            "spec_index": 0.0,
            "rot_meas": 0.0,
            "major_axis": 0.0,
            "minor_axis": 0.0,
            "pa": 0.0,
            "true_redshift": 0.0,
            "obs_redshift": 0.0,
        },
    ]
    cat = tmp_path / "stokes_iv.json"
    cat.write_text(json.dumps(rows))

    with TestClient(create_app(allow_local_paths=True)) as client:
        up = client.post("/api/models/local", json={"path": str(cat)})
        assert up.status_code == 200, up.text
        sid = up.json()["session_id"]
        model = up.json()["model"]
        assert model["model_fov_deg"] == pytest.approx(1.0, abs=0.02)
        assert model["center_ra_deg"] == pytest.approx(150.0, abs=0.02)
        assert model["center_dec_deg"] == pytest.approx(-30.0, abs=0.02)

        cfg = {
            "telescope": "SKA-LOW-AAstar",
            "center": "10h00m00s -30d00m00s",
            "observation": {
                "frequency_mhz": 175.0,
                "bandwidth_mhz": 50.0,
                "n_channels": 8,
                "observation_time_s": 600,
            },
            "imaging": [
                {
                    "tag": "stokes-i",
                    "imager": "wsclean",
                    "wsclean_command": "wsclean -pol I -beam-size 20",
                    "pixels": 900,
                    "fov_deg": 1.0,
                },
                {
                    "tag": "stokes-v",
                    "imager": "wsclean",
                    "wsclean_command": "wsclean -pol V -beam-size 20",
                    "pixels": 900,
                    "fov_deg": 1.0,
                },
            ],
        }
        base = {
            "config": cfg,
            "session_id": sid,
            "model_ids": [model["model_id"]],
            "view": "restored",
            "size": 128,
            "zoom": 1.0,
            "noise": False,
        }
        r_i = client.post("/api/preview", json={**base, "active_tag": "stokes-i"})
        r_v = client.post("/api/preview", json={**base, "active_tag": "stokes-v"})
        assert r_i.status_code == 200 and r_v.status_code == 200
        meta_i = json.loads(r_i.headers["x-preview-meta"])
        meta_v = json.loads(r_v.headers["x-preview-meta"])
        assert meta_i["stokes"] == "I" and meta_v["stokes"] == "V"
        assert meta_v["psf_maj_arcsec"] == pytest.approx(20.0)
        assert meta_v["psf_min_arcsec"] == pytest.approx(20.0)
        # Stokes I sees bright ~1.5-2 Jy sources; Stokes V sees only +/-mJy V sources.
        assert meta_i["vmax"] > 0.2
        assert 0.0005 < meta_v["vmax"] < 0.01
        assert -0.01 < meta_v["vmin"] < -0.0003


def test_casa_tt0_tt1_clean_residual_no_nan_and_linear_taylor(tmp_path: Path) -> None:
    tt0 = np.zeros((16, 16), dtype=np.float32)
    tt1 = np.zeros((16, 16), dtype=np.float32)
    # Realistic CLEAN residual: tiny tt0 with finite tt1 (would give alpha = 10,000 -> Inf/NaN!)
    tt0[4, 4] = 1.0e-8
    tt1[4, 4] = 1.0e-4
    # Main source with linear Taylor spectrum I(nu) = 2.0 + (-1.0) * (nu - nu0) / nu0
    tt0[8, 8] = 2.0
    tt1[8, 8] = -1.0
    # Zero tt0 with non-zero tt1
    tt0[2, 2] = 0.0
    tt1[2, 2] = 0.5

    d0 = write_synthetic_casa_image(tmp_path / "clean.tt0", tt0, ref_freq_hz=1.0e9)
    d1 = write_synthetic_casa_image(tmp_path / "clean.tt1", tt1, ref_freq_hz=1.0e9)

    with TestClient(create_app(allow_local_paths=True)) as client:
        r0 = client.post("/api/models/local", json={"path": str(d0)})
        sid = r0.json()["session_id"]
        r1 = client.post("/api/models/local", json={"session_id": sid, "path": str(d1)})
        assert r1.status_code == 200
        mid = r1.json()["model"]["model_id"]

        cfg = {
            "telescope": "SKA-MID-AAstar",
            "center": "10h00m00s -30d00m00s",
            "observation": {
                "frequency_mhz": 1500.0,
                "bandwidth_mhz": 10.0,
                "n_channels": 1,
                "observation_time_s": 60,
            },
            "imaging": [{"tag": "cont", "imager": "wsclean", "pixels": 256, "fov_deg": 0.02}],
        }
        prev_model = client.post(
            "/api/preview",
            json={
                "config": cfg,
                "session_id": sid,
                "model_ids": [mid],
                "view": "model",
                "size": 64,
                "zoom": 1.0,
                "noise": False,
            },
        )
        assert prev_model.status_code == 200
        meta_m = json.loads(prev_model.headers["x-preview-meta"])
        arr_m = np.frombuffer(prev_model.content, dtype="<f4")
        assert np.all(np.isfinite(arr_m))
        # Expected linear Taylor sum at 1.5 GHz (nu0 = 1.0 GHz -> dnu/nu0 = +0.5):
        # (1e-8 + 0.5e-4) + (2.0 - 0.5) + (0.0 + 0.25) = 1.75005001 Jy
        assert float(arr_m.sum()) == pytest.approx(1.75005, rel=1e-2)
        assert np.isfinite(meta_m["vmin"]) and np.isfinite(meta_m["vmax"])

        prev_restored = client.post(
            "/api/preview",
            json={
                "config": cfg,
                "session_id": sid,
                "model_ids": [mid],
                "view": "restored",
                "size": 64,
                "zoom": 1.0,
                "noise": False,
            },
        )
        assert prev_restored.status_code == 200
        meta_r = json.loads(prev_restored.headers["x-preview-meta"])
        arr_r = np.frombuffer(prev_restored.content, dtype="<f4")
        assert np.all(np.isfinite(arr_r))
        assert np.isfinite(meta_r["vmin"]) and np.isfinite(meta_r["vmax"])


def test_casa_corrupt_binary_raises_value_error(tmp_path: Path) -> None:
    good = write_synthetic_casa_image(tmp_path / "good.model", np.ones((4, 4), dtype=np.float32))
    bad_zero_len = tmp_path / "bad_len.model"
    bad_zero_len.mkdir()
    raw = bytearray((good / "table.dat").read_bytes())
    hit = raw.find(b"\x00\x00\x00\x0bTableRecord")
    assert hit >= 4
    # Overwrite TableRecord object length with 0 (previously caused an infinite loop / 500)
    raw[hit - 4 : hit] = b"\x00\x00\x00\x00"
    (bad_zero_len / "table.dat").write_bytes(bytes(raw))
    (bad_zero_len / "table.f0").write_bytes((good / "table.f0").read_bytes())
    with pytest.raises(ValueError, match="length"):
        load_casa_image(bad_zero_len)

    trunc = tmp_path / "trunc.model"
    trunc.mkdir()
    (trunc / "table.dat").write_bytes(bytes(raw[: hit + 8]))
    (trunc / "table.f0").write_bytes((good / "table.f0").read_bytes())
    with pytest.raises(ValueError):
        load_casa_image(trunc)


def test_casa_images_in_jy_per_beam_are_converted(tmp_path: Path) -> None:
    """CLEAN's .image is in Jy/beam. The spectral index is a ratio, so it must not change."""
    tt0 = np.full((16, 16), 2.0, "f4")
    pixels = np.pi * 5 * 4 / (4 * np.log(2))  # beam area for 1 arcsec pixels
    paths = [
        write_synthetic_casa_image(
            tmp_path / f"map.image.tt{i}", data, bunit="Jy/beam", beam_arcsec=(5.0, 4.0)
        )
        for i, data in enumerate((tt0, -0.7 * tt0))
    ]
    model = load_casa_image(paths[0], tt1_dir=paths[1])
    assert model.converted and model.bunit == "Jy/pixel"
    np.testing.assert_allclose(model.data, 2.0 / pixels, rtol=1e-5)
    np.testing.assert_allclose(model.tt1_data, -1.4 / pixels, rtol=1e-5)
    np.testing.assert_allclose(model.alpha.data, -0.7, rtol=1e-5)
    unknown = write_synthetic_casa_image(tmp_path / "no.image", tt0, bunit="Jy/beam")
    with pytest.raises(ValueError, match="does not give the beam"):
        load_casa_image(unknown)


@pytest.mark.parametrize("bunit,kind", [("Jy/pixel", "cube"), ("Jy/beam", "map")])
def test_casa_images_skasim_cannot_read_are_exported_as_fits(tmp_path, bunit, kind) -> None:
    import io
    import zipfile

    data = np.ones((3, 64, 64) if kind == "cube" else (64, 64), "f4")
    path = write_synthetic_casa_image(
        tmp_path / "sky.image", data, bunit=bunit, beam_arcsec=(5.0, 4.0)
    )
    with TestClient(create_app(allow_local_paths=True)) as client:
        session = client.post("/api/models/local", json={"path": str(path)}).json()["session_id"]
        config = client.get("/api/presets").json()["default_state"]["config"]
        request = {"config": config, "session_id": session}
        bundle = client.post("/api/config/bundle", json=request)
        exported = client.post("/api/config/export", json=request).json()
    (entry,) = exported["parsed"]["models"]
    assert exported["external_files"] == []
    name = entry["cube"] if kind == "cube" else entry["stokes_i"]
    raw = zipfile.ZipFile(io.BytesIO(bundle.content)).read(f"skasim-plan/{name}")
    load = load_spectral_cube if kind == "cube" else load_stokes_i_fits
    original = load_casa_image(path)
    copy = load(raw)
    np.testing.assert_allclose(copy.data, original.data, rtol=1e-6)
    if kind == "cube":
        np.testing.assert_allclose(copy.frequencies_hz, original.frequencies_hz, rtol=1e-12)
