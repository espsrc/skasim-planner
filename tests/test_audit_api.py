import json
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile
from test_api import _default_payload
from test_estimate_physics import reference
from test_models_and_flags import _fits_bytes

from skasim_planner.api import SessionStore, create_app, routes
from skasim_planner.estimate import estimate_observation, render_preview
from skasim_planner.models import load_spectral_cube, load_stokes_i_fits
from skasim_planner.registry import get_array, station_sefds


@pytest.fixture
def client():
    with TestClient(create_app(allow_local_paths=False)) as client:
        yield client


@pytest.fixture
def config(client):
    config = _default_payload(client)["config"]
    config["observation"]["observation_time_s"] = 8
    return config


@pytest.mark.parametrize("sky_field", ["models", "sky_file", "fits_image"])
def test_remote_paths_never_probed(client, config, tmp_path, monkeypatch, sky_field):
    path = tmp_path / "private.csv"
    path.write_text("ra,dec,I\n150,-30,42\n")
    config[sky_field] = (
        [{"type": "component_sky_model", "path": str(path)}] if sky_field == "models" else str(path)
    )
    config["noise_injection"]["sefd_file"] = str(tmp_path / "private-sefd.json")
    monkeypatch.setattr(
        "skasim_planner.skasim_adapter._path_in", lambda *_: pytest.fail("remote path probe")
    )
    for route in ["resolve", "estimate", "preview", "config/import"]:
        payload = (
            {"raw_json": json.dumps(config)}
            if route == "config/import"
            else {"config": config, "view": "model", "gridding": "nearest"}
        )
        response = client.post("/api/" + route, json=payload)
        assert response.status_code == 200, (
            response.text[:200] if route != "preview" else response.status_code
        )
        if route == "preview":
            assert not np.frombuffer(response.content, "f4").any()
        else:
            codes = {c["code"] for c in response.json()["checks"]}
            assert "external_paths_unchecked" in codes
            assert "missing_model_file" not in codes


@pytest.mark.parametrize("cube", [False, True])
def test_masked_fits_end_to_end(client, config, cube):
    pixels = np.ones((3, 4, 4) if cube else (4, 4))
    pixels[..., 0, 0] = np.nan
    pixels[..., 0, -1] = np.inf
    pixels[..., -1, 0] = -np.inf
    raw = _fits_bytes(
        pixels,
        **(
            dict(
                ctypes=("RA---SIN", "DEC--SIN", "FREQ"),
                reference=[150, -30, 1393.19e6],
                steps=[-0.001, 0.001, 50000],
            )
            if cube
            else {}
        ),
    )
    model = (load_spectral_cube if cube else load_stokes_i_fits)(raw)
    run = reference(duration=8, models=[model])
    est = estimate_observation(run, gridding="nearest")
    assert 0 < est.detectability[0].apparent_flux_jy <= 13.001
    preview = render_preview(run, channel=250, size=64, noise=False, gridding="nearest")
    assert np.isfinite(preview.image).all() and preview.image.max() > 0
    uploaded = client.post("/api/models", files={"file": ("masked.fits", raw)})
    assert uploaded.status_code == 200
    req = dict(
        config=config,
        session_id=uploaded.json()["session_id"],
        gridding="nearest",
        channel=250,
        noise=False,
        size=64,
    )
    estimate = client.post("/api/estimate", json=req)
    assert estimate.status_code == 200
    assert np.isfinite(estimate.json()["model_spectra"][0]["flux_jy"]).all()
    response = client.post("/api/preview", json=req)
    assert response.status_code == 200
    assert np.isfinite(np.frombuffer(response.content, "f4")).all()
    meta = json.loads(response.headers["X-Preview-Meta"])
    assert np.isfinite([meta["vmin"], meta["vmax"]]).all()


def test_upload_session_limits(monkeypatch):
    sizes = []
    read = UploadFile.read

    async def measured(file, size=-1):
        sizes.append(size)
        return await read(file, size)

    monkeypatch.setattr(UploadFile, "read", measured)
    raw = b"ra,dec,I\n150,-30,1\n"
    with TestClient(create_app(max_upload_bytes=len(raw))) as client:
        issued = {}

        def upload(content):
            return client.post(
                "/api/models",
                files={"file": ("sky.csv", content)},
                data={"session_id": issued["id"]} if issued else {},
            )

        assert upload(raw * 100).status_code == 413
        assert sizes == [len(raw) + 1]
        first = upload(raw)
        issued["id"] = first.json()["session_id"]
        assert first.status_code == 200
        assert upload(raw).status_code == 200
        assert upload(raw).status_code == 413
        mid = first.json()["model"]["model_id"]
        assert (
            client.delete("/api/models/" + mid, params={"session_id": issued["id"]}).status_code
            == 200
        )
        assert upload(raw).status_code == 200


def test_expiration_and_lru(tmp_path):
    store = SessionStore(base_dir=tmp_path, max_sessions=2)
    a, b = store.get_or_create(), store.get_or_create()
    store.get(a.session_id)
    c = store.get_or_create()
    assert a.root_dir.exists() and not b.root_dir.exists()
    a.last_access -= store.ttl_seconds + 1
    store.get_or_create()
    assert not a.root_dir.exists() and store.get(c.session_id)


def test_cache_across_routes_and_diagnostics(client, config, monkeypatch):
    build = Mock(wraps=routes.compute_psf)
    monkeypatch.setattr(routes, "compute_psf", build)
    routes._PSF_CACHE.clear()
    req = dict(config=config, gridding="nearest", size=64, channel=0, beam_model="skasim")
    for endpoint in ["resolve", "estimate", "solve-time", "export/summary", "uv", "psf", "preview"]:
        response = client.post("/api/" + endpoint, json={**req, "target_rms_jy": 1e-4})
        assert response.status_code == 200
        if endpoint == "estimate":
            assert "power" in response.json()["primary_beam_curve"]
        if endpoint == "psf":
            d = response.json()
            assert d["size"] == 2 * np.clip(
                np.ceil(5 * d["maj_arcsec"] / d["cell_arcsec"]), 32, 128
            )
            assert np.sum(d["natural_weight_histogram"]) > 0
        if endpoint == "preview":
            meta = json.loads(response.headers["X-Preview-Meta"])
            run = routes.resolve_run(config, beam_model="skasim")
            freq = run.channel_frequencies_mhz[0]
            assert meta["channel_freq_mhz"] == freq
            assert meta["pb_fwhm_deg"] == pytest.approx(run.beam.power_fwhm_deg(freq * 1e6))
    assert build.call_count == 1
    for extra in [{"legacy_half_channel_offset": True}, {"low_model": "skasim_flat"}]:
        assert client.post("/api/psf", json={**req, **extra}).status_code == 200
    assert build.call_count == 3
    interior = run.sefd.value.copy()
    interior[2] *= 2
    routes._cached_uv_weights_psf(
        replace(run, sefd=run.sefd.model_copy(update={"value": interior})), "cont", "nearest", False
    )
    assert build.call_count == 4
    for route in ["psf", "preview"]:
        assert (
            client.post("/api/" + route, json={**req, "active_tag": "missing"}).status_code == 422
        )
        config["imaging"][0].update(fov_deg=179, cell_size_arcsec=0.001)
        config["imaging"][0].pop("pixels", None)
        assert client.post("/api/" + route, json=req).status_code == 422


def test_import_export_session_models(client, config):
    config["imaging"] = [
        dict(
            tag="cont",
            imager="wsclean",
            fov_deg=0.5,
            wsclean_command="wsclean -taper-gaussian 5asec",
        )
    ]
    imp = client.post("/api/config/import", json={"raw_json": json.dumps(config)}).json()
    assert imp["extra_flags"] == {"cont": "-taper-gaussian 5asec"}
    assert "pixels" not in imp["config"]["imaging"][0]
    assert (
        "source_flux_jy" not in imp["config"] and "n_channels" not in imp["config"]["observation"]
    )
    demos = client.post("/api/models/demos", json={}).json()
    sid = demos["session_id"]
    req = {"config": imp["config"], "extra_flags": imp["extra_flags"], "session_id": sid}
    exp = client.post("/api/config/export", json=req).json()["parsed"]
    assert exp["imaging"] == config["imaging"]
    assert [m["type"] for m in exp["models"]] == [
        "component_sky_model",
        "continuum_i_alpha",
        "spectral_cube",
    ]
    selected = client.post("/api/config/export", json={**req, "model_ids": ["demo_hi"]}).json()[
        "parsed"
    ]
    assert selected["models"] == exp["models"][-1:]
    explicit = client.post("/api/config/export", json={**req, "config": selected}).json()["parsed"]
    assert explicit["models"] == selected["models"]
    uploaded = client.post(
        "/api/models",
        data={"session_id": sid},
        files={"file": ("compare.csv", b"ra,dec,I\n150,-30,0.5\n")},
    ).json()
    inline = client.post(
        "/api/models/builder",
        json={
            "session_id": sid,
            "center_ra_deg": 150,
            "center_dec_deg": -30,
            "sources": [{"flux_jy": 5}],
        },
    ).json()
    for entry, flux in [(uploaded, 0.5), (inline, 5)]:
        mid = entry["model"]["model_id"]
        response = client.get(f"/api/models/{mid}/catalogue", params={"session_id": sid})
        assert response.headers["content-type"] == "application/json"
        assert response.json()[0]["I"] == flux
        assert (
            client.get(f"/api/models/{mid}/catalogue", params={"session_id": "other"}).status_code
            == 404
        )
    result = client.post("/api/config/export", json=req).json()
    combined = result["parsed"]["models"][0]["path"]
    assert result["component_catalogue_count"] == 3
    assert len(result["catalogues"][combined]) == demos["models"][0]["n_sources"] + 2
    # Disabling merge_catalogues with >1 component catalogues returns clear 422
    no_merge = client.post("/api/config/export", json={**req, "merge_catalogues": False})
    assert no_merge.status_code == 422
    assert "Merge component catalogues" in no_merge.json()["detail"]
    # Single synthetic/inline component catalogue exports its downloadable JSON cleanly
    single_inline = client.post(
        "/api/config/export",
        json={**req, "model_ids": [inline["model"]["model_id"]], "merge_catalogues": False},
    )
    assert single_inline.status_code == 200
    s_json = single_inline.json()
    s_path = s_json["parsed"]["models"][0]["path"]
    assert s_json["component_catalogue_count"] == 1
    assert len(s_json["catalogues"][s_path]) == 1


def test_flags_track_and_sefd(client, config):
    config["observation"]["frequency_mhz"] = 6550
    req = dict(config=config, extra_flags={"cont": "-size 256 256 -padding 1.1 -mgain invalid"})
    result = client.post("/api/resolve", json=req)
    codes = {c["code"] for c in result.json()["checks"]}
    assert codes >= {
        "sefd_band_mismatch",
        "invalid_wsclean_flag",
        "managed_wsclean_flag",
        "mapped_wsclean_fields",
    }
    assert (
        client.post("/api/resolve", json={**req, "track_mode": "explicit_start"}).status_code == 422
    )
    config["observation"]["start_time"] = "2020-01-01T04:00:00"
    assert client.post("/api/resolve", json=req).json()["track_mode"] == "explicit_start"
    arr = get_array("SKA-MID-AAstar")
    body = client.post(
        "/api/sefd/generate", json={"telescope": arr.name, "frequency_mhz": 6550}
    ).json()
    rows = json.loads(body["json"])["antennas"]
    table = station_sefds(arr, 6550)
    assert body["band"] == "5a" and body["provenance"] == table.provenance.value
    assert body["n_stations"] == len(rows) == arr.n_stations and body["filename"].endswith(".json")
    assert [r["name"] for r in rows] == [f"station{i:03d}" for i in range(1, len(rows) + 1)]
    assert [r["sefd_jy"] for r in rows] == pytest.approx(table.value)


@pytest.mark.parametrize("oskar", [False, True])
def test_configured_noise_mode(client, config, oskar):
    config.update(noise_injection={"enabled": False}, rms=oskar)
    req = dict(config=config, gridding="nearest", size=64)
    expected = None if oskar else 0
    for endpoint in ["estimate", "export/summary"]:
        response = client.post("/api/" + endpoint, json={**req, "format": "json"})
        assert response.status_code == 200
        kpis = response.json()["kpis"]
        for key in ["natural_rms_jy", "channel_rms_jy", "continuum_rms_jy", "brightness_temp_k"]:
            assert kpis[key]["value"] == expected
    preview = client.post("/api/preview", json=req)
    assert json.loads(preview.headers["X-Preview-Meta"])["sigma_jy"] == 0
    assert client.post("/api/solve-time", json={**req, "target_rms_jy": 1e-5}).status_code == 422


def test_solve_time_with_the_default_observation(client, config):
    """The schema fills in a missing observation block; solving must accept that too."""
    config.pop("observation")
    estimate = client.post("/api/estimate", json={"config": config})
    assert estimate.status_code == 200
    rms = estimate.json()["kpis"]["continuum_rms_jy"]["value"]
    request = {"config": config, "mode": "continuum", "target_rms_jy": rms / 2}
    solved = client.post("/api/solve-time", json=request)
    assert solved.status_code == 200
    assert solved.json()["reached"]


def test_input_bounds_and_nan_inf_rejected_422(client, config):
    # 1. Absurd channel count rejected before allocating np.arange
    bad_ch = json.loads(json.dumps(config))
    bad_ch["observation"]["n_channels"] = 1_000_000_000
    bad_ch["observation"]["bandwidth_mhz"] = None
    assert client.post("/api/resolve", json={"config": bad_ch}).status_code == 422

    # 2. Derived huge n_channels from tiny channel_width_mhz also rejected cleanly
    bad_df = json.loads(json.dumps(config))
    bad_df["observation"]["n_channels"] = None
    bad_df["observation"]["bandwidth_mhz"] = 1000.0
    bad_df["observation"]["channel_width_mhz"] = 1e-6
    assert client.post("/api/resolve", json={"config": bad_df}).status_code == 422

    # 3. Raw Infinity / NaN in PreviewRequest rejected with 422 (never 500)
    raw_inf = (
        '{"config":' + json.dumps(config) + ',"center_l_deg":Infinity,"size":64,"view":"model"}'
    )
    resp_inf = client.post(
        "/api/preview", content=raw_inf, headers={"Content-Type": "application/json"}
    )
    assert resp_inf.status_code == 422

    # 4. Runaway exact=True visibility work budget rejected with 422
    huge_obs = json.loads(json.dumps(config))
    huge_obs["observation"]["observation_time_s"] = 86400 * 5
    resp_exact = client.post(
        "/api/psf",
        json={"config": huge_obs, "dump_time_s": 0.5, "exact": True},
    )
    assert resp_exact.status_code == 422


def test_gzip_fits_bomb_blocked_413():
    import gzip

    # ~16 KB compressed zeros expanding to 16 MB float32 (2048 x 2048 x 4 B)
    raw_fits = _fits_bytes(np.zeros((2048, 2048), dtype=np.float32))
    gz_fits = gzip.compress(raw_fits, compresslevel=9)
    assert len(gz_fits) < 100_000

    app = create_app(max_upload_bytes=500_000, max_session_bytes=1_000_000)
    with TestClient(app) as c:
        res = c.post(
            "/api/models",
            files={"file": ("bomb.fits.gz", gz_fits, "application/gzip")},
        )
        assert res.status_code == 413


def test_loopback_host_origin_and_forwarded_guards(tmp_path):
    secret_cat = tmp_path / "local.csv"
    secret_cat.write_text("ra,dec,I\n150,-30,1.0\n")

    with TestClient(create_app(allow_local_paths=True)) as local_client:
        # Direct loopback succeeds
        ok = local_client.post("/api/models/local", json={"path": str(secret_cat)})
        assert ok.status_code == 200
        sid = ok.json()["session_id"]
        mid = ok.json()["model"]["model_id"]

        # Reverse-proxy X-Forwarded-For blocked
        r_xff = local_client.post(
            "/api/models/local",
            json={"path": str(secret_cat)},
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        assert r_xff.status_code == 403

        # DNS-rebinding Host header blocked
        r_host = local_client.post(
            "/api/models/local",
            json={"path": str(secret_cat)},
            headers={"Host": "attacker.example:8081"},
        )
        assert r_host.status_code == 403

        # Cross-origin browser POST blocked
        r_origin = local_client.post(
            "/api/models/local",
            json={"path": str(secret_cat)},
            headers={"Origin": "https://evil.example"},
        )
        assert r_origin.status_code == 403

        # Sec-Fetch-Site: cross-site blocked on upload
        r_sfs = local_client.post(
            "/api/models",
            files={"file": ("sky.csv", b"ra,dec,I\n150,-30,1\n")},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert r_sfs.status_code == 403

        # Catalogue exfiltration blocked behind X-Forwarded-For
        r_cat = local_client.get(
            f"/api/models/{mid}/catalogue",
            params={"session_id": sid},
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        assert r_cat.status_code == 403


def test_wsclean_export_dedup_and_astra_physics_refinements(client, config):
    from types import SimpleNamespace

    from astropy.wcs import WCS

    from skasim_planner.estimate.preview import _restoring_kernel, model_plane, spec_freqs
    from skasim_planner.estimate.smearing import model_detectability
    from skasim_planner.models.schemas import SkyModelDescriptor
    from skasim_planner.skasim_adapter import export_skasim_config, resolve_run

    # 1. WSClean export maps -weight briggs / -niter / -channels-out and deduplicates passthrough
    cfg_ws = json.loads(json.dumps(config))
    cfg_ws["imaging"] = [
        {
            "tag": "cont",
            "imager": "wsclean",
            "fov_deg": 0.5,
            "wsclean_command": "wsclean -taper-gaussian 5asec",
        }
    ]
    exported = json.loads(
        export_skasim_config(
            cfg_ws,
            extra_flags={
                "cont": "-weight briggs -0.5 -niter 12000 -channels-out 4 -taper-gaussian 5asec"
            },
        )
    )
    img0 = exported["imaging"][0]
    assert img0["robust"] == pytest.approx(-0.5)
    assert img0["clean_iterations"] == 12000
    assert img0["channels_out"] == 4
    assert img0["wsclean_command"] == "wsclean -taper-gaussian 5asec"

    # 2. Detectability PA orientation with negative-RA FITS & unmerged 1024-row stride
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    wcs.wcs.crval = [150.0, -30.0]
    wcs.wcs.crpix = [64.5, 64.5]
    wcs.wcs.cdelt = [-0.25 / 3600.0, 0.25 / 3600.0]
    yy, xx = np.indices((128, 128), dtype=np.float64)
    # Sky offsets in arcsec: East = -(x - 63.5)*0.25, North = +(y - 63.5)*0.25
    de = -(xx - 63.5) * 0.25
    dn = (yy - 63.5) * 0.25
    fwhm_to_sig = 1.0 / np.sqrt(8.0 * np.log(2.0))
    pa_rad = np.deg2rad(45.0)
    maj_c = (de * np.sin(pa_rad) + dn * np.cos(pa_rad)) / (10.0 * fwhm_to_sig)
    min_c = (de * np.cos(pa_rad) - dn * np.sin(pa_rad)) / (2.0 * fwhm_to_sig)
    g_src = np.exp(-0.5 * (maj_c**2 + min_c**2))
    g_src = (g_src / g_src.sum()).astype(np.float32)  # 1.0 Jy total flux
    m_rot = SkyModelDescriptor(
        kind="static_stokes_maps", name="rot45", data=g_src, wcs=wcs, bunit="Jy/pixel"
    )
    run = resolve_run(config)
    psf_aligned = SimpleNamespace(maj_arcsec=10.0, min_arcsec=2.0, pa_deg=45.0)
    det_aligned = model_detectability(m_rot, run, "cont", psf_aligned, 60.0, 1e-4, 1e-4)
    # Convolving a 1 Jy Gaussian with an identical unit-peak Gaussian halves peak -> 0.5 Jy/beam
    assert det_aligned.peak_jy_per_beam == pytest.approx(0.5, rel=0.03)

    # Separated 1 Jy/pixel cells in a 1024-row image with a 0.8" beam on 1.0" px stay unmerged
    # at 1.0 * Omega_beam / cell_area = pi * 0.8^2 / (4 ln 2) Jy/beam (H4c surface-brightness rule).
    wcs1k = WCS(naxis=2)
    wcs1k.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    wcs1k.wcs.crval = [150.0, -30.0]
    wcs1k.wcs.crpix = [32.5, 512.5]
    wcs1k.wcs.cdelt = [-1.0 / 3600.0, 1.0 / 3600.0]
    arr1k = np.zeros((1024, 64), dtype=np.float32)
    arr1k[512, 30] = 1.0
    arr1k[513, 31] = 1.0
    m_1k = SkyModelDescriptor(
        kind="static_stokes_maps", name="sep1k", data=arr1k, wcs=wcs1k, bunit="Jy/pixel"
    )
    psf_small = SimpleNamespace(maj_arcsec=0.8, min_arcsec=0.8, pa_deg=0.0)
    det_1k = model_detectability(m_1k, run, "cont", psf_small, 60.0, 1e-4, 1e-4)
    assert det_1k.peak_jy_per_beam == pytest.approx(np.pi * 0.8**2 / (4.0 * np.log(2.0)), rel=0.02)

    # 3. 5-subband wideband MFS single-channel line equals exact 1/64 Jy (no subband distortion)
    run_wb = reference(low=True, duration=8)
    wt_5 = SimpleNamespace(
        frequencies_mhz=np.linspace(80.0, 320.0, 5),
        subband_shares=np.full(5, 0.2),
    )
    f9, sh9 = spec_freqs(run_wb, wt_5)
    edges64 = np.linspace(run_wb.band_edges_mhz[0] * 1e6, run_wb.band_edges_mhz[1] * 1e6, 65)
    centers64 = 0.5 * (edges64[:-1] + edges64[1:])
    c64 = np.zeros((64, 32, 32), dtype=np.float32)
    c64[32, 16, 16] = 1.0
    cube_wb = SkyModelDescriptor(
        kind="spectral_cube",
        name="wb_line",
        data=c64,
        wcs=wcs,
        bunit="Jy/pixel",
        frequencies_hz=centers64,
        frequency_edges_hz=edges64,
    )
    wb_plane = model_plane(run_wb, [cube_wb], f9, sh9, 64, 1.0 / 3600.0, 0.0, 0.0, False)
    assert float(wb_plane.sum()) == pytest.approx(1.0 / 64.0, rel=1e-3)

    # 4. Clipped narrow rotated restoring beam (sigmas 10, 0.05 px at PA 45 deg, n=64)
    kern_rot = np.fft.fftshift(_restoring_kernel(64, 10.0, 0.05, np.deg2rad(45.0)))
    assert float(kern_rot[32, 32]) == pytest.approx(0.16712, rel=0.02)


def test_final_astra_and_opus_verification_guards(tmp_path, monkeypatch):
    import os
    import tempfile
    import time
    from types import SimpleNamespace

    from astropy.wcs import WCS

    from skasim_planner.api.routes import _apply_extra_fields
    from skasim_planner.api.session import SessionLimitError
    from skasim_planner.estimate.smearing import _convolved_peak_jy_per_beam, model_detectability
    from skasim_planner.models import SkyModelDescriptor
    from skasim_planner.skasim_adapter import SimConfig, export_skasim_config, resolve_run

    # 1. Live SessionStore flock prevents second store startup from deleting active directory
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    store_a = SessionStore()
    try:
        sid_a, _ = store_a.add_uploaded_file(
            None, filename="live.csv", content=b"ra,dec,I\n150,-30,1\n"
        )
        stale_ts = time.time() - 4 * 3600
        os.utime(store_a._base_dir, (stale_ts, stale_ts))
        store_b = SessionStore()
        try:
            assert store_a._base_dir.exists()
            assert store_a.get(sid_a) is not None
        finally:
            store_b.close()
    finally:
        store_a.close()

    # 2. Active upload pinning prevents max_sessions eviction from deleting in-flight bucket
    pinned_store = SessionStore(max_sessions=1, base_dir=tmp_path / "pinned")
    try:
        b1 = pinned_store.get_or_create()
        b1.active_ops = 1
        with pytest.raises(SessionLimitError):
            pinned_store.get_or_create()
        assert b1.root_dir.exists()
        b1.active_ops = 0
    finally:
        pinned_store.close()

    # 3. DNS-rebinding Host header cannot resolve config-embedded local model paths
    priv = tmp_path / "priv.csv"
    priv.write_text("ra,dec,I\n150.0,-30.0,5.0\n")
    with TestClient(create_app(allow_local_paths=True)) as local_client:
        cfg_local = {
            "telescope": "SKA-MID-AAstar",
            "center": "10h00m00s -30d00m00s",
            "observation": {
                "frequency_mhz": 1393.24,
                "bandwidth_mhz": 25.0,
                "n_channels": 8,
                "observation_time_s": 60,
            },
            "imaging": [{"tag": "cont", "imager": "wsclean", "fov_deg": 0.7, "pixels": 512}],
            "models": [{"type": "component_sky_model", "path": str(priv)}],
        }
        r_spoof = local_client.post(
            "/api/estimate", json={"config": cfg_local}, headers={"Host": "attacker.example:8081"}
        ).json()
        r_ok = local_client.post(
            "/api/estimate", json={"config": cfg_local}, headers={"Host": "127.0.0.1:8081"}
        ).json()
        assert r_spoof["detectability"] == []
        assert len(r_ok["detectability"]) == 1

    # 4. Adding a flag must not bring back command flags that SKASim overrides (-mgain, -niter)
    base_cfg = {
        "telescope": "SKA-MID-AAstar",
        "center": "10h00m00s -30d00m00s",
        "observation": {
            "frequency_mhz": 1393.24,
            "bandwidth_mhz": 25.0,
            "n_channels": 8,
            "observation_time_s": 600,
        },
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "fov_deg": 0.7,
                "pixels": 1024,
                "robust": -0.5,
                "wsclean_command": (
                    "wsclean -mgain 0.3 -niter 123 -padding 1.8 -taper-gaussian 5asec"
                ),
            }
        ],
    }
    est_applied = _apply_extra_fields(base_cfg, {"cont": "-weight briggs 0.5"})
    exp_applied = json.loads(
        export_skasim_config(
            SimConfig.model_validate(base_cfg), extra_flags={"cont": "-weight briggs 0.5"}
        )
    )
    assert est_applied["imaging"][0]["robust"] == pytest.approx(0.5)
    assert exp_applied["imaging"][0]["robust"] == pytest.approx(0.5)

    exp_keep = json.loads(
        export_skasim_config(SimConfig.model_validate(base_cfg), extra_flags={"cont": "-pol Q"})
    )["imaging"][0]
    assert "mgain" not in exp_keep and "clean_iterations" not in exp_keep
    assert exp_keep["padding"] == pytest.approx(1.8)
    assert "-taper-gaussian 5asec" in exp_keep["wsclean_command"]
    assert "-pol Q" in exp_keep["wsclean_command"]

    # 5. Undersampled 10" x 0.1" elliptical beam solid angle & fast 4096^2 coarse-to-fine peak
    sheet = np.ones((96, 96), dtype=np.float32)
    pk = _convolved_peak_jy_per_beam(sheet, (-1.0, 0.0, 0.0, 1.0), 1.0, 10.0, 0.1, 30.0)
    assert pk == pytest.approx(np.pi * 10.0 * 0.1 / (4.0 * np.log(2.0)), rel=1e-3)

    w4k = WCS(naxis=2)
    w4k.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    w4k.wcs.crval = [150.0, -30.0]
    w4k.wcs.crpix = [2048.5, 2048.5]
    w4k.wcs.cdelt = [-0.5 / 3600.0, 0.5 / 3600.0]
    arr4k = np.zeros((4096, 4096), dtype=np.float32)
    arr4k[2048, 2048] = 1.0
    m4k = SkyModelDescriptor(
        kind="static_stokes_maps", name="pt4k", data=arr4k, wcs=w4k, bunit="Jy/pixel"
    )
    run4k = resolve_run(base_cfg)
    t0 = time.perf_counter()
    det4k = model_detectability(
        m4k,
        run4k,
        "cont",
        SimpleNamespace(maj_arcsec=2.4, min_arcsec=2.2, pa_deg=15.0),
        60.0,
        1e-4,
        1e-4,
    )
    assert time.perf_counter() - t0 < 1.5
    assert det4k.peak_jy_per_beam == pytest.approx(1.0, rel=0.03)


_IMAGE = _fits_bytes(np.ones((32, 32), dtype=np.float32))


@pytest.fixture(scope="module")
def local():
    """A client on the user's own machine, which may also load files by path."""
    app = create_app(allow_local_paths=True)
    with TestClient(app, client=("127.0.0.1", 50000), base_url="http://localhost") as client:
        yield client


@pytest.mark.parametrize("source", ["upload", "server path"])
@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("page.fits", b"<!DOCTYPE html><html><body>Not found</body></html>"),
        ("empty.fits", b""),
        ("cut_header.fits", _IMAGE[:1000]),
        ("cut_data.fits", _IMAGE[:4000]),
        ("broken.fits.gz", b"\x1f\x8b\x08\x00" + bytes(20)),
        ("plot.png", b"\x89PNG\r\n\x1a\n" + bytes(200)),
        ("votable.xml", b'<?xml version="1.0"?><VOTABLE version="1.3"/>'),
        ("ds9.reg", b"# Region file format: DS9\nfk5\ncircle(150,-30,5)\n"),
        ("binary.csv", bytes(range(256))),
        ("broken.json", b"{not json"),
        ("short.json", b'[{"ra": 1, "dec": 2}]'),
        ("badrow.csv", b"ra,dec,I\n1,2,abc\n"),
    ],
)
def test_unreadable_files_get_a_message_that_names_them(local, tmp_path, source, name, content):
    """These used to end in a bare "Internal Server Error" or a raw pydantic dump."""
    if source == "upload":
        res = local.post("/api/models", files={"file": (name, content)})
    else:
        (tmp_path / name).write_bytes(content)
        res = local.post("/api/models/local", json={"path": str(tmp_path / name)})
    assert res.status_code == 400, res.text
    detail = res.json()["detail"]
    assert detail.startswith(name) or f" {name}" in detail
    for raw in ("validation error", "pydantic", "Errno", "codec", "skasim_planner_sessions_"):
        assert raw not in detail


def test_unusual_upload_names_are_accepted(client):
    """File systems allow 255 bytes per name, and table.fits is not a CASA table file."""
    for name in ("x" * 300 + ".fits", "ñ" * 200 + ".fits", "table.fits"):
        res = client.post("/api/models", files={"file": (name, _IMAGE)})
        assert res.status_code == 200, res.text
        assert res.json()["model"]["name"] == name
    res = client.post("/api/models", files={"file": ("table.f0", b"junk")})
    assert res.status_code == 400 and "whole .model folder" in res.json()["detail"]


def test_unreadable_config_path_is_reported(local, tmp_path):
    path = tmp_path / "latin.json"
    path.write_bytes('{"telescope": "SKA-MID-AAstar"} // señal'.encode("latin-1"))
    res = local.post("/api/config/import", json={"config_path": str(path)})
    assert res.status_code == 422 and res.json()["detail"] == "latin.json is not UTF-8 text."
    res = local.post("/api/config/import", json={"config_path": "/nope/" + "x" * 5000})
    assert res.status_code == 422 and "File name too long" in res.json()["detail"]
    res = local.post("/api/config/import", json={"raw_json": '{"observation": {"n_channels": 0}}'})
    assert res.json()["detail"].startswith("observation.n_channels: ")


@pytest.mark.parametrize(("integration", "dump_time"), [(20, 20.0), (7200, 3600.0), (0, None)])
def test_imported_integration_time_can_be_estimated(client, integration, dump_time):
    """An imported value above the API's own limit used to make every later request fail."""
    config = _default_payload(client)["config"]
    config["observation"]["integration_time_s"] = integration
    res = client.post("/api/config/import", json={"raw_json": json.dumps(config)}).json()
    assert res.get("dump_time_s") == dump_time
    message = next(c["message"] for c in res["checks"] if c["code"] == "ignored_integration_time")
    assert ("maximum instead of 7200 s" in message) == (integration == 7200)
    req = {"config": res["config"], "dump_time_s": res.get("dump_time_s", 8.0)}
    assert client.post("/api/resolve", json=req).status_code == 200
