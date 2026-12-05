"""FastAPI REST endpoint and session isolation tests."""

from __future__ import annotations

import base64
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from skasim_planner.api import create_app
from skasim_planner.registry import C_M_S


def _default_payload(client: TestClient) -> dict:
    presets = client.get("/api/presets").json()
    default = presets["hi_state"]  # HI worked example: cont + hi passes
    # Use a shorter duration in unit tests so all endpoints complete in <0.5s.
    default["config"]["observation"]["observation_time_s"] = 1800
    return default


def test_health_telescopes_presets_and_name_resolution():
    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["allow_local_paths"] is False

        t = client.get("/api/telescopes")
        assert t.status_code == 200
        names = {a["name"] for a in t.json()["telescopes"]}
        assert "SKA-MID-AAstar" in names
        assert "SKA-LOW-AAstar" in names

        p = client.get("/api/presets")
        assert p.status_code == 200
        assert "default_state" in p.json()
        # The planner starts on a wideband continuum setup, not the narrow HI example.
        start_obs = p.json()["default_state"]["config"]["observation"]
        assert start_obs["frequency_mhz"] == 1355.0
        assert start_obs["bandwidth_mhz"] == 810.0
        assert start_obs["n_channels"] == 64
        assert [im["tag"] for im in p.json()["default_state"]["config"]["imaging"]] == ["cont"]
        assert p.json()["hi_state"]["config"]["observation"]["bandwidth_mhz"] == 25.0
        assert len(p.json()["targets"]) > 10

        r = client.get("/api/resolve-name", params={"q": "M87", "online": "false"})
        assert r.status_code == 200
        body = r.json()
        assert body["resolved"] is True
        assert body["source"] == "list"
        assert abs(body["dec_deg"] - 12.39) < 0.1


def test_resolve_estimate_psf_uv_and_binary_preview():
    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        default = _default_payload(client)
        demos = client.post("/api/models/demos", json={}).json()
        sid = demos["session_id"]
        assert len(demos["models"]) == 3

        req = {
            "config": default["config"],
            "active_tag": "cont",
            "session_id": sid,
            "extra_flags": default["extra_flags"],
        }

        res = client.post("/api/resolve", json=req)
        assert res.status_code == 200
        assert res.json()["grid"]["n_channels"] == 500

        est = client.post("/api/estimate", json=req)
        assert est.status_code == 200
        ebody = est.json()
        assert ebody["kpis"]["continuum_rms_jy"]["value"] > 0
        assert ebody["kpis"]["psf_maj_arcsec"]["value"] > 0
        assert len(ebody["model_spectra"]) == 3
        assert len(ebody["track"]["elevation_deg"]) == 200

        st = client.post(
            "/api/solve-time",
            json={**req, "target_rms_jy": ebody["kpis"]["continuum_rms_jy"]["value"] / 2},
        )
        assert st.status_code == 200
        assert st.json()["duration_s"] == 7200
        assert st.json()["mode"] == "continuum"

        st_hi = client.post(
            "/api/solve-time",
            json={
                **req,
                "active_tag": "hi",
                "mode": "auto",
                "target_rms_jy": ebody["kpis"]["channel_rms_jy"]["value"] / 2,
            },
        )
        assert st_hi.status_code == 200
        assert st_hi.json()["mode"] == "channel"

        psf = client.post("/api/psf", json=req)
        assert psf.status_code == 200
        pbody = psf.json()
        raw = base64.b64decode(pbody["image_b64"])
        img = np.frombuffer(raw, dtype=np.float32).reshape(pbody["size"], pbody["size"])
        assert np.isclose(img.max(), 1.0, atol=0.05)
        if "display_size" in pbody:  # finer resampling of the same field
            n_fine = pbody["display_size"]
            fine = np.frombuffer(base64.b64decode(pbody["display_image_b64"]), dtype=np.float32)
            assert fine.size == n_fine**2 and n_fine % pbody["size"] == 0
            assert n_fine * pbody["display_cell_arcsec"] == pytest.approx(
                pbody["size"] * pbody["cell_arcsec"]
            )
            assert np.isclose(fine.max(), 1.0, atol=0.05)

        uv = client.post("/api/uv", json=req)
        assert uv.status_code == 200
        assert len(uv.json()["u"]) > 100

        prev = client.post(
            "/api/preview",
            json={**req, "view": "restored", "size": 128, "zoom": 1.0},
        )
        assert prev.status_code == 200
        assert prev.headers["content-type"] == "application/octet-stream"
        meta = json.loads(prev.headers["X-Preview-Meta"])
        arr = np.frombuffer(prev.content, dtype=np.float32)
        assert arr.size == 128 * 128
        assert meta["sigma_jy"] > 0
        assert len(meta["footprints"]) == 3


def test_inline_source_builder_and_session_isolation(tmp_path):
    # Create a tiny valid CSV catalogue on disk to test localhost-path guard.
    csv_file = tmp_path / "tiny.csv"
    csv_file.write_text(
        "ra,dec,I,spec_index,ref_freq\n150.0,-30.0,0.05,-0.7,1.4e9\n", encoding="utf-8"
    )

    # Remote mode must reject /api/models/local with 403.
    remote_app = create_app(allow_local_paths=False)
    with TestClient(remote_app) as client:
        denied = client.post("/api/models/local", json={"path": str(csv_file)})
        assert denied.status_code == 403

    # Local mode permits /api/models/local and isolates sessions cleanly.
    local_app = create_app(allow_local_paths=True)
    with TestClient(local_app) as client:
        ok = client.post("/api/models/local", json={"path": str(csv_file)})
        assert ok.status_code == 200
        sid_a = ok.json()["session_id"]

        builder = client.post(
            "/api/models/builder",
            json={
                "name": "Target test",
                "center_ra_deg": 150.0,
                "center_dec_deg": -30.0,
                "sources": [
                    {
                        "east_offset_arcsec": 0.0,
                        "north_offset_arcsec": 0.0,
                        "flux_jy": 0.01,
                        "spectral_index": -0.7,
                        "major_axis_arcsec": 3.0,
                        "minor_axis_arcsec": 2.0,
                        "pa_deg": 30.0,
                    }
                ],
            },
        )
        assert builder.status_code == 200
        sid_b = builder.json()["session_id"]
        assert sid_b != sid_a
        assert builder.json()["model"]["n_sources"] == 1

        # Toggle and delete inside session B without affecting session A.
        mid_b = builder.json()["model"]["model_id"]
        toggled = client.patch(f"/api/models/{mid_b}", json={"session_id": sid_b, "enabled": False})
        assert toggled.status_code == 200
        assert toggled.json()["model"]["enabled"] is False
        deleted = client.delete(f"/api/models/{mid_b}", params={"session_id": sid_b})
        assert deleted.status_code == 200


def test_config_and_summary_and_session_exports():
    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        default = _default_payload(client)

        exp = client.post(
            "/api/config/export",
            json={"config": default["config"], "extra_flags": default["extra_flags"]},
        )
        assert exp.status_code == 200
        raw_json = exp.json()["json"]

        imp = client.post("/api/config/import", json={"raw_json": raw_json})
        assert imp.status_code == 200
        assert imp.json()["config"]["telescope"] == "SKA-MID-AAstar"

        bad = client.post("/api/config/import", json={"raw_json": '{"unknown_key": 1}'})
        assert bad.status_code == 422

        # The config editor parses without creating or clearing a session.
        sid = imp.json()["session_id"]
        edited = json.loads(raw_json)
        edited["observation"]["observation_time_s"] = 7200
        parsed = client.post(
            "/api/config/import",
            json={"raw_json": json.dumps(edited), "session_id": sid, "parse_only": True},
        )
        assert parsed.status_code == 200
        body = parsed.json()
        assert body["config"]["observation"]["observation_time_s"] == 7200
        assert "session_id" not in body and "models" not in body

        md = client.post(
            "/api/export/summary",
            json={"config": default["config"], "active_tag": "cont", "format": "markdown"},
        )
        assert md.status_code == 200
        assert "# SKA Observation Plan" in md.text
        assert "Continuum rms" in md.text

        js = client.post(
            "/api/export/summary",
            json={"config": default["config"], "active_tag": "cont", "format": "json"},
        )
        assert js.status_code == 200
        assert js.json()["kpis"]["continuum_rms_jy"]["value"] > 0

        sess_out = client.post("/api/session/export", json={"state": default})
        assert sess_out.status_code == 200
        sess_in = client.post("/api/session/import", json={"raw_json": sess_out.json()["json"]})
        assert sess_in.status_code == 200
        assert sess_in.json()["state"]["title"] == default["title"]


def test_spa_static_serving_and_api_404():
    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "SKASim Planner" in root.text

        missing_api = client.get("/api/does-not-exist")
        assert missing_api.status_code == 404


def test_preview_meta_reports_zoom_independent_image_sigma():
    """`image_sigma_jy` is the full-resolution noise: the same at every zoom, unlike `sigma_jy`."""
    with TestClient(create_app()) as client:
        req = {**_default_payload(client), "active_tag": "cont", "view": "restored", "size": 64}
        est = client.post("/api/estimate", json=req).json()["kpis"]
        cont_rms = est["continuum_rms_jy"]["value"]

        def meta(**options):
            r = client.post("/api/preview", json={**req, **options})
            assert r.status_code == 200, r.text
            return json.loads(r.headers["X-Preview-Meta"])

        wide, close = meta(zoom=1.0), meta(zoom=64.0)
        assert wide["pixel_averaged"] and not close["pixel_averaged"]
        # The display cell averages the noise down when zoomed out; the image noise does not.
        assert wide["sigma_jy"] < 0.5 * close["sigma_jy"]
        assert wide["image_sigma_jy"] == pytest.approx(cont_rms, rel=1e-9)
        assert close["image_sigma_jy"] == pytest.approx(cont_rms, rel=1e-9)
        assert wide["noise_drawn"] and close["noise_drawn"]

        # Noise switched off for the preview: nothing drawn, but the image noise is still known.
        quiet = meta(zoom=1.0, noise=False)
        assert quiet["sigma_jy"] == 0.0 and not quiet["noise_drawn"]
        assert quiet["image_sigma_jy"] == pytest.approx(cont_rms, rel=1e-9)

        # Jy/pixel model view carries no noise; a single channel uses the channel rms.
        assert meta(view="model")["image_sigma_jy"] == 0.0
        chan = meta(active_tag="hi", channel=10)
        chan_rms = client.post("/api/estimate", json={**req, "active_tag": "hi"}).json()["kpis"][
            "channel_rms_jy"
        ]["value"]
        assert chan["image_sigma_jy"] == pytest.approx(chan_rms, rel=0.02)

        # A plan without simulated noise has no image noise to anchor to.
        quiet_plan = {**req, "config": json.loads(json.dumps(req["config"]))}
        quiet_plan["config"]["noise_injection"]["enabled"] = False
        r = client.post("/api/preview", json=quiet_plan)
        assert r.status_code == 200, r.text
        noiseless = json.loads(r.headers["X-Preview-Meta"])
        assert noiseless["image_sigma_jy"] == 0.0 and not noiseless["noise_drawn"]


def test_channel_preview_grid_reuse(monkeypatch):
    from time import perf_counter
    from unittest.mock import Mock

    from skasim_planner.estimate import preview

    grid = Mock(wraps=preview.grid_visibilities)
    monkeypatch.setattr(preview, "grid_visibilities", grid)
    with TestClient(create_app()) as client:
        payload = _default_payload(client)
        payload["config"]["observation"]["observation_time_s"] = 240
        demos = client.post("/api/models/demos", json={}).json()
        cube = next(m for m in demos["models"] if m["kind"] == "spectral_cube")
        payload.update(
            session_id=demos["session_id"],
            model_ids=[cube["model_id"]],
            size=256,
            active_tag="hi",
            center_l_deg=-5 / 60,
            center_m_deg=-4 / 60,
        )

        def channel(k, **options):
            result = client.post("/api/preview", json={**payload, "channel": k, **options})
            assert result.status_code == 200, result.text
            return result.content

        first = channel(249)
        start = perf_counter()
        second = channel(250)
        assert perf_counter() - start < 0.15
        assert grid.call_count == 1
        assert grid.call_args.kwargs["frequencies_mhz"] == (1393.24,)
        assert first != second
        assert channel(249, noise=False) != channel(250, noise=False)
        assert channel(250) == second
        channel(250, flagged_stations=[0])
        assert grid.call_count == 2
        payload["config"]["observation"]["bandwidth_mhz"] = 100
        channel(249)
        channel(250)
        assert grid.call_count == 4


def test_flagged_station_cache_and_validation(monkeypatch):
    from unittest.mock import Mock

    from skasim_planner.api import routes
    from skasim_planner.registry import get_array

    psf = Mock(wraps=routes.compute_psf)
    monkeypatch.setattr(routes, "compute_psf", psf)
    with TestClient(create_app()) as client:
        req = _default_payload(client)
        req["config"]["observation"]["observation_time_s"] = 48
        req.update(gridding="nearest", size=64, zoom=256, noise=False)
        n = get_array(req["config"]["telescope"]).n_stations
        for flagged in ([], [0, 1], [1, 0, 1], [2, 3]):
            result = client.post("/api/preview", json={**req, "flagged_stations": flagged})
            assert result.status_code == 200, result.text
        assert psf.call_count == 3
        for invalid in ([-1], [n], list(range(n - 1))):
            result = client.post("/api/resolve", json={**req, "flagged_stations": invalid})
            assert result.status_code == 422


def test_custom_dump_time_affects_smearing_and_ms_size():
    with TestClient(create_app()) as client:
        req = _default_payload(client)
        req["config"]["observation"]["observation_time_s"] = 3600

        assert req.pop("dump_time_s") == 8.0
        base = client.post("/api/estimate", json=req)
        assert base.status_code == 200, base.text
        base_data = base.json()
        assert base_data["sampling"]["dump_time_s"] == 8.0
        assert base_data["sampling"]["n_timesteps"] == 450
        assert not any(c["code"] == "custom_dump_time" for c in base_data["checks"])

        legacy = client.post("/api/resolve", json={**req, "dump_time_s": 7.997})
        assert legacy.status_code == 200
        assert not any(c["code"] == "custom_dump_time" for c in legacy.json()["checks"])

        fast = client.post("/api/estimate", json={**req, "dump_time_s": 1.0})
        assert fast.status_code == 200, fast.text
        fast_data = fast.json()
        assert fast_data["sampling"]["dump_time_s"] == 1.0
        assert fast_data["sampling"]["n_timesteps"] == 3600
        assert (
            fast_data["kpis"]["ms_size_bytes"]["value"]
            > base_data["kpis"]["ms_size_bytes"]["value"]
        )
        assert any(c["code"] == "custom_dump_time" for c in fast_data["checks"])

        slow = client.post("/api/estimate", json={**req, "dump_time_s": 60.0})
        assert slow.status_code == 200, slow.text
        slow_data = slow.json()
        assert slow_data["sampling"]["n_timesteps"] == 60
        assert (
            slow_data["smearing"]["primary_beam_half_power"]["time_peak"]
            < base_data["smearing"]["primary_beam_half_power"]["time_peak"]
            < fast_data["smearing"]["primary_beam_half_power"]["time_peak"]
        )

        bad = client.post("/api/estimate", json={**req, "dump_time_s": 0.0})
        assert bad.status_code == 422


@pytest.mark.parametrize(
    "telescope, version, dec_deg, freq_mhz, bw_mhz",
    [
        ("VLA", "a", 35, 1500, 1000),
        ("e-MERLIN", None, 53, 1510, 512),
        ("SKA-MID-AAstar", None, -31, 1355, 810),
    ],
)
def test_wideband_uv_samples_fit_max_baseline_circle(telescope, version, dec_deg, freq_mhz, bw_mhz):
    with TestClient(create_app()) as client:
        cfg = {
            "telescope": telescope,
            "center": f"180 {dec_deg}",
            "observation": {
                "frequency_mhz": freq_mhz,
                "bandwidth_mhz": bw_mhz,
                "n_channels": 64,
                "observation_time_s": 14400,
            },
            "imaging": [{"tag": "cont", "pixels": 256, "cell_size_arcsec": 0.1}],
        }
        if version is not None:
            cfg["telescope_version"] = version
        response = client.post("/api/uv", json={"config": cfg})
        assert response.status_code == 200, response.text
        uv = response.json()
        max_freq_mhz = max(uv["subband_freqs_mhz"])
        assert freq_mhz < max_freq_mhz <= freq_mhz + bw_mhz / 2
        radius = uv["bmax_m"] * max_freq_mhz * 1e6 / C_M_S
        # qmax_lambda also covers samples omitted from the scatter payload. Allow float32 rounding.
        assert max(uv["qmax_lambda"], np.hypot(uv["u"], uv["v"]).max()) <= radius * (1 + 2e-7)
        # Wideband samples do exceed the old band-centre circle that the plot used to draw.
        assert uv["qmax_lambda"] > uv["bmax_m"] * freq_mhz * 1e6 / C_M_S


@pytest.mark.parametrize("frequency", [6550, 11850])
def test_band5_reports_active_stations_and_uv_range(frequency):
    with TestClient(create_app()) as client:
        req = _default_payload(client)
        req["config"]["observation"].update(observation_time_s=8, frequency_mhz=frequency)
        req["config"]["imaging"] = [{"tag": "dirty", "imager": "oskar-dirty", "pixels": 512}]
        req.update(active_tag="dirty", extra_flags={"dirty": "-minuv-l 500 -maxuv-l 50000"})
        for endpoint in ("resolve", "estimate"):
            res = client.post(f"/api/{endpoint}", json=req)
            assert res.status_code == 200, res.text
            assert res.json()["active_stations"] == 80
            assert len(res.json()["band_excluded_stations"]) == 64
        uv = client.post("/api/uv", json=req).json()
        q = np.hypot(uv["u"], uv["v"])
        assert len(q) == 3160
        assert uv["umin_lambda"] == uv["qmin_lambda"] == pytest.approx(q.min())
        assert uv["qmax_lambda"] == pytest.approx(q.max())
        assert uv["umax_lambda"] <= uv["qmax_lambda"]
        psf = client.post("/api/psf", json=req).json()
        assert (psf["minuv_lambda"], psf["maxuv_lambda"]) == (500, 50000)


def test_preview_fits_export_2d_and_cube():
    import io

    from astropy.io import fits
    from astropy.wcs import WCS

    with TestClient(create_app()) as client:
        req = _default_payload(client)
        req["config"]["observation"].update(
            observation_time_s=64,
            bandwidth_mhz=1.6,
            channel_width_mhz=0.2,  # 8 channels for a fast cube test
        )
        # 1. Panned & zoomed 2D continuum export
        p2d = {
            **req,
            "active_tag": "cont",
            "view": "restored",
            "size": 64,
            "zoom": 4.0,
            "center_l_deg": 0.04,
            "center_m_deg": -0.02,
            "seed": 7,
        }
        raw = client.post("/api/preview", json=p2d)
        assert raw.status_code == 200, raw.text
        meta = json.loads(raw.headers["X-Preview-Meta"])
        screen = np.frombuffer(raw.content, dtype=np.float32).reshape(64, 64)

        r2d = client.post("/api/preview/fits", json=p2d)
        assert r2d.status_code == 200, r2d.text
        assert r2d.headers["X-Fits-Cube"] == "0"
        assert "filename=" in r2d.headers["Content-Disposition"]
        with fits.open(io.BytesIO(r2d.content)) as hdul:
            hdr = hdul[0].header
            data = hdul[0].data
            assert data.shape == (64, 64)
            # FITS flips row 0 to bottom (North up); pixels must match the screen exactly.
            np.testing.assert_array_equal(data, screen[::-1, :])
            assert hdr["BUNIT"] == "Jy/beam"
            assert hdr["BMAJ"] > 0 and hdr["BMIN"] > 0
            assert hdr["CTYPE1"] == "RA---SIN" and hdr["CTYPE2"] == "DEC--SIN"
            wcs = WCS(hdr)
            # CRPIX (1-based) maps back to the exact phase centre even when panned.
            ra_c, dec_c = wcs.pixel_to_world_values(hdr["CRPIX1"] - 1.0, hdr["CRPIX2"] - 1.0)
            assert float(ra_c) == pytest.approx(meta["center_ra_deg"], abs=1e-6)
            assert float(dec_c) == pytest.approx(meta["center_dec_deg"], abs=1e-6)

        # 2. Automatic 3D spectral cube export when active imaging pass is spectral_mode="cube"
        pcube = {
            **req,
            "active_tag": "hi",
            "view": "restored",
            "size": 64,
            "zoom": 2.0,
            "center_l_deg": -0.005,
            "center_m_deg": 0.005,
            "seed": 11,
        }
        r3d = client.post("/api/preview/fits", json=pcube)
        assert r3d.status_code == 200, r3d.text
        assert r3d.headers["X-Fits-Cube"] == "1"
        assert r3d.headers["X-Fits-Channels"] == "8"
        with fits.open(io.BytesIO(r3d.content)) as hdul:
            hdr = hdul[0].header
            cube = hdul[0].data
            assert cube.shape == (8, 64, 64)
            assert hdr["CTYPE3"] == "FREQ"
            assert hdr["CDELT3"] == pytest.approx(0.2e6, rel=1e-6)
            assert np.all(np.isfinite(cube))
            # Channels should have independent noise realizations
            assert not np.allclose(cube[0], cube[1])
            # Signal peak and per-channel thermal noise should match single-channel preview
            ch0 = client.post("/api/preview", json={**pcube, "channel": 0})
            ch0_arr = np.frombuffer(ch0.content, dtype=np.float32).reshape(64, 64)
            ch0_sigma = json.loads(ch0.headers["X-Preview-Meta"])["expected_sigma_jy"]
            assert float(cube[0].max()) == pytest.approx(float(ch0_arr.max()), rel=0.02)
            assert float(np.std(cube[1] - cube[0]) / np.sqrt(2)) == pytest.approx(
                ch0_sigma, rel=0.25
            )


def test_config_bundle_contains_every_referenced_file():
    import io
    import zipfile

    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        default = _default_payload(client)
        demos = client.post("/api/models/demos", json={}).json()
        req = {
            "config": default["config"],
            "extra_flags": default["extra_flags"],
            "session_id": demos["session_id"],
            "model_ids": [m["model_id"] for m in demos["models"]],
        }
        exp = client.post("/api/config/export", json=req).json()
        cfg = json.loads(exp["json"])
        referenced = {
            v
            for m in cfg["models"]
            for k, v in m.items()
            if k != "type" and isinstance(v, str) and v.startswith("models/")
        }
        listed = {f["path"] for f in exp["files"]}
        assert listed == referenced and exp["external_files"] == []
        assert all(f["bytes"] for f in exp["files"])

        res = client.post("/api/config/bundle", json={**req, "folder": "plan"})
        assert res.status_code == 200
        assert res.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
            sizes = {i.filename: i.file_size for i in zf.infolist()}
        assert set(sizes) == {"plan/skasim-plan.json", *(f"plan/{p}" for p in referenced)}
        # The manifest sizes shown in the Config tab are the sizes written to the bundle.
        assert {f"plan/{f['path']}": f["bytes"] for f in exp["files"]} == {
            k: v for k, v in sizes.items() if k != "plan/skasim-plan.json"
        }

        edited = json.dumps({**cfg, "seed": 7})
        res = client.post("/api/config/bundle", json={**req, "config_text": edited})
        with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
            assert json.loads(zf.read("skasim-plan/skasim-plan.json"))["seed"] == 7
        bad = client.post("/api/config/bundle", json={**req, "folder": "../x"})
        assert bad.status_code == 422


def test_preview_grid_cache_counts_bare_arrays():
    """The CLEAN split's PSF grids are cached as bare arrays; they count towards the budget."""
    from skasim_planner.api.routes import _grid_tuple_bytes

    a = np.zeros((64, 64), dtype=np.float32)
    assert _grid_tuple_bytes(a) == 256 + a.nbytes
    assert _grid_tuple_bytes((a, 1.0, a)) == 256 + 2 * a.nbytes
    assert _grid_tuple_bytes(None) == 256
