"""FastAPI REST endpoint and session isolation tests."""

from __future__ import annotations

import base64
import json

import numpy as np
from fastapi.testclient import TestClient

from skasim_planner.api import create_app


def _default_payload(client: TestClient) -> dict:
    presets = client.get("/api/presets").json()
    default = presets["default_state"]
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
