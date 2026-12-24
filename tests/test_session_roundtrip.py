"""Planner session files: format version 2 round trip, version 1 compatibility, and the
information a saved session needs to rebuild its sky models exactly."""

from __future__ import annotations

import copy
import json

import pytest
from fastapi.testclient import TestClient

from skasim_planner.api import create_app
from skasim_planner.export import SESSION_FORMAT_VERSION


@pytest.fixture()
def client():
    app = create_app(allow_local_paths=False)
    with TestClient(app) as c:
        yield c


def _non_default_state(default: dict) -> dict:
    state = copy.deepcopy(default)
    state["title"] = "Round-trip test plan"
    state["track_mode"] = "skasim_culmination_start"
    state["beam_model"] = "skasim"
    state["low_model"] = "skasim_flat"
    state["gridding"] = "natural" if state.get("gridding") != "natural" else "uniform"
    state["exact"] = not state.get("exact", False)
    state["min_el_deg"] = 25.0
    state["dump_time_s"] = 4.0
    state["flagged_stations"] = [1, 3, 7]
    cfg = state["config"]
    cfg["center"] = "12h30m49.42s +12d23m28.0s"
    cfg["observation"]["frequency_mhz"] = 1100.0
    cfg["observation"]["bandwidth_mhz"] = 200.0
    cfg["observation"]["observation_time_s"] = 5400.0
    cfg["rms"] = True
    cfg["noise_rms_start"] = 1e-5
    cfg["noise_rms_end"] = 2e-5
    state["extra_flags"] = {state["active_tag"]: "-minuv-l 100 -taper-gaussian 2asec"}
    return state


NON_DEFAULT_UI = {
    "tab": "array",
    "preview": {
        "view": "dirty",
        "pb_corrected": True,
        "pb_cutoff": 0.35,
        "channel": 3,
        "resolution": 512,
        "zoom": 4.0,
        "center_l_deg": 0.0123,
        "center_m_deg": -0.0456,
    },
    "noise_seed": 7,
    "residuals": True,
    "smearing": True,
    "calibration_errors": {
        "enabled": True,
        "params": {"amp_rms_pct": 5, "phase_rms_deg": 15, "interval_s": 120, "seed": 4},
    },
    "sky_display": {"colormap": "viridis", "stretch": "linear", "scaleMode": "p99", "gain": 1.7},
    "line": "OH 1667 MHz",
    "sky_flux_unit": "uJy",
    "spectrum_show_oh": True,
    "array_view": {"psf_scale": "linear", "layout_span": 2500.0, "uv_span": 12000.0},
    "setup": {"spectral_tab": "line", "duration_unit": "min", "rms_target_ujy": 2.5},
}

NON_DEFAULT_MODELS = [
    {"origin": "demo", "model_id": "demo_frii", "enabled": False, "center": [150.0, -30.0]},
    {
        "origin": "builder",
        "name": "Two points",
        "enabled": True,
        "center": [187.7, 12.4],
        "sources": [{"flux_jy": 0.01, "east_offset_arcsec": 30.0}],
        "moved_to": [188.0, 12.0],
    },
    {"origin": "upload", "name": "cube.fits", "enabled": True},
]


def test_session_v2_round_trip_of_non_default_state(client):
    default = client.get("/api/presets").json()["default_state"]
    state = _non_default_state(default)
    out = client.post(
        "/api/session/export",
        json={"state": state, "ui": NON_DEFAULT_UI, "sky_models": NON_DEFAULT_MODELS},
    )
    assert out.status_code == 200, out.text
    envelope = json.loads(out.json()["json"])
    assert envelope["format"] == "skasim-planner-session"
    assert envelope["format_version"] == SESSION_FORMAT_VERSION == 2

    back = client.post("/api/session/import", json={"raw_json": out.json()["json"]})
    assert back.status_code == 200, back.text
    body = back.json()
    assert body["format_version"] == 2
    assert body["state"] == state
    assert body["ui"] == NON_DEFAULT_UI
    assert body["sky_models"] == NON_DEFAULT_MODELS


def test_session_v1_file_still_imports(client):
    default = client.get("/api/presets").json()["default_state"]
    v1 = {
        "format": "skasim-planner-session",
        "format_version": 1,
        "planner_version": "0.1.0",
        "saved_at_utc": "2026-11-30T12:00:00+00:00",
        "state": {**default, "flagged_stations": [2]},
    }
    back = client.post("/api/session/import", json={"raw_json": json.dumps(v1)})
    assert back.status_code == 200, back.text
    body = back.json()
    assert body["format_version"] == 1
    assert body["state"]["flagged_stations"] == [2]
    assert body["state"]["config"] == default["config"]
    # A v1 file never listed display settings or models: defaults, and keep current models.
    assert body["ui"] == {}
    assert body["sky_models"] is None


@pytest.mark.parametrize(
    "envelope,detail",
    [
        ({"format": "skasim-planner-session", "format_version": 3, "state": {}}, "version"),
        ({"format": "skasim-planner-session", "format_version": True, "state": {}}, "version"),
        ({"format": "other", "format_version": 2, "state": {}}, "Not a valid"),
        ({"format": "skasim-planner-session", "format_version": 2, "state": []}, "state"),
    ],
)
def test_session_import_rejects_bad_envelopes(client, envelope, detail):
    r = client.post("/api/session/import", json={"raw_json": json.dumps(envelope)})
    assert r.status_code == 422
    assert detail in r.json()["detail"]


def test_session_v2_malformed_optional_parts_become_defaults(client):
    envelope = {
        "format": "skasim-planner-session",
        "format_version": 2,
        "state": {"title": "x"},
        "ui": ["not", "an", "object"],
        "sky_models": [{"origin": "demo"}, "junk", 3],
    }
    body = client.post("/api/session/import", json={"raw_json": json.dumps(envelope)}).json()
    assert body["ui"] == {}
    assert body["sky_models"] == [{"origin": "demo"}]


def test_model_records_carry_what_a_session_needs(client):
    demos = client.post("/api/models/demos", json={"center_ra_deg": 150.0, "center_dec_deg": -30.0})
    sid = demos.json()["session_id"]
    assert {m["origin"] for m in demos.json()["models"]} == {"demo"}

    built = client.post(
        "/api/models/builder",
        json={
            "session_id": sid,
            "name": "Pair",
            "center_ra_deg": 151.25,
            "center_dec_deg": -29.5,
            "sources": [{"flux_jy": 0.02, "east_offset_arcsec": 40.0}],
        },
    ).json()["model"]
    assert built["origin"] == "builder"
    assert (built["build_center_ra_deg"], built["build_center_dec_deg"]) == (151.25, -29.5)

    moved = client.post(
        "/api/models/demo_hi/move",
        json={"session_id": sid, "target_ra_deg": 152.5, "target_dec_deg": -31.25},
    ).json()["model"]
    assert (moved["moved_center_ra_deg"], moved["moved_center_dec_deg"]) == (152.5, -31.25)

    listed = client.get("/api/models", params={"session_id": sid})
    assert listed.status_code == 200
    ids = [m["model_id"] for m in listed.json()["models"]]
    assert ids[:3] == ["demo_catalogue", "demo_frii", "demo_hi"]
    assert built["model_id"] in ids
    assert client.get("/api/models", params={"session_id": "nope"}).json()["models"] == []


def test_background_regenerates_identically_from_a_saved_session(client):
    default = client.get("/api/presets").json()["default_state"]
    state = copy.deepcopy(default)
    state["config"]["center"] = "03h32m28s -27d48m30s"
    sid = client.post(
        "/api/models/demos", json={"center_ra_deg": 150.0, "center_dec_deg": -30.0}
    ).json()["session_id"]
    gen = client.post(
        "/api/models/background",
        json={
            "session_id": sid,
            "pb_fraction": 0.5,
            "density_per_deg2": 3000,
            "seed": 3,
            "extended_agn": True,
            "config": state["config"],
            "beam_model": "physical",
        },
    )
    assert gen.status_code == 200, gen.text
    summary = gen.json()["summary"]
    recipe = gen.json()["model"]["background_recipe"]
    assert recipe["seed"] == 3 and recipe["pb_fraction"] == 0.5
    # The summary reports the centre the catalogue was generated around.
    assert summary["center_ra_deg"] == pytest.approx(53.116667, abs=1e-5)
    assert summary["center_dec_deg"] == pytest.approx(-27.808333, abs=1e-5)
    assert recipe["center_ra_deg"] == summary["center_ra_deg"]
    original = client.get(
        "/api/models/synthetic_background/catalogue", params={"session_id": sid}
    ).json()

    # Save the recipe in a session file, read it back, regenerate in a fresh server session.
    out = client.post(
        "/api/session/export",
        json={
            "state": state,
            "ui": {},
            "sky_models": [{"origin": "background", "enabled": True, "recipe": recipe}],
        },
    ).json()["json"]
    saved = client.post("/api/session/import", json={"raw_json": out}).json()["sky_models"][0]
    regen = client.post("/api/models/background", json={"session_id": None, **saved["recipe"]})
    assert regen.status_code == 200, regen.text
    sid2 = regen.json()["session_id"]
    assert sid2 != sid
    assert regen.json()["model"]["background_recipe"] == recipe
    again = client.get(
        "/api/models/synthetic_background/catalogue", params={"session_id": sid2}
    ).json()
    assert len(again) == len(original) > 0
    assert again == original


def _nested(depth: int) -> str:
    """JSON text, because Python 3.11 cannot write such deep objects itself."""
    return '{"k": ' * depth + "1" + "}" * depth


@pytest.mark.parametrize("depth", [500, 5000])
def test_deeply_nested_session_parts_are_422(client, depth):
    envelope = (
        '{"format": "skasim-planner-session", "format_version": 2, "state": {"title": "x"}, '
        f'"ui": {_nested(depth)}, "sky_models": []}}'
    )
    imp = client.post("/api/session/import", json={"raw_json": envelope})
    assert imp.status_code == 422
    assert "deeply" in imp.json()["detail"]
    body = f'{{"state": {{"title": "x"}}, "ui": {_nested(depth)}}}'
    headers = {"content-type": "application/json"}
    exp = client.post("/api/session/export", content=body, headers=headers)
    # Python 3.11 cannot read 5000 levels at all, and FastAPI answers 400 then.
    assert exp.status_code in (400, 422)
