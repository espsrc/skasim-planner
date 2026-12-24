"""Requests that name an ended session, or models it no longer has, must fail visibly (audit H4)."""

import json

import numpy as np
import pytest
from astropy.io import fits
from fastapi.testclient import TestClient

from skasim_planner import cli
from skasim_planner.api import create_app
from skasim_planner.api.session import SessionGoneError, SessionStore
from skasim_planner.models.loaders import CatalogSource

CSV = b"ra,dec,I\n150,-30,1\n"


@pytest.fixture
def client():
    with TestClient(create_app(session_ttl_seconds=600.0)) as c:
        c.store = c.app.state.session_store
        yield c


def end_session(client, sid):
    client.store._sessions[sid].last_access -= client.store.ttl_seconds + 1


def plan(client, sid, model_ids=None):
    config = client.get("/api/presets").json()["default_state"]["config"]
    return {"config": config, "session_id": sid, "model_ids": model_ids}


COMPUTE = ["resolve", "estimate", "psf", "uv", "preview", "preview/fits", "solve-time"]
EXPORTS = ["config/export", "config/bundle", "export/summary", "wsclean-commands"]


@pytest.mark.parametrize("endpoint", COMPUTE + EXPORTS)
def test_results_and_exports_are_refused_after_the_session_ended(client, endpoint):
    sid = client.post("/api/models/demos", json={}).json()["session_id"]
    end_session(client, sid)
    for names in (None, ["demo_frii", "demo_hi"]):
        body = {**plan(client, sid, names), "target_rms_jy": 1e-4, "size": 64}
        response = client.post(f"/api/{endpoint}", json=body)
        assert response.status_code == 410, response.text[:200]
        assert response.json()["code"] == "session_gone"
        assert "session has ended" in response.json()["detail"]


def test_plan_without_models_needs_no_session(client):
    for sid in (None, "ended"):
        assert client.post("/api/estimate", json=plan(client, sid, [])).status_code == 200


def test_a_missing_model_is_named(client):
    sid = client.post("/api/models/demos", json={}).json()["session_id"]
    assert client.delete("/api/models/demo_hi", params={"session_id": sid}).status_code == 200
    response = client.post("/api/estimate", json=plan(client, sid, ["demo_frii", "demo_hi"]))
    assert response.status_code == 410
    assert response.json()["missing_models"] == ["demo_hi"]
    assert "demo_hi" in response.json()["detail"]
    # A model that is only switched off is not missing.
    off = {"session_id": sid, "enabled": False}
    assert client.patch("/api/models/demo_frii", json=off).status_code == 200
    assert client.post("/api/estimate", json=plan(client, sid, ["demo_frii"])).status_code == 200


def test_changes_to_an_ended_session_are_refused(client):
    sid = client.post("/api/models/demos", json={}).json()["session_id"]
    end_session(client, sid)
    where = {"center_ra_deg": 150, "center_dec_deg": -30}
    session = {"session_id": sid}
    source = {"sources": [{"flux_jy": 1}], **where}
    move = {"target_ra_deg": 10, "target_dec_deg": -30}
    background = {"pb_fwhm_deg": 1, "frequency_mhz": 1400, "seed": 1, **where}
    responses = [
        client.post("/api/models", files={"file": ("sky.csv", CSV)}, data=session),
        client.post("/api/models/demos", json={**session, **where}),
        client.post("/api/models/builder", json={**session, **source}),
        client.post("/api/models/background", json={**session, **background}),
        client.patch("/api/models/demo_hi", json={**session, "enabled": False}),
        client.post("/api/models/demo_hi/move", json={**session, **move}),
        client.post("/api/models/demo_hi/move", json={**session, "restore": True}),
        client.delete("/api/models/demo_hi", params=session),
    ]
    assert [r.status_code for r in responses] == [410] * len(responses)
    assert client.store._sessions == {}  # no empty session was left in its place


def test_sessions_without_expiry_share_a_limited_space(tmp_path):
    store = SessionStore(
        base_dir=tmp_path, ttl_seconds=None, max_upload_bytes=100, max_session_bytes=100
    )
    csv = CSV.ljust(80, b"\n")
    ids = [store.add_uploaded_file(None, filename="a.csv", content=csv)[0] for _ in range(2)]
    for sid in ids:
        store._sessions[sid].last_access -= 1e9
    assert store.cleanup_expired() == 0 and all(store.get(sid) for sid in ids)
    store.get(ids[0])  # used last
    third, _ = store.add_uploaded_file(None, filename="a.csv", content=csv)
    assert store.get(third) and store.get(ids[0]) and store.get(ids[1]) is None
    with pytest.raises(SessionGoneError):
        store.selected_entries(ids[1], None)


@pytest.mark.parametrize(
    "args,expected",
    [
        ([], None),
        (["--host", "0.0.0.0"], 3600.0),
        (["--host", "0.0.0.0", "--session-ttl", "0"], None),
        (["--session-ttl", "60"], 60.0),
    ],
)
def test_default_session_lifetime(monkeypatch, args, expected):
    seen = {}
    monkeypatch.setattr("skasim_planner.api.create_app", lambda **kw: seen.update(kw))
    monkeypatch.setattr("uvicorn.Server.run", lambda self, sockets: setattr(self, "started", True))
    assert cli.main(["serve", "--no-browser", *args]) == 0
    assert seen["session_ttl_seconds"] == expected


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "soon"])
def test_invalid_session_lifetime(value, capsys):
    with pytest.raises(SystemExit):
        cli.main(["serve", "--session-ttl", value])
    assert "--session-ttl" in capsys.readouterr().err
    assert np.isfinite(cli._seconds("0.5"))


@pytest.fixture
def local(tmp_path):
    with TestClient(
        create_app(allow_local_paths=True),
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 50000),
    ) as c:
        c.store = c.app.state.session_store
        yield c


def import_config(client, folder, sid, **fields):
    config = {"telescope": "SKA-MID-AAstar", **fields}
    path = folder / "run.json"
    path.write_text(json.dumps(config))
    return client.post("/api/config/import", json={"config_path": str(path), "session_id": sid})


@pytest.mark.parametrize(
    "fields,message",
    [
        ({"telescope": "SKA-MID-AAstra"}, "Unknown telescope 'SKA-MID-AAstra'."),
        ({"telescope": "VLA", "telescope_version": "z"}, "Unsupported telescope_version 'z'"),
        ({"observation": {"n_channels": 0}}, "observation.n_channels: "),
    ],
)
def test_refused_import_keeps_the_sky_models(local, tmp_path, fields, message):
    sid = local.post("/api/models/demos", json={}).json()["session_id"]
    response = import_config(local, tmp_path, sid, **fields)
    assert response.status_code == 422 and message in response.json()["detail"]
    listed = local.get("/api/models", params={"session_id": sid}).json()["models"]
    assert len(listed) == 3


def test_import_replaces_the_session(local, tmp_path):
    (tmp_path / "sky.csv").write_bytes(CSV)
    old = local.post("/api/models/demos", json={}).json()["session_id"]
    models = [{"type": "component_sky_model", "path": "sky.csv"}]
    body = import_config(local, tmp_path, old, models=models).json()
    assert body["session_id"] != old and list(local.store._sessions) == [body["session_id"]]
    assert len(body["models"]) == 1 and body["models_not_loaded"] == []
    assert "models" not in body["config"]


@pytest.mark.parametrize(
    "entry,name,reason",
    [
        ({"path": "gone.json"}, "gone.json", "not found on the server"),
        ({"path": "sky.csv", "flux_scale": 2.0}, "sky.csv", "flux_scale"),
        ({"catalog": "GLEAM"}, "catalogue GLEAM", "built-in catalogues"),
        ({"path": "broken.json"}, "broken.json", "broken.json is not valid JSON"),
    ],
)
def test_import_names_the_files_it_could_not_load(local, tmp_path, entry, name, reason):
    (tmp_path / "sky.csv").write_bytes(CSV)
    (tmp_path / "broken.json").write_bytes(b"[{")
    data = np.zeros((8, 8), "f4")
    data[4, 4] = 1
    header = fits.Header({"CTYPE1": "RA---SIN", "CTYPE2": "DEC--SIN", "CRVAL1": 150.0})
    header.update({"CRVAL2": -30.0, "CDELT1": -1e-3, "CDELT2": 1e-3, "BUNIT": "Jy/pixel"})
    fits.PrimaryHDU(data, header).writeto(tmp_path / "good.fits")
    good = {"type": "static_stokes_maps", "stokes_i": "good.fits"}
    models = [good, {"type": "component_sky_model", **entry}]
    body = import_config(local, tmp_path, None, models=models).json()
    (problem,) = body["models_not_loaded"]
    assert problem["name"] == name and reason in problem["reason"]
    # All or nothing: the config still lists every file, so exporting it changes nothing.
    assert body["models"] == [] and len(body["config"]["models"]) == 2
    assert local.store.list_models(body["session_id"]) == []


def test_import_on_a_shared_server_says_it_reads_no_paths(client):
    raw = json.dumps({"models": [{"type": "component_sky_model", "path": "sky.csv"}]})
    body = client.post("/api/config/import", json={"raw_json": raw}).json()
    assert body["models_not_loaded"][0]["name"] == "sky.csv"
    assert body["config"]["models"]


@pytest.mark.parametrize("name", ["my sky.csv", "my sky.txt", "my sky.json"])
def test_uploaded_catalogue_keeps_its_name(client, name):
    raw = CSV
    if name.endswith("json"):
        source = dict.fromkeys(CatalogSource.model_fields, 0.0)
        raw = json.dumps([{**source, "ra": 150.0, "dec": -30.0, "I": 1.0}]).encode()
    body = client.post("/api/models", files={"file": (name, raw)}).json()
    assert body["model"]["name"] == name


def test_max_sessions_option(monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr("skasim_planner.api.create_app", lambda **kw: seen.update(kw))
    monkeypatch.setattr("uvicorn.Server.run", lambda self, sockets: setattr(self, "started", True))
    assert cli.main(["serve", "--no-browser", "--max-sessions", "200"]) == 0
    assert seen["max_sessions"] == 200
    with pytest.raises(SystemExit):
        cli.main(["serve", "--max-sessions", "0"])
    assert "--max-sessions" in capsys.readouterr().err
