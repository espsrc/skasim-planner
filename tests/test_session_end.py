"""Requests that name an ended session, or models it no longer has, must fail visibly (audit H4)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from skasim_planner import cli
from skasim_planner.api import create_app
from skasim_planner.api.session import SessionGoneError, SessionStore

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
