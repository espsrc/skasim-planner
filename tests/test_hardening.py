"""Regression tests for the 2026-12 robustness audit (imports, hostile input, uploads, IDs)."""

import copy
import json
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient
from test_api import _default_payload

from skasim_planner.api import create_app
from skasim_planner.skasim_adapter import ImgConfig

PUBLIC_MODULES = [
    "skasim_planner",
    "skasim_planner.skasim_adapter",
    "skasim_planner.cli",
    "skasim_planner.models",
    "skasim_planner.estimate",
    "skasim_planner.api.app",
    "skasim_planner.export",
]


@pytest.fixture
def client():
    with TestClient(create_app(allow_local_paths=False)) as client:
        yield client


@pytest.mark.parametrize("module", PUBLIC_MODULES)
def test_module_imports_in_fresh_interpreter(module):
    proc = subprocess.run(
        [sys.executable, "-c", f"import {module}"], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr[-800:]


def test_resolve_run_importable_first():
    proc = subprocess.run(
        [sys.executable, "-c", "from skasim_planner import resolve_run"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr[-800:]


def test_cli_validate_in_fresh_interpreter(tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(
        '{"telescope": "SKA-MID-AAstar", "telescope_version": "ska-ost-array-config-2.3.1",'
        ' "center": "10h00m00s -30d00m00s",'
        ' "observation": {"frequency_mhz": 1355, "bandwidth_mhz": 810, "n_channels": 64,'
        ' "observation_time_s": 14400},'
        ' "imaging": [{"tag": "cont", "imager": "wsclean", "spectral_mode": "continuum",'
        ' "fov_deg": 0.7, "pixels": 4096, "robust": 0.0, "clean_iterations": 1000}]}'
    )
    proc = subprocess.run(
        [sys.executable, "-m", "skasim_planner.cli", "validate", str(cfg), "--json"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout[-400:] + proc.stderr[-400:]


DEEP = "[" * 100000 + "]" * 100000


@pytest.mark.parametrize("path", ["/api/config/import", "/api/session/import"])
def test_deeply_nested_json_is_422(client, path):
    r = client.post(path, json={"raw_json": DEEP})
    assert r.status_code == 422
    assert "deeply" in r.json()["detail"]


@pytest.mark.parametrize("path", ["/api/config/import", "/api/session/import"])
def test_oversized_raw_json_is_422(client, path):
    r = client.post(path, json={"raw_json": " " * (16 * 1024 * 1024 + 1)})
    assert r.status_code == 422


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_robust_must_be_finite(bad):
    with pytest.raises(ValueError):
        ImgConfig(robust=bad)
    assert ImgConfig(robust=-0.5).robust == -0.5


@pytest.mark.parametrize(
    "path,body",
    [
        ("/api/models/demos", {"center_dec_deg": 0}),
        ("/api/models/background", {"center_dec_deg": -30, "frequency_mhz": 1400}),
        ("/api/models/x/move", {"session_id": "s", "target_dec_deg": 1}),
    ],
)
@pytest.mark.parametrize("ra", [-1.0, 360.0, 1e300])
def test_center_ra_bounded(client, path, body, ra):
    r = client.post(path, json={**body, "center_ra_deg": ra})
    assert r.status_code == 422


def test_content_length_rejected_before_body_read():
    with TestClient(create_app(max_upload_bytes=100)) as client:
        r = client.post("/api/models", content=b"x", headers={"Content-Length": str(5_000_000)})
        assert r.status_code == 413
        r = client.post(
            "/api/models/upload-dir", content=b"x", headers={"Content-Length": str(5_000_000)}
        )
        assert r.status_code == 413


def test_client_chosen_session_id_not_adopted(client):
    raw = b"ra,dec,I\n150,-30,1\n"
    r = client.post(
        "/api/models", files={"file": ("sky.csv", raw)}, data={"session_id": "attacker-chosen"}
    )
    assert r.status_code == 410
    listed = client.get("/api/models", params={"session_id": "attacker-chosen"})
    assert listed.json()["models"] == []
    # A server-issued ID works, and keeps working.
    sid = client.post("/api/models", files={"file": ("sky.csv", raw)}).json()["session_id"]
    r2 = client.post("/api/models", files={"file": ("sky.csv", raw)}, data={"session_id": sid})
    assert r2.json()["session_id"] == sid


def test_default_payload_still_valid(client):
    assert copy.deepcopy(_default_payload(client))["config"]


def test_page_is_revalidated_after_an_upgrade():
    """Only the hashed files under /assets may be reused without asking the server again."""
    with TestClient(create_app()) as client:
        for path in ("/", "/some/client/route", "/skasim-logo.png"):
            res = client.get(path)
            assert res.status_code == 200
            assert res.headers["cache-control"] == "no-cache"


def test_routes_see_that_the_browser_dropped_the_request():
    """The upload-limit middleware used to hide it, so replaced previews were all computed."""
    import asyncio

    app = create_app()
    with TestClient(app) as client:
        state = client.get("/api/presets").json()["default_state"]
    body = json.dumps({"config": state["config"], "active_tag": "cont", "size": 64}).encode()
    messages = [{"type": "http.request", "body": body, "more_body": False}]
    sent = []

    async def receive():
        return messages.pop() if messages else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/preview",
        "raw_path": b"/api/preview",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"host", b"127.0.0.1")],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 80),
        "root_path": "",
    }
    asyncio.run(app(scope, receive, send))
    assert sent[0]["status"] == 499


def test_dropped_preview_stops_and_others_go_on():
    """A preview the browser replaced must not keep the processor busy."""
    import asyncio
    import threading

    from skasim_planner.api.routes import _run_while_connected
    from skasim_planner.cancel import check_cancelled

    class Request:
        def __init__(self, gone):
            self.gone = gone

        async def is_disconnected(self):
            return self.gone

    steps = []

    def work(name, limit):
        while len([s for s in steps if s == name]) < limit:
            check_cancelled()
            steps.append(name)
            threading.Event().wait(0.02)
        return name

    async def both():
        return await asyncio.gather(
            _run_while_connected(Request(True), work, "dropped", 500),
            _run_while_connected(Request(False), work, "kept", 20),
        )

    dropped, kept = asyncio.run(both())
    assert dropped.status_code == 499 and steps.count("dropped") < 100
    assert kept == "kept" and steps.count("kept") == 20
    check_cancelled()  # nothing is left behind for later work
