"""Checks against SKASim's own code, so that the planner follows SKASim instead of a copy of it.

They run when a checkout is available: ``SKASIM_SRC=/path/to/skasim/src``, or ``../skasim/src`` next
to this repository. Only SKASim's light modules are imported; Karabo and OSKAR are not needed.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from skasim_planner.api import create_app

REPO = Path(__file__).resolve().parents[1]


def _skasim_src() -> Path | None:
    for candidate in (os.environ.get("SKASIM_SRC"), REPO.parent / "skasim" / "src"):
        if candidate and (Path(candidate) / "skasim" / "config.py").is_file():
            return Path(candidate)
    return None


@pytest.fixture
def skasim(tmp_path):
    """Run Python code with SKASim importable; returns what the code prints, read as JSON."""
    src = _skasim_src()
    if src is None:
        pytest.skip("no SKASim checkout (set SKASIM_SRC=/path/to/skasim/src)")
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    # SKASim uses these two for logging and for reading Karabo's sky models only.
    (stubs / "loguru.py").write_text("import logging\nlogger = logging.getLogger('loguru')\n")
    (stubs / "xarray.py").write_text("class DataArray: ...\n")

    def run(code: str, cwd: Path, data: object = None):
        path = os.pathsep.join([str(src), str(stubs)])
        proc = subprocess.run(
            [sys.executable, "-c", "import json, sys\ndata = json.load(sys.stdin)\n" + code],
            input=json.dumps(data),
            capture_output=True,
            text=True,
            cwd=cwd,
            env={**os.environ, "PYTHONPATH": path},
        )
        assert proc.returncode == 0, proc.stderr[-1500:]
        return json.loads(proc.stdout)

    return run


@pytest.fixture
def local():
    app = create_app(allow_local_paths=True)
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        yield client


def plan(telescope: str, sefd_file: str, frequency_mhz: float = 1400.0) -> dict:
    return {
        "telescope": telescope,
        "center": "10h00m00s -30d00m00s",
        "observation": {
            "frequency_mhz": frequency_mhz,
            "bandwidth_mhz": 100.0,
            "n_channels": 4,
            "observation_time_s": 3600.0,
        },
        "imaging": [{"tag": "cont", "imager": "wsclean", "fov_deg": 0.5, "pixels": 1024}],
        "noise_injection": {"enabled": True, "sefd_file": sefd_file},
    }


def unpack_bundle(client: TestClient, folder: Path, config: dict, **request) -> Path:
    response = client.post("/api/config/bundle", json={"config": config, **request})
    assert response.status_code == 200, response.text
    zipfile.ZipFile(io.BytesIO(response.content)).extractall(folder)
    return folder / "skasim-plan"


LOAD_BUNDLE = """
from skasim.config import SimConfig
from skasim.noise import load_sefd_file
config = SimConfig.model_validate_json(open("skasim-plan.json").read())
table = load_sefd_file(config.noise_injection.sefd_file)
print(json.dumps([len(config.models), [a["sefd_jy"] for a in table]]))
"""

SKASIM_TABLES = [
    ("SKA-MID-AAstar", "data/sefd/ska-mid-aastar-band2-sefd.json", 1400.0),
    ("SKA-LOW-AAstar", "data/sefd/ska-low-aastar-200mhz-300mhzbw-sefd.json", 200.0),
    ("MeerKAT", "data/sefd/meerkat-sefd-Lband.json", 1400.0),
    ("VLA", "data/sefd/vla-sefd-Lband.json", 1500.0),
    ("e-MERLIN", "data/sefd/emerlin-sefd.json", 1500.0),
]


@pytest.mark.parametrize("telescope,table,freq", SKASIM_TABLES)
def test_bundle_loads_in_its_own_folder(local, skasim, tmp_path, telescope, table, freq):
    """The documented way to run a bundle: cd into it, then skasim --config skasim-plan.json."""
    session = local.post("/api/models/demos", json={}).json()["session_id"]
    folder = unpack_bundle(local, tmp_path, plan(telescope, table, freq), session_id=session)
    n_models, sefds = skasim(LOAD_BUNDLE, folder)
    assert n_models == 3
    original = json.loads((_skasim_src().parent / table).read_text())["antennas"]
    assert sefds == [a["sefd_jy"] for a in original]
    assert json.loads((folder / table).read_text())["antennas"] == original


@pytest.mark.parametrize(
    "telescope,freq,name",
    [
        ("SKA-MID-AA2", 1400.0, "ska-mid-aa2-band2-sefd.json"),
        ("SKA-LOW-AA2", 200.0, "ska-low-aa2-bandLOW-sefd.json"),
    ],
)
def test_bundle_contains_the_table_the_planner_makes(
    local, skasim, tmp_path, telescope, freq, name
):
    config = plan(telescope, name, freq)
    session = local.post("/api/models/demos", json={}).json()["session_id"]
    folder = unpack_bundle(local, tmp_path, config, session_id=session)
    _, sefds = skasim(LOAD_BUNDLE, folder)
    result = local.post("/api/resolve", json={"config": config}).json()
    assert len(sefds) == result["active_stations"]
    codes = {c["code"]: c["severity"] for c in result["checks"]}
    assert codes.get("generated_sefd_file") == "info" and "missing_sefd_file" not in codes


def test_bundle_contains_a_custom_table(local, skasim, tmp_path):
    rows = [{"name": f"m{i}", "sefd_jy": 1000.0 + i} for i in range(64)]
    table = tmp_path / "my table.json"
    table.write_text(json.dumps({"antennas": rows}))
    config = plan("MeerKAT", str(table))
    session = local.post("/api/models/demos", json={}).json()["session_id"]
    listed = local.post("/api/config/export", json={"config": config, "session_id": session}).json()
    entry = next(f for f in listed["files"] if f["source"] == "sefd")
    assert entry["path"] == "data/sefd/my table.json" and entry["bytes"] == table.stat().st_size
    folder = unpack_bundle(local, tmp_path, config, session_id=session)
    assert skasim(LOAD_BUNDLE, folder)[1] == [row["sefd_jy"] for row in rows]


@pytest.mark.parametrize("trusted", [True, False])
def test_a_table_that_cannot_be_read_is_reported(local, tmp_path, trusted):
    config = plan("SKA-MID-AAstar", str(tmp_path / "gone.json"))
    with TestClient(create_app()) as shared:
        client = local if trusted else shared
        checks = client.post("/api/resolve", json={"config": config}).json()["checks"]
        listed = client.post("/api/config/export", json={"config": config}).json()
    found = {c["code"]: c for c in checks}["missing_sefd_file" if trusted else "sefd_file_not_read"]
    assert found["severity"] == ("error" if trusted else "warning")
    assert "gone.json" in found["message"] and "planner's own table" in found["message"]
    assert listed["external_files"] == [str(tmp_path / "gone.json")]
