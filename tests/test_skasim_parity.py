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
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from fastapi.testclient import TestClient

from skasim_planner.api import create_app
from skasim_planner.registry import list_telescopes
from skasim_planner.skasim_adapter import resolve_run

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
    # The demo HI cube only fits plans around 1393 MHz: SKASim would stop on it elsewhere.
    assert n_models == (3 if freq == 1400.0 else 2)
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


# --- sky-model files: whatever the planner loads, SKASim must be able to read from the bundle


def _image(shape=(64, 64), bunit="Jy/pixel", *, axes=(), hdu=fits.PrimaryHDU, **cards) -> bytes:
    """A 1 Jy source in the middle of a FITS image; ``axes`` adds axes of length 1 or more."""
    data = np.zeros(shape, "f4")
    data[..., 30:34, 30:34] = 1 / 16
    header = fits.Header()
    celestial = [("RA---SIN", 150.0, -1e-3, "deg"), ("DEC--SIN", -30.0, 1e-3, "deg")]
    for i, (ctype, value, step, unit) in enumerate([*celestial, *axes], 1):
        header[f"CTYPE{i}"], header[f"CRVAL{i}"], header[f"CDELT{i}"] = ctype, value, step
        header[f"CRPIX{i}"], header[f"CUNIT{i}"] = (32.5 if i < 3 else 1.0), unit
    if bunit:
        header["BUNIT"] = bunit
    header.update(cards)
    image = hdu(data, header)
    hdus = [image] if hdu is fits.PrimaryHDU else [fits.PrimaryHDU(), image]
    buffer = io.BytesIO()
    fits.HDUList(hdus).writeto(buffer)
    return buffer.getvalue()


FREQ, STOKES = ("FREQ", 1.4e9, 1e8, "Hz"), ("STOKES", 1.0, 1.0, "")
CUBE_AXIS = ("FREQ", 1.39e9, 5e6, "Hz")
BEAM = {"BMAJ": 5e-3, "BMIN": 4e-3, "BPA": 0.0}
BEAM_PIXELS = np.pi * 5 * 4 / (4 * np.log(2))

LOSSLESS = partial(fits.CompImageHDU, compression_type="GZIP_2", quantize_level=0)

IMAGES = {
    "plain": (_image(), 1.0, False),
    "Jy/beam": (_image(bunit="Jy/beam", **BEAM), 1 / BEAM_PIXELS, True),
    "mJy/beam": (_image(bunit="mJy/beam", **BEAM), 1e-3 / BEAM_PIXELS, True),
    "beam-1": (_image(bunit="Jy beam-1", **BEAM), 1 / BEAM_PIXELS, True),
    "uJy/pixel": (_image(bunit="uJy/pixel"), 1e-6, True),
    "4-D image": (_image((1, 1, 64, 64), axes=(FREQ, STOKES)), 1.0, True),
    "3-D image": (_image((1, 64, 64), axes=(FREQ,)), 1.0, True),
    "extension": (_image(hdu=fits.ImageHDU), 1.0, True),
    "compressed": (_image(hdu=LOSSLESS), 1.0, True),
    "cube": (_image((5, 64, 64), axes=(CUBE_AXIS,)), 5.0, False),
    "cube, Jy/beam": (
        _image((5, 64, 64), "Jy/beam", axes=(CUBE_AXIS,), **BEAM),
        5 / BEAM_PIXELS,
        True,
    ),
    "cube, extension": (_image((5, 64, 64), axes=(CUBE_AXIS,), hdu=fits.ImageHDU), 5.0, True),
}

VALIDATE_IMAGES = """
import numpy as np
from astropy.io import fits
from skasim.config import SimConfig
from skasim.loaders.image_models import fits_io
config = SimConfig.model_validate_json(open("skasim-plan.json").read())
(entry,) = config.models
if entry.type == "spectral_cube":
    fits_io.validate_spectral_cube(entry, config.observation, config.imaging[0])
    path = entry.cube
elif entry.type == "continuum_i_alpha":
    fits_io.validate_continuum_i_alpha(entry)
    path = entry.stokes_i
else:
    fits_io.validate_static_stokes_maps(entry, config.observation, config.imaging[0])
    path = entry.stokes_i
print(json.dumps([path, float(np.sum(fits.getdata(path)))]))
"""


def _image_plan() -> dict:
    return plan("SKA-MID-AAstar", "data/sefd/ska-mid-aastar-band2-sefd.json")


@pytest.mark.parametrize("way", ["upload", "server path", "moved"])
@pytest.mark.parametrize("case", IMAGES)
def test_skasim_reads_every_image_of_a_bundle(local, skasim, tmp_path, case, way):
    raw, flux, converted = IMAGES[case]
    if way == "server path":
        (tmp_path / "map.fits").write_bytes(raw)
        body = local.post("/api/models/local", json={"path": str(tmp_path / "map.fits")}).json()
    else:
        body = local.post("/api/models", files={"file": ("map.fits", raw)}).json()
    session = body["session_id"]
    codes = [c["code"] for c in body["model"]["checks"]]
    assert ("image_converted" in codes) == converted and "image_bunit" not in codes
    if way == "moved":
        move = {"session_id": session, "target_ra_deg": 151.0, "target_dec_deg": -31.0}
        mid = body["model"]["model_id"]
        assert local.post(f"/api/models/{mid}/move", json=move).status_code == 200
    folder = unpack_bundle(local, tmp_path, _image_plan(), session_id=session)
    path, total = skasim(VALIDATE_IMAGES, folder)
    assert total == pytest.approx(flux, rel=1e-5)
    if way == "server path" and not converted:
        assert path == str(tmp_path / "map.fits")
    else:
        assert path == ("models/map_moved.fits" if way == "moved" else "models/map.fits")


@pytest.mark.parametrize("which", ["image", "alpha", "both"])
def test_skasim_reads_a_converted_image_and_alpha(local, skasim, tmp_path, which):
    odd = {"axes": (FREQ,)}
    image = _image((1, 64, 64), **odd) if which != "alpha" else _image()
    alpha = _image((1, 64, 64), "", **odd) if which != "image" else _image(bunit="")
    first = local.post("/api/models", files={"file": ("map.fits", image)}).json()
    session = {"session_id": first["session_id"]}
    second = local.post("/api/models", files={"file": ("map_alpha.fits", alpha)}, data=session)
    assert second.json()["model"]["has_alpha"], second.text
    folder = unpack_bundle(local, tmp_path, _image_plan(), **session)
    assert skasim(VALIDATE_IMAGES, folder)[1] == pytest.approx(1.0)


@pytest.mark.parametrize("unit,reason", [("Jy/beam", "BMAJ"), ("K", "is in K"), ("MJy/sr", "MJy")])
def test_image_without_a_known_flux_scale_is_refused(local, unit, reason):
    response = local.post("/api/models", files={"file": ("map.fits", _image(bunit=unit))})
    assert response.status_code == 400
    assert reason in response.json()["detail"] and "map.fits" in response.json()["detail"]


def test_config_naming_a_file_skasim_cannot_read_is_an_error(tmp_path):
    (tmp_path / "map.fits").write_bytes(IMAGES["4-D image"][0])
    config = {**_image_plan(), "models": [{"type": "static_stokes_maps", "stokes_i": "map.fits"}]}
    checks = {c.code: c for c in resolve_run(config, base_dir=tmp_path).checks}
    assert checks["skasim_cannot_read"].severity.value == "error"
    assert "map.fits" in checks["skasim_cannot_read"].message


_LAST_FLAGS = """
from pathlib import Path
import astropy.units as u
from skasim.config import SimConfig
from skasim.imaging import build_wsclean_argv
out = []
for config in data:
    img = SimConfig.model_validate(config).imaging[0]
    argv = build_wsclean_argv(img, Path("x.ms"), 0.5 * u.deg, "p", 8)
    last = {}
    for token in argv[1:-1]:
        if token[0] == "-" and token[1:2].isalpha():
            flag = last[token] = []
        else:
            flag.append(token)
    out.append(last)
print(json.dumps(out))
"""


@pytest.mark.parametrize("extra", ["", "-weight natural", "-weight briggs 1"])
@pytest.mark.parametrize("fields", [{}, {"robust": -0.5, "clean_iterations": 900, "mgain": 0.6}])
@pytest.mark.parametrize(
    ("command", "uv_flags"),
    [
        ("-weight natural", "-taper-gaussian 6asec"),
        ("-weight briggs 2 -niter 7 -channels-out 3", "-minuv-l 100"),
        ("-mgain 0.3 -auto-threshold 4 -auto-mask 6 -padding 1.8 -j 3", ""),
    ],
)
def test_flags_in_wsclean_command(skasim, local, tmp_path, command, uv_flags, fields, extra):
    """WSClean gets the same settings from the user's config and from the planner's export."""
    config = plan("SKA-MID-AAstar", "data/sefd/ska-mid-aastar.json")
    del config["noise_injection"]
    config["imaging"] = [
        {"tag": "cont", "imager": "wsclean", "fov_deg": 0.5, "pixels": 512}
        | {"wsclean_command": f"wsclean {command} {uv_flags}"}
        | fields
    ]
    page = local.post("/api/config/import", json={"raw_json": json.dumps(config)}).json()
    flags = {"cont": f"{page['extra_flags']['cont']} {extra}".strip()}
    exported = local.post(
        "/api/config/export", json={"config": page["config"], "extra_flags": flags}
    ).json()
    original, ours = skasim(_LAST_FLAGS, tmp_path, [config, exported["parsed"]])
    if extra == "-weight briggs 1":
        original["-weight"] = ["briggs", "1.0"]
    assert ours == original

    # The estimates use the weighting of that command.
    robust = float(original["-weight"][1])
    config["imaging"][0] |= {"wsclean_command": f"wsclean {uv_flags}", "robust": robust}
    if "-padding" in original:
        config["imaging"][0]["padding"] = float(original["-padding"][0])
    body = {"config": page["config"], "extra_flags": flags}
    shown, plain = (
        local.post("/api/estimate", json=b).json()["kpis"]["weighting_factor"]["value"]
        for b in (body, {"config": config})
    )
    assert shown == pytest.approx(plain, rel=1e-9)


def test_diameters(skasim, tmp_path):
    """The simulated field and the default FoV follow SKASim's own diameters, right or wrong."""
    arrays = {arr.name: arr.skasim_diameter_m for arr in list_telescopes()}
    code = """
from skasim.utils import get_diameter
print(json.dumps({name: get_diameter(name).value for name in data}))
"""
    assert skasim(code, tmp_path, sorted(arrays)) == arrays
