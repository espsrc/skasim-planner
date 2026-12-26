"""Registry, noise, and imaging regressions through the backend entry points."""

import json
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from skasim_planner.api import create_app
from skasim_planner.cli import main
from skasim_planner.estimate import estimate_observation
from skasim_planner.estimate.primary_beam import station_beams_for_array
from skasim_planner.estimate.uv import compute_uv_samples
from skasim_planner.estimate.weighting import compute_weights, visibility_natural_weights
from skasim_planner.provenance import Provenance
from skasim_planner.registry import (
    STATION_SUBSETS,
    StationSubset,
    _arrays,
    array_configurations,
    emerlin_out_of_band_sefd_note,
    get_array,
    resolve_station_subset,
    station_index,
    station_sefds,
)
from skasim_planner.skasim_adapter import export_skasim_config, resolve_run


@pytest.fixture
def client():
    with TestClient(create_app(allow_local_paths=False)) as client:
        yield client


@pytest.fixture
def layout_env(monkeypatch):
    for key in ("SKASIM_TM_DIR", "SKASIM_KARABO_ROOT"):
        monkeypatch.delenv(key, raising=False)
    _arrays.cache_clear()
    yield monkeypatch
    _arrays.cache_clear()


def config(name, **options):
    return {
        "telescope": name,
        "center": "180 35",
        "observation": {
            "frequency_mhz": 1400,
            "observation_time_s": 160,
            "bandwidth_mhz": 8,
            "n_channels": 4,
        },
        "imaging": [{"tag": "cont", "pixels": 256, "cell_size_arcsec": 0.1}],
        **options,
    }


def write_layout(path, count):
    # Reuse actual Karabo coordinates for the temporary discovery fixture.
    ref = get_array("VLA:a")
    path.mkdir(parents=True)
    (path / "position.txt").write_text(f"{ref.lon_deg} {ref.lat_deg}\n")
    xyz = np.column_stack((ref.e, ref.n, ref.u))[:count]
    np.savetxt(path / "layout.txt", xyz)
    return xyz


@pytest.mark.parametrize(
    "name,primary",
    [
        ("LOFAR", "dutch"),
        ("VLA", "a"),
        ("ATCA", "6a"),
        ("ALMA", "cycle11.1"),
        ("CARMA", "a"),
        ("SMA", "compact"),
    ],
)
def test_version_resolution(name, primary):
    arr = get_array(name.lower())
    assert arr.key == f"{name}:{primary}"
    assert arr is get_array(arr.key.upper()) is get_array(name, primary.upper())
    with pytest.raises(ValueError, match="Unsupported telescope_version.*Accepted versions"):
        get_array(name, "absent")
    exported = json.loads(export_skasim_config(config(name.lower())))
    # Karabo has a single LOFAR layout and refuses a version.
    written = None if name == "LOFAR" else primary
    assert (exported["telescope"], exported.get("telescope_version")) == (name, written)


@pytest.mark.parametrize("name", ["MeerKAT", "SKA1MID", "SKA1LOW", "e-MERLIN"])
def test_unversioned(name):
    with pytest.raises(ValueError, match="telescope_version is not supported"):
        get_array(name, "a")
    assert "telescope_version" not in json.loads(export_skasim_config(config(name)))


def test_vla_versions_and_psf_cache(client):
    baselines, beams = [], []
    for version in "abcd":
        resp = client.post(
            "/api/estimate", json={"config": config("VLA", telescope_version=version)}
        )
        assert resp.status_code == 200, resp.text
        baselines.append(resp.json()["bmax_m"])
        beams.append(resp.json()["kpis"]["psf_maj_arcsec"]["value"])
    assert np.all(np.diff(baselines) < 0)
    assert np.all(np.diff(beams) > 0)
    assert baselines[0] == pytest.approx(36e3, rel=0.03)
    assert baselines[-1] == pytest.approx(1e3, rel=0.05)


@pytest.mark.parametrize(
    "name,n,dish,jy,low", [("VLA", 27, 25, 420, 1000), ("MeerKAT", 64, 13.5, 426, 900)]
)
def test_lband_sensitivity(name, n, dish, jy, low):
    arr = get_array(name.lower())
    assert (arr.n_stations, arr.skasim_diameter_m) == (n, dish)
    assert arr.default_sefd_file == f"data/sefd/{name.lower()}-sefd-Lband.json"
    cfg = config(name, noise_injection={"enabled": True, "sefd_file": arr.default_sefd_file})
    run = resolve_run(cfg)
    assert not any(c.code in ("missing_sefd_file", "sefd_layout_mismatch") for c in run.checks)
    np.testing.assert_array_equal(run.sefd.value, np.repeat(jy, n))
    expected = jy / (0.88 * np.sqrt(2 * n * (n - 1) * 160 * 8e6))
    assert estimate_observation(run).natural_rms_jy == pytest.approx(expected)
    for freq in (low, 2000):
        assert station_sefds(arr, freq).provenance == Provenance.SKASIM_RULE
    for freq in (low - 1, 2001):
        assert station_sefds(arr, freq).provenance == Provenance.PLACEHOLDER


def test_emerlin_discovery_and_preview(client, layout_env, tmp_path):
    arr = get_array("e-merlin")
    assert arr.has_layout
    assert arr.n_stations == 7 and arr.skasim_diameter_m == 25
    assert arr.bmin_m == pytest.approx(424.6, abs=1.0)
    assert arr.bmax_m == pytest.approx(217_480.0, rel=1e-3)
    req = {
        "config": config(
            "e-merlin", noise_injection={"enabled": True, "sefd_file": arr.default_sefd_file}
        )
    }
    response = client.post(
        "/api/sefd/generate", json={"telescope": "e-merlin", "frequency_mhz": 1400}
    )
    ants = json.loads(response.json()["json"])["antennas"]
    assert [a["name"] for a in ants] == [
        "Defford",
        "Cambridge",
        "Knockin",
        "Darnhall",
        "Mark2",
        "Lovell",
        "Pickmere",
    ]
    sefd = np.array([a["sefd_jy"] for a in ants])
    np.testing.assert_array_equal(sefd, [350, 175, 400, 450, 400, 40, 400])
    run = resolve_run(req["config"])
    i, j = np.triu_indices(7, 1)
    w = 1 / (sefd[i] * sefd[j])
    assert (sefd[2] / sefd[5]) ** 2 == 100
    np.testing.assert_allclose(
        visibility_natural_weights(run.array, run.sefd, "inject"), w / w.max()
    )
    expected = 1 / (2 * 0.88 * np.sqrt(160 * 8e6 * w.sum()))
    assert estimate_observation(run).natural_rms_jy == pytest.approx(expected)
    for route in ("estimate", "psf", "preview"):
        response = client.post(f"/api/{route}", json=req)
        assert response.status_code == 200, response.text
    # Explicit SKASIM_TM_DIR still overrides the temporarily bundled layout.
    xyz = write_layout(tmp_path / "emerlin.tm", 7)
    layout_env.setenv("SKASIM_TM_DIR", str(tmp_path))
    _arrays.cache_clear()
    override_run = resolve_run(req["config"])
    assert override_run.array.has_layout and override_run.array.skasim_diameter_m == 25
    np.testing.assert_array_equal(override_run.array.e, xyz[:, 0])


@pytest.mark.parametrize("name", ["LOFAR", "ATCA:6a", "ALMA"])
def test_custom_sefd_override_on_literature_arrays(name, tmp_path):
    cfg = config(name)
    arr = get_array(name)
    # Without noise_injection enabled, noiseless mode still yields 0 natural rms.
    run = resolve_run(cfg)
    assert run.sefd is not None and estimate_observation(run).natural_rms_jy == 0
    assert estimate_observation({**cfg, "rms": True}).continuum_rms_jy is None
    assert estimate_observation({**cfg, "noise_rms_start": 1.0}).continuum_rms_jy > 0
    path = tmp_path / "custom.json"
    ants = [{"name": str(i), "sefd_jy": i + 1} for i in range(arr.n_stations)]
    path.write_text(json.dumps({"antennas": ants}))
    cfg["noise_injection"] = {"enabled": True, "sefd_file": path.name}
    run = resolve_run(cfg, base_dir=tmp_path, flagged_stations=[1])
    assert run.sefd.antenna_names == tuple(a["name"] for a in ants if a["name"] != "1")
    assert run.sefd.value.tolist() == [a["sefd_jy"] for a in ants if a["name"] != "1"]
    assert estimate_observation(run).continuum_rms_jy > 0
    # Remote mode falls back to the planner's published literature SEFD table with a warning.
    remote = resolve_run(cfg, base_dir=tmp_path, allow_external_paths=False)
    assert remote.sefd is not None
    assert any(c.code == "sefd_file_not_read" for c in remote.checks)
    assert estimate_observation(remote).continuum_rms_jy > 0
    path.write_text(json.dumps({"antennas": ants[1:]}))
    with pytest.raises(ValueError, match="requires"):
        resolve_run(cfg, base_dir=tmp_path)


def test_unknown_tm_array_without_sefd(tmp_path, layout_env):
    """Arrays loaded via --tm-dir without bundled or literature SEFDs still report no SEFD."""
    write_layout(tmp_path / "gmrt.tm", 7)
    layout_env.setenv("SKASIM_TM_DIR", str(tmp_path))
    _arrays.cache_clear()
    arr = get_array("GMRT")
    with pytest.raises(ValueError, match="SKASim does not bundle an SEFD table for GMRT"):
        station_sefds(arr, 1400)
    cfg = config("GMRT")
    cfg["noise_injection"] = {"enabled": True, "sefd_file": "missing.json"}
    with pytest.raises(ValueError, match="No SEFD table available"):
        estimate_observation(cfg, base_dir=tmp_path, allow_external_paths=False)


def test_geometry_failure(client):
    cfg = config(
        "SKA-MID-AAstar", imaging=[{"tag": "cont", "fov_deg": 0.7, "cell_size_arcsec": 0.02}]
    )
    cfg["observation"]["frequency_mhz"] = 6550
    for route in ("estimate", "preview"):
        response = client.post(f"/api/{route}", json={"config": cfg})
        assert response.status_code == 422
        assert "[cont]" in response.json()["detail"]
        assert "16384" in response.json()["detail"]
        assert "increase cell size" in response.json()["detail"]


def test_flagged_baselines(client):
    arr = get_array("VLA")
    xyz = np.column_stack((arr.e, arr.n, arr.u))
    i, j = np.triu_indices(arr.n_stations, 1)
    distances = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    outer = int(i[distances.argmax()])
    remaining = distances[(i != outer) & (j != outer)]
    assert remaining.max() < arr.bmax_m
    for route in ("resolve", "estimate", "uv"):
        response = client.post(
            f"/api/{route}", json={"config": config("VLA"), "flagged_stations": [outer]}
        )
        assert response.status_code == 200, response.text
        assert response.json()["bmax_m"] == pytest.approx(remaining.max())
        assert response.json()["bmin_m"] == pytest.approx(remaining.min())


def test_tm_dir_cli_and_karabo_mapping(tmp_path, layout_env, client):
    root = tmp_path / "repo/karabo"
    write_layout(root / "data/mapped.tm", 6)
    sim = root / "simulation"
    sim.mkdir()
    (sim / "telescope.py").write_text(
        'OSKAR_TELESCOPE_TO_FILENAMES = {"ATCA":"mapped.tm"}\n'
        'OSKAR_TELESCOPE_TO_VERSIONS = {"ATCA":Versions}\n'
    )
    (sim / "telescope_versions.py").write_text('class Versions:\n    EXTRA = "extra"\n')
    write_layout(tmp_path / "local/gmrt.tm", 7)
    write_layout(tmp_path / "local/ASKAP.tm", 7)
    layout_env.setenv("SKASIM_KARABO_ROOT", str(root.parent))
    file = tmp_path / "cfg.json"
    file.write_text(json.dumps(config("GMRT")))
    assert main(["estimate", str(file), "--tm-dir", f"{tmp_path}/elsewhere:{tmp_path}/local"]) == 0
    arrays = {a["key"]: a for a in client.get("/api/telescopes").json()["telescopes"]}
    assert arrays["GMRT"]["station_diameters_m"] == [45.0] * arrays["GMRT"]["n_stations"]
    assert arrays["GMRT"]["freq_range_mhz"] is None
    assert arrays["ATCA:extra"]["telescope_version"] == "extra"
    assert "ASKAP" not in arrays


def test_table_mismatch_and_versioned_generation(client):
    cfg = config(
        "VLA",
        noise_injection={"enabled": True, "sefd_file": get_array("MeerKAT").default_sefd_file},
    )
    checks = resolve_run(cfg).checks
    mismatch = next(c for c in checks if c.code == "sefd_layout_mismatch")
    assert "64" in mismatch.message and "27" in mismatch.message
    for version, status in (("B", 200), ("missing", 422)):
        res = client.post(
            "/api/sefd/generate",
            json={"telescope": "vla", "telescope_version": version, "frequency_mhz": 1400},
        )
        assert res.status_code == status
        if status == 200:
            antennas = json.loads(res.json()["json"])["antennas"]
            assert antennas == [{"name": f"station{i:03d}", "sefd_jy": 420} for i in range(1, 28)]


def test_non_ska_spectrum_without_receiver_wall(client):
    session = client.post("/api/models/demos", json={}).json()["session_id"]
    cfg = config("ATCA")
    result = client.post("/api/estimate", json={"config": cfg, "session_id": session})
    assert result.status_code == 200, result.text
    spectra = [s for s in result.json()["model_spectra"] if s["kind"] != "spectral_cube"]
    assert spectra
    for spectrum in spectra:
        np.testing.assert_allclose(spectrum["freq_mhz"], np.geomspace(280, 7000, 64))


def test_lofar_dutch_and_ilt_configurations(client):
    dutch = get_array("LOFAR")
    ilt = get_array("LOFAR", "ilt")
    assert dutch is get_array("LOFAR:dutch")
    assert ilt is get_array("LOFAR:ilt")
    assert dutch.label == "LOFAR Dutch" and ilt.label == "LOFAR ILT"
    assert dutch.n_stations == 62 and ilt.n_stations == 76
    assert dutch.skasim_diameter_m == 25.0
    assert ilt.skasim_diameter_m == 25.0
    assert dutch.bmin_m == pytest.approx(43.5, abs=0.5)
    assert dutch.bmax_m == pytest.approx(120_156.0, rel=1e-3)
    assert ilt.bmax_m == pytest.approx(1_980_459.0, rel=1e-3)
    assert float(ilt.u.min()) < -80_000.0

    # LoTSS standard Dutch HBA setup: 144 MHz, 48 MHz BW, Dec +53 deg, 8h, robust -0.5 -> ~6" beam
    dutch_cfg = {
        "telescope": "LOFAR",
        "telescope_version": "dutch",
        "center": "12h00m00s +53d00m00s",
        "observation": {
            "frequency_mhz": 144.0,
            "bandwidth_mhz": 48.0,
            "n_channels": 24,
            "observation_time_s": 28800,
        },
        "noise_rms_start": 0.2,
        "noise_rms_end": 0.2,
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "fov_deg": 2.0,
                "pixels": 4096,
                "robust": -0.5,
            }
        ],
    }
    resp_dutch = client.post("/api/psf", json={"config": dutch_cfg})
    assert resp_dutch.status_code == 200, resp_dutch.text
    psf_dutch = resp_dutch.json()
    dutch_geom_mean = float(np.sqrt(psf_dutch["maj_arcsec"] * psf_dutch["min_arcsec"]))
    assert 5.5 <= dutch_geom_mean <= 6.6

    # International LOFAR Telescope (ILT) setup: sub-arcsec ~0.3" beam at 144 MHz, 48 MHz BW
    ilt_cfg = {
        **dutch_cfg,
        "telescope_version": "ilt",
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "cell_size_arcsec": 0.06,
                "pixels": 4096,
                "robust": -1.5,
            }
        ],
    }
    resp_ilt = client.post("/api/psf", json={"config": ilt_cfg})
    assert resp_ilt.status_code == 200, resp_ilt.text
    psf_ilt = resp_ilt.json()
    ilt_geom_mean = float(np.sqrt(psf_ilt["maj_arcsec"] * psf_ilt["min_arcsec"]))
    assert 0.25 <= ilt_geom_mean <= 0.38


def test_standard_receiver_bands_and_continuum_presets(client):
    from skasim_planner.registry import pick_band

    tels_body = client.get("/api/telescopes").json()
    bands = tels_body["bands"]
    presets = client.get("/api/presets").json()["continuum"]

    assert [b["id"] for b in bands["e-MERLIN"]] == ["L", "C", "K"]
    assert [b["id"] for b in bands["VLA"]] == [
        "4",
        "P",
        "L",
        "S",
        "C",
        "X",
        "Ku",
        "K",
        "Ka",
        "Q",
    ]
    assert [b["id"] for b in bands["MeerKAT"]] == ["UHF", "L", "S"]
    assert [b["id"] for b in bands["LOFAR"]] == ["LBA", "HBA Low", "HBA Mid", "HBA High"]

    # Every standard continuum preset lies inside an official receiver band of its observatory.
    assert [b["id"] for b in bands["ATCA"]] == ["16cm", "4cm", "15mm", "7mm", "3mm"]
    assert [b["id"] for b in bands["ALMA"]] == ["1", "3", "4", "5", "6", "7", "8", "9", "10"]
    assert [b["id"] for b in bands["SMA"]] == ["230", "345"]
    assert [b["id"] for b in bands["CARMA"]] == ["1cm", "3mm", "1mm"]
    for inst in ("e-MERLIN", "VLA", "MeerKAT", "LOFAR", "ATCA", "ALMA", "SMA", "CARMA"):
        inst_bands = bands[inst]
        for preset_id, setup in presets[inst].items():
            f0 = setup["freq_mhz"]
            bw = setup["bandwidth_mhz"]
            lo, hi = f0 - bw / 2, f0 + bw / 2
            assert any(b["lo_mhz"] <= lo and hi <= b["hi_mhz"] for b in inst_bands), (
                f"{inst} preset {preset_id} [{lo}, {hi}] MHz outside receiver bands"
            )
            assert pick_band(inst, f0) is not None

    # e-MERLIN K-band reports the 5-antenna (no Defford/Lovell) guidance + placeholder SEFD check.
    emerlin_k = config(
        "e-MERLIN",
        noise_injection={"enabled": True, "sefd_file": get_array("e-MERLIN").default_sefd_file},
    )
    emerlin_k["observation"]["frequency_mhz"] = 22000.0
    emerlin_k["observation"]["bandwidth_mhz"] = 512.0
    codes_k = {c.code for c in resolve_run(emerlin_k).checks}
    assert "emerlin_kband_antennas" in codes_k
    assert "placeholder_sefd" in codes_k

    # LOFAR LBA reports the inner-aperture primary-beam note.
    lofar_lba = config("LOFAR")
    lofar_lba["observation"]["frequency_mhz"] = 54.0
    lofar_lba["observation"]["bandwidth_mhz"] = 24.0
    codes_lba = {c.code for c in resolve_run(lofar_lba).checks}
    assert "lofar_lba_aperture" in codes_lba


@pytest.mark.parametrize("name", ["LOFAR", "ATCA", "ALMA", "CARMA", "SMA"])
def test_no_sensitivity_without_noise_data(client, name):
    """SKASim has no SEFD table for these: no rms until the user gives a noise level (H2)."""
    cfg = config(name)
    noiseless = client.post("/api/estimate", json={"config": cfg}).json()
    check = next(c for c in noiseless["checks"] if c["code"] == "no_noise")
    assert check["severity"] == "warning"
    assert f"SKASim has no SEFD table for {name}" in check["message"]
    natural = noiseless["kpis"]["natural_rms_jy"]
    assert natural["value"] == 0 and natural["formula"] == "No thermal noise in this plan"
    summary = client.post("/api/export/summary", json={"config": cfg, "format": "markdown"}).text
    assert "| Continuum rms | None (no thermal noise in this plan) |" in summary

    # A level per visibility is the user's own number: say what it is, and quote no SEFD.
    fixed = client.post("/api/estimate", json={"config": {**cfg, "noise_rms_start": 0.2}}).json()
    natural = fixed["kpis"]["natural_rms_jy"]
    assert natural["value"] > 0 and "SEFD" not in natural["formula"]
    check = next(c for c in fixed["checks"] if c["code"] == "fixed_visibility_noise")
    assert "0.2 Jy per visibility" in check["message"] and "kHz channels" in check["message"]
    assert not any(c["code"] == "no_noise" for c in fixed["checks"])


def test_noiseless_plan_with_noise_data_does_not_ask_for_a_table(client):
    cfg = {**config("VLA"), "noise_injection": {"enabled": False}}
    checks = client.post("/api/estimate", json={"config": cfg}).json()["checks"]
    message = next(c["message"] for c in checks if c["code"] == "no_noise")
    assert "SEFD table" not in message


@pytest.mark.parametrize("fov_deg", [0.04, 0.7, 4.0])
@pytest.mark.parametrize("robust", [-2.0, 0.0, 0.5, 2.0])
def test_lofar_multiscale_and_nonelliptical_psf(client, fov_deg, robust):
    cfg = {
        "telescope": "LOFAR",
        "center": "10h00m00s +50d00m00s",
        "observation": {
            "frequency_mhz": 144.0,
            "bandwidth_mhz": 48.0,
            "n_channels": 64,
            "observation_time_s": 14400,
        },
        "noise_rms_start": 0.2,
        "noise_rms_end": 0.2,
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "fov_deg": fov_deg,
                "pixels": 2048,
                "robust": robust,
            }
        ],
    }
    resp = client.post("/api/psf", json={"config": cfg})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["maj_arcsec"] >= body["min_arcsec"] > 0
    assert body["max_sidelobe"] is not None and 0 < body["max_sidelobe"] < 1.0
    assert body["maj_arcsec"] / body["cell_arcsec"] <= 60.0


def test_model_intrinsic_center_and_fov(client):
    demos = client.post("/api/models/demos", json={"center_ra_deg": 150.0, "center_dec_deg": -30.0})
    assert demos.status_code == 200
    body = demos.json()
    session_id = body["session_id"]
    for m in body["models"]:
        assert m["center_ra_deg"] == pytest.approx(150.0, abs=0.2)
        assert m["center_dec_deg"] == pytest.approx(-30.0, abs=0.2)
        assert m["center_str"] is not None and "h" in m["center_str"]
        assert m["model_fov_deg"] is not None and m["model_fov_deg"] > 0

    # Single unresolved point source across RA=0/360 wrap and pair across RA=0
    single = client.post(
        "/api/models/builder",
        json={
            "session_id": session_id,
            "name": "Single point",
            "center_ra_deg": 20.0,
            "center_dec_deg": 41.0,
            "sources": [{"ra_deg": 10.6847, "dec_deg": 41.2687, "flux_jy": 1.0}],
        },
    ).json()["model"]
    assert single["center_ra_deg"] == pytest.approx(10.6847, abs=1e-4)
    assert single["center_dec_deg"] == pytest.approx(41.2687, abs=1e-4)
    assert single["model_fov_deg"] is None

    wrap = client.post(
        "/api/models/builder",
        json={
            "session_id": session_id,
            "name": "RA0 wrap",
            "center_ra_deg": 0.0,
            "center_dec_deg": 0.0,
            "sources": [
                {"ra_deg": 359.8, "dec_deg": 0.0, "flux_jy": 1.0},
                {"ra_deg": 0.2, "dec_deg": 0.0, "flux_jy": 1.0},
            ],
        },
    ).json()["model"]
    assert min(wrap["center_ra_deg"], 360.0 - wrap["center_ra_deg"]) < 1e-3
    assert wrap["model_fov_deg"] == pytest.approx(0.4, rel=0.02)


def test_emerlin_station_subsets_and_error_paths():
    em = get_array("e-MERLIN")
    subsets = STATION_SUBSETS["e-MERLIN"]
    assert len(subsets) == 1
    no_lovell = subsets[0]
    assert no_lovell.id == "no-lovell"
    assert no_lovell.label == "without Lovell"
    assert resolve_station_subset(em, no_lovell) == (5,)

    configs = array_configurations(em)
    assert [(c.id, c.label, c.flagged_stations) for c in configs] == [
        ("all", "with Lovell", ()),
        ("no-lovell", "without Lovell", (5,)),
    ]
    assert array_configurations(get_array("VLA:a")) == ()
    assert array_configurations(get_array("MeerKAT")) == ()
    assert array_configurations(get_array("SKA-MID-AAstar")) == ()

    # Error paths: missing antenna name, station count mismatch, missing SEFD / antenna_names.
    with pytest.raises(ValueError, match="not found"):
        resolve_station_subset(em, StationSubset(id="bad", label="bad", exclude=("MissingDish",)))
    with pytest.raises(ValueError, match="stations"):
        resolve_station_subset(replace(em, n_stations=6), no_lovell)
    with pytest.raises(ValueError, match="no bundled SEFD table"):
        resolve_station_subset(get_array("LOFAR"), no_lovell)
    with pytest.raises(ValueError, match="no antenna_names"):
        resolve_station_subset(get_array("VLA:a"), no_lovell)
    assert station_index(em, "Lovell") == 5
    assert station_index(em, "Defford") == 0
    with pytest.raises(ValueError, match="not found"):
        station_index(em, "MissingDish")
    # The C/K-band placeholder note is built in one place, with and without Lovell.
    assert "including Lovell 40 Jy" in emerlin_out_of_band_sefd_note()
    assert "Lovell 40 Jy excluded here" in emerlin_out_of_band_sefd_note(lovell_included=False)


def test_emerlin_configurations_api_run_and_export(client):
    tels = {a["key"]: a for a in client.get("/api/telescopes").json()["telescopes"]}
    assert tels["e-MERLIN"]["configurations"] == [
        {"id": "all", "label": "with Lovell", "flagged_stations": []},
        {"id": "no-lovell", "label": "without Lovell", "flagged_stations": [5]},
    ]
    assert tels["VLA:a"]["configurations"] == []
    assert tels["MeerKAT"]["configurations"] == []
    assert tels["SKA-MID-AAstar"]["configurations"] == []

    em = get_array("e-MERLIN")
    no_lovell_flags = array_configurations(em)[1].flagged_stations
    assert no_lovell_flags == (5,)

    cfg = {
        "telescope": "e-MERLIN",
        "center": "12h00m00s +50d00m00s",
        "observation": {
            "frequency_mhz": 1510.0,
            "bandwidth_mhz": 512.0,
            "n_channels": 64,
            "observation_time_s": 3600,
        },
        "noise_injection": {"enabled": True, "sefd_file": em.default_sefd_file, "eta_c": 0.88},
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "fov_deg": 0.05,
                "pixels": 4096,
                "robust": 0.0,
            }
        ],
    }
    run_with = resolve_run(cfg, beam_model="physical")
    run_without = resolve_run(cfg, flagged_stations=no_lovell_flags, beam_model="physical")

    assert run_with.array.n_stations == 7
    assert run_without.array.n_stations == 6
    assert run_with.sefd is not None and run_without.sefd is not None
    assert "Lovell" in (run_with.sefd.antenna_names or ())
    assert "Lovell" not in (run_without.sefd.antenna_names or ())
    assert 40.0 not in run_without.sefd.value.tolist()
    assert run_without.sefd.value.tolist() == [350.0, 175.0, 400.0, 450.0, 400.0, 400.0]

    # Exact natural-weighting sensitivity ratio from per-station SEFDs.
    sefd_all = np.array([350.0, 175.0, 400.0, 450.0, 400.0, 40.0, 400.0])
    sefd_no_lo = np.array([350.0, 175.0, 400.0, 450.0, 400.0, 400.0])
    i7, j7 = np.triu_indices(7, 1)
    i6, j6 = np.triu_indices(6, 1)
    expected_ratio = float(
        np.sqrt(
            np.sum(1.0 / (sefd_all[i7] * sefd_all[j7]))
            / np.sum(1.0 / (sefd_no_lo[i6] * sefd_no_lo[j6]))
        )
    )
    est_with = estimate_observation(run_with)
    est_without = estimate_observation(run_without)
    assert est_without.natural_rms_jy / est_with.natural_rms_jy == pytest.approx(
        expected_ratio, rel=1e-6
    )
    assert est_without.pb_fwhm_deg > est_with.pb_fwhm_deg * 1.2
    assert all("LOVELL" not in k for k in est_without.class_weights)

    # Diagnostic stays present when Lovell is flagged, while exported SKASim JSON is identical.
    flag_chk = next(c for c in run_without.checks if c.code == "flagged_stations")
    assert "SKASim simulates the full array" in flag_chk.message
    assert export_skasim_config(run_with) == export_skasim_config(run_without)

    # C-band SEFD note and K-band diagnostic adapt cleanly when Lovell is flagged.
    cfg_c = {**cfg, "observation": {**cfg["observation"], "frequency_mhz": 5000.0}}
    run_c_with = resolve_run(cfg_c)
    run_c_without = resolve_run(cfg_c, flagged_stations=(5,))
    assert "including Lovell 40 Jy" in run_c_with.sefd.note
    assert "Lovell 40 Jy excluded here" in run_c_without.sefd.note
    assert "including Lovell" not in run_c_without.sefd.note

    cfg_k = {**cfg, "observation": {**cfg["observation"], "frequency_mhz": 22000.0}}
    k_none = next(c for c in resolve_run(cfg_k).checks if c.code == "emerlin_kband_antennas")
    k_lovell = next(
        c
        for c in resolve_run(cfg_k, flagged_stations=(5,)).checks
        if c.code == "emerlin_kband_antennas"
    )
    k_defford = next(
        c
        for c in resolve_run(cfg_k, flagged_stations=(0,)).checks
        if c.code == "emerlin_kband_antennas"
    )
    k_both = next(
        c
        for c in resolve_run(cfg_k, flagged_stations=(0, 5)).checks
        if c.code == "emerlin_kband_antennas"
    )
    assert "exclude them in the Array tab" in k_none.message
    assert "Lovell is already excluded" in k_lovell.message
    assert "Defford is already excluded" in k_defford.message
    assert "both are excluded" in k_both.message

    # Saved session preserves flagged_stations=[5] on round-trip.
    exported_session = client.post(
        "/api/session/export",
        json={"state": {"config": cfg, "flagged_stations": [5], "active_tag": "cont"}},
    )
    assert exported_session.status_code == 200
    imported_session = client.post(
        "/api/session/import", json={"raw_json": exported_session.json()["json"]}
    )
    assert imported_session.status_code == 200
    assert imported_session.json()["state"]["flagged_stations"] == [5]
    assert imported_session.json()["state"]["config"]["telescope"] == "e-MERLIN"


def test_shadowing_uses_the_real_dish_sizes():
    """SKASim's diameters (ALMA 25 m, CARMA 10.4 m) must not raise false shadowing warnings."""

    def shadowed(telescope, version, center, freq_mhz, **options):
        config = {
            "telescope": telescope,
            "telescope_version": version,
            "center": center,
            "observation": {"frequency_mhz": freq_mhz, "bandwidth_mhz": 8, "n_channels": 1}
            | {"observation_time_s": 3600},
            "imaging": [{"tag": "a", "imager": "wsclean", "pixels": 512, "spectral_mode": "auto"}],
        }
        run = resolve_run(config, **options)
        uv = compute_uv_samples(run)
        weights = compute_weights(run, uv, "a")
        beams = station_beams_for_array(
            run.array, freq_mhz=freq_mhz, prefiltered_excluded=run.flagged_stations
        )
        # One baseline at a time, in metres.
        i, j = np.triu_indices(run.array.n_stations, 1)
        metres = np.hypot(uv.u, uv.v) * (299.792458 / uv.frequencies_mhz[None, :, None])
        limit = np.array(
            [(beams[p].diameter_m + beams[q].diameter_m) / 2 for p, q in zip(i, j, strict=True)]
        )
        return weights.shadow_fraction, float(np.mean(metres < limit))

    # 12 m dishes on baselines of 15 m or more, high in the sky.
    assert shadowed("ALMA", "cycle11.1", "10h -23d", 100e3) == (0.0, 0.0)
    for flagged in ((), (0, 1)):
        mixed = shadowed("CARMA", "e", "10h +30d", 100e3, flagged_stations=flagged)
        assert mixed[0] == pytest.approx(mixed[1], rel=1e-6) and mixed[0] > 0
    # Stations on the ground do not shadow each other.
    assert shadowed("SKA-LOW-AAstar", None, "10h -30d", 150)[0] == 0


def test_station_diameters_in_the_api(client):
    arrays = {a["key"]: a for a in client.get("/api/telescopes").json()["telescopes"]}
    sizes = {key: sorted(set(a["station_diameters_m"])) for key, a in arrays.items()}
    assert sizes["ALMA:cycle11.1"] == [12.0] and sizes["SMA:compact"] == [6.0]
    assert sizes["CARMA:a"] == [6.1, 10.4]
    assert sizes["e-MERLIN"] == [25.0, 31.1, 32.0, 76.2]
    assert sizes["SKA-MID-AAstar"] == [13.5, 15.0]
    assert all(len(a["station_diameters_m"]) == a["n_stations"] for a in arrays.values())


@pytest.mark.parametrize(
    "telescope,version,freq,bandwidth,code",
    [
        ("VLA", "a", 1500, 1000, None),  # exactly L band
        ("VLA", "a", 2000, 1000, "receiver_band_straddle"),
        ("VLA", "a", 700, 50, "outside_receiver_bands"),
        ("MeerKAT", None, 1500, 2000, "receiver_band_straddle"),
        ("e-MERLIN", None, 3000, 100, "outside_receiver_bands"),
        ("SKA-MID-AAstar", None, 1700, 300, "receiver_band_straddle"),
        ("SKA-LOW-AAstar", None, 200, 300, None),
        ("ALMA", "cycle11.1", 120e3, 100, "outside_receiver_bands"),
    ],
)
def test_observed_band_against_the_receivers(telescope, version, freq, bandwidth, code):
    cfg = config(telescope)
    cfg["telescope_version"] = version
    cfg["observation"] |= {"frequency_mhz": freq, "bandwidth_mhz": bandwidth, "n_channels": 10}
    cfg["observation"].pop("channel_width_mhz", None)
    codes = {c.code for c in resolve_run(cfg).checks}
    assert codes & {"receiver_band_straddle", "outside_receiver_bands"} == (
        {code} if code else set()
    )
