"""Registry, noise, and imaging regressions through the backend entry points."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from skasim_planner.api import create_app
from skasim_planner.cli import main
from skasim_planner.estimate import estimate_observation
from skasim_planner.estimate.weighting import visibility_natural_weights
from skasim_planner.provenance import Provenance
from skasim_planner.registry import _arrays, get_array, station_sefds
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
    assert (exported["telescope"], exported["telescope_version"]) == (name, primary)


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
    assert (arr.n_stations, arr.dish_diameter_m) == (n, dish)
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
    assert arr.n_stations == 7 and arr.dish_diameter_m == 25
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
    assert override_run.array.has_layout and override_run.array.dish_diameter_m == 25
    np.testing.assert_array_equal(override_run.array.e, xyz[:, 0])


@pytest.mark.parametrize("name", ["LOFAR", "ATCA:6a", "ALMA"])
def test_array_without_bundled_sefd(name, tmp_path):
    cfg = config(name)
    arr = get_array(name)
    with pytest.raises(ValueError, match=f"SKASim does not bundle an SEFD table for {arr.name}"):
        station_sefds(arr, 1400)
    run = resolve_run(cfg)
    assert run.sefd is None and estimate_observation(run).natural_rms_jy == 0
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
    with pytest.raises(ValueError, match="No SEFD table available"):
        estimate_observation(cfg, base_dir=tmp_path, allow_external_paths=False)
    path.write_text(json.dumps({"antennas": ants[1:]}))
    with pytest.raises(ValueError, match="requires"):
        resolve_run(cfg, base_dir=tmp_path)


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
    assert arrays["GMRT"]["dish_diameter_m"] == 45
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
    assert dutch.dish_diameter_m == pytest.approx(30.75)
    assert ilt.dish_diameter_m == pytest.approx(30.75)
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
    for inst in ("e-MERLIN", "VLA", "MeerKAT", "LOFAR"):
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


@pytest.mark.parametrize("fov_deg", [0.04, 0.7, 4.0])
@pytest.mark.parametrize("robust", [-2.0, 0.0, 0.5, 2.0])
def test_lofar_multiscale_and_nonelliptical_psf(client, fov_deg, robust):
    cfg = {
        "telescope": "LOFAR",
        "center": "10h00m00s -30d00m00s",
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
