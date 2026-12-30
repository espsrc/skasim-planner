"""Offline regression tests covering skasim-gallery cases 1-5, M82, and SKAO Pulse Fig. 4."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from fastapi.testclient import TestClient

from skasim_planner.api import create_app
from skasim_planner.api.session import SessionStore
from skasim_planner.cli import main as cli_main
from skasim_planner.estimate import estimate_observation, render_preview
from skasim_planner.export import deserialize_planner_session
from skasim_planner.models import (
    DEFAULT_FITS_MAX_BYTES,
    load_catalogue,
    load_spectral_cube,
    load_stokes_i_fits,
)
from skasim_planner.skasim_adapter import (
    export_skasim_config,
    import_skasim_config,
    resolve_run,
)
from skasim_planner.wsclean import wsclean_commands


def _write_velo_cube(
    path: Path,
    *,
    ctype3: str = "VELO-HEL",
    vel_m_s: float = 5_575_576.367150828,
    dv_m_s: float = 1_333.3333333333333,
    n_chan: int = 9,
    restfrq_hz: float = 1_420_405_751.7667,
    altrval_hz: float | None = None,
    velref: int | None = None,
) -> Path:
    data = np.zeros((n_chan, 64, 64), dtype=np.float32)
    data[n_chan // 2, 32, 32] = 0.01
    hdu = fits.PrimaryHDU(data)
    h = hdu.header
    h["BUNIT"] = "Jy/pixel"
    h["CTYPE1"] = "RA---SIN"
    h["CRVAL1"] = 69.4352895
    h["CDELT1"] = -0.75 / 3600.0
    h["CRPIX1"] = 32.0
    h["CTYPE2"] = "DEC--SIN"
    h["CRVAL2"] = 7.5908357
    h["CDELT2"] = 0.75 / 3600.0
    h["CRPIX2"] = 32.0
    h["CTYPE3"] = ctype3
    h["CRVAL3"] = vel_m_s
    h["CDELT3"] = dv_m_s
    h["CRPIX3"] = float(n_chan // 2 + 1)
    h["RESTFRQ"] = restfrq_hz
    h["SPECSYS"] = "BARYCENT"
    if altrval_hz is not None:
        h["ALTRVAL"] = altrval_hz
        h["ALTRPIX"] = float(n_chan // 2 + 1)
    if velref is not None:
        h["VELREF"] = velref
    hdu.writeto(path, overwrite=True)
    return path


def _write_wsclean_4d_fits(path: Path, *, bunit: str = "JY/BEAM", origin: str = "WSClean") -> Path:
    data = np.zeros((1, 1, 64, 96), dtype=np.float32)
    data[0, 0, 32, 48] = 2.5
    hdu = fits.PrimaryHDU(data)
    h = hdu.header
    h["BUNIT"] = bunit
    h["BMAJ"] = 8.10839118002689e-05  # ~0.292"
    h["BMIN"] = 8.10839118002689e-05
    h["BPA"] = 0.0
    h["ORIGIN"] = origin
    h["CTYPE1"] = "RA---SIN"
    h["CRVAL1"] = 148.961195
    h["CDELT1"] = -0.04 / 3600.0
    h["CRPIX1"] = 49.0
    h["CTYPE2"] = "DEC--SIN"
    h["CRVAL2"] = 69.678825
    h["CDELT2"] = 0.04 / 3600.0
    h["CRPIX2"] = 33.0
    h["CTYPE3"] = "FREQ"
    h["CRVAL3"] = 5.974e9
    h["CDELT3"] = 1.0e9
    h["CRPIX3"] = 1.0
    h["CTYPE4"] = "STOKES"
    h["CRVAL4"] = 1.0
    h["CDELT4"] = 1.0
    h["CRPIX4"] = 1.0
    hdu.writeto(path, overwrite=True)
    return path


# ---------------------------------------------------------------------------
# Case 1 — MIGHTEE deep field (multi-telescope natural RMS & multi-pass)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("telescope", "version", "freq", "bw", "sefd_file", "eta_c", "expected_nat_ujy"),
    [
        ("MeerKAT", None, 1284.0, 856.0, "data/sefd/meerkat-sefd-Lband.json", 0.98, 1.38),
        (
            "SKA-MID-AAstar",
            "SKA_OST_ARRAY_CONFIG_2_3_1",
            1310.0,
            720.0,
            "data/sefd/ska-mid-aastar-band2-sefd.json",
            0.95,
            0.58,
        ),
        ("VLA", "B", 1500.0, 1000.0, "data/sefd/vla-sefd-Lband.json", 0.93, 3.18),
        ("VLA", "D", 1500.0, 1000.0, "data/sefd/vla-sefd-Lband.json", 0.93, 3.18),
    ],
)
def test_case1_mightee_natural_rms_matches_gallery(
    telescope, version, freq, bw, sefd_file, eta_c, expected_nat_ujy
):
    cfg = {
        "telescope": telescope,
        "center": "10h00m28.438s +02d13m11.04s",
        "observation": {
            "frequency_mhz": freq,
            "bandwidth_mhz": bw,
            "n_channels": 64,
            "observation_time_s": 14400,
        },
        "noise_injection": {"enabled": True, "sefd_file": sefd_file, "eta_c": eta_c},
        "imaging": [
            {
                "tag": "wsclean-r0",
                "imager": "wsclean",
                "wsclean_command": "wsclean -no-update-model-required",
                "pixels": 256,
                "fov_deg": 0.2,
                "robust": 0.0,
                "channels_out": 8,
            },
            {"tag": "dirty", "imager": "oskar-dirty", "pixels": 256, "fov_deg": 0.2},
        ],
    }
    if version is not None:
        cfg["telescope_version"] = version
    run = resolve_run(cfg)
    est = estimate_observation(run, tag="wsclean-r0")
    assert est.natural_rms_jy is not None
    assert est.natural_rms_jy * 1e6 == pytest.approx(expected_nat_ujy, rel=0.02)
    cmds = {c.tag: c for c in wsclean_commands(run)}
    assert "-no-update-model-required" in (cmds["wsclean-r0"].command or "")
    assert cmds["dirty"].argv is None


# ---------------------------------------------------------------------------
# Case 2 — Polarization (integration_time_s in CLI/adapter + Stokes V preview)
# ---------------------------------------------------------------------------


def test_case2_integration_time_cli_and_stokes_v_preview(tmp_path, capsys):
    sky_file = tmp_path / "sky_iv.json"
    sources = [
        {
            "ra": 150.0,
            "dec": -30.0,
            "I": 0.01,
            "Q": 0.0,
            "U": 0.0,
            "V": 0.0,
            "ref_freq": 175e6,
            "spec_index": -0.7,
            "rot_meas": 0.0,
            "major_axis": 0.0,
            "minor_axis": 0.0,
            "pa": 0.0,
            "true_redshift": 0.0,
            "obs_redshift": 0.0,
        },
        {
            "ra": 149.97,
            "dec": -30.06,
            "I": 0.0005,
            "Q": 0.0,
            "U": 0.0,
            "V": 0.0004,
            "ref_freq": 175e6,
            "spec_index": -0.7,
            "rot_meas": 0.0,
            "major_axis": 0.0,
            "minor_axis": 0.0,
            "pa": 0.0,
            "true_redshift": 0.0,
            "obs_redshift": 0.0,
        },
        {
            "ra": 149.98,
            "dec": -30.14,
            "I": 0.0004,
            "Q": 0.0,
            "U": 0.0,
            "V": -0.0003,
            "ref_freq": 175e6,
            "spec_index": -0.7,
            "rot_meas": 0.0,
            "major_axis": 0.0,
            "minor_axis": 0.0,
            "pa": 0.0,
            "true_redshift": 0.0,
            "obs_redshift": 0.0,
        },
    ]
    sky_file.write_text(json.dumps(sources), encoding="utf-8")

    cfg_dict = {
        "telescope": "SKA-LOW-AAstar",
        "telescope_version": "SKA_OST_ARRAY_CONFIG_2_3_1",
        "center": "10h00m00s -30d00m00s",
        "models": [{"type": "component_sky_model", "path": sky_file.name, "sky_format": "json"}],
        "observation": {
            "frequency_mhz": 175,
            "bandwidth_mhz": 50,
            "n_channels": 64,
            "observation_time_s": 7200,
            "integration_time_s": 20,
        },
        "noise_injection": {
            "enabled": True,
            "sefd_file": "data/sefd/ska-low-aastar-200mhz-300mhzbw-sefd.json",
            "eta_c": 0.95,
        },
        "imaging": [
            {
                "tag": "stokes-i-20arcsec",
                "imager": "wsclean",
                "wsclean_command": "wsclean -pol I -taper-gaussian 5asec -beam-size 20",
                "pixels": 900,
                "fov_deg": 1.0,
                "robust": 0.0,
                "channels_out": 4,
            },
            {
                "tag": "stokes-v-20arcsec",
                "imager": "wsclean",
                "wsclean_command": "wsclean -pol V -taper-gaussian 5asec -beam-size 20",
                "pixels": 900,
                "fov_deg": 1.0,
                "robust": 0.0,
                "multiscale": False,
                "channels_out": 4,
            },
        ],
    }
    cfg_file = tmp_path / "case2.json"
    cfg_file.write_text(json.dumps(cfg_dict), encoding="utf-8")

    # import_skasim_config strips integration_time_s and emits ignored_integration_time warning
    parsed, checks = import_skasim_config(cfg_file.read_text(encoding="utf-8"), base_dir=tmp_path)
    assert any(c.code == "ignored_integration_time" for c in checks)
    exported = json.loads(export_skasim_config(parsed))
    assert "integration_time_s" not in exported["observation"]

    # CLI validate, estimate, and wsclean-commands all succeed and honour 20s dump time (360 dumps)
    assert cli_main(["validate", str(cfg_file), "--json"]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["valid"] is True
    assert val_out["n_timesteps"] == 360
    assert any(c["code"] == "ignored_integration_time" for c in val_out["checks"])

    assert cli_main(["estimate", str(cfg_file), "--pass", "stokes-v-20arcsec", "--json"]) == 0
    est_out = json.loads(capsys.readouterr().out)
    assert est_out["observation"]["dump_time_s"] == 20.0
    assert est_out["detectability"][0]["above_5sigma"] == 2

    assert cli_main(["wsclean-commands", str(cfg_file), "--json"]) == 0
    ws_out = json.loads(capsys.readouterr().out)
    cmds = {p["tag"]: p["command"] for p in ws_out["passes"]}
    assert "-pol I" in cmds["stokes-i-20arcsec"] and "-beam-size 20" in cmds["stokes-i-20arcsec"]
    assert "-pol V" in cmds["stokes-v-20arcsec"] and "-beam-size 20" in cmds["stokes-v-20arcsec"]

    # Stokes V preview renders both positive and negative circularly polarized sources
    run = resolve_run(parsed, dump_time_s=20.0, base_dir=tmp_path)
    prev = render_preview(run, tag="stokes-v-20arcsec", size=128, zoom=3.0, noise=False)
    assert prev.stokes == "V"
    assert float(prev.image.max()) > 2e-4
    assert float(prev.image.min()) < -1.5e-4


# ---------------------------------------------------------------------------
# Case 3 — Staged delivery AA0.5 -> AA4 SEFD paths and run bundles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("telescope", "sefd_file", "n_stations", "expected_nat_ujy", "obs_s"),
    [
        ("SKA-MID-AA0.5", "data/sefd/ska-mid-aa05-band2-sefd.json", 4, 40.55, 3600),
        ("SKA-MID-AA1", "data/sefd/ska-mid-aa1-band2-sefd.json", 8, 26.55, 1800),
        ("SKA-MID-AA2", "data/sefd/ska-mid-aa2-band2-sefd.json", 64, 5.42, 600),
        ("SKA-MID-AAstar", "data/sefd/ska-mid-aastar-band2-sefd.json", 144, 2.83, 600),
        ("SKA-MID-AA4", "data/sefd/ska-mid-aa4-band2-sefd.json", 197, 1.97, 600),
    ],
)
def test_case3_staged_delivery_sefd_bundles_and_sensitivity(
    telescope, sefd_file, n_stations, expected_nat_ujy, obs_s
):
    cfg = {
        "telescope": telescope,
        "telescope_version": "SKA_OST_ARRAY_CONFIG_2_3_1",
        "center": "00h00m00s -30d00m00s",
        "observation": {
            "frequency_mhz": 1310.0,
            "bandwidth_mhz": 720.0,
            "n_channels": 64,
            "observation_time_s": obs_s,
        },
        "noise_injection": {"enabled": True, "sefd_file": sefd_file, "eta_c": 0.95},
        "imaging": [{"tag": "wsclean", "imager": "wsclean", "pixels": 512, "fov_deg": 0.6}],
    }
    run = resolve_run(cfg)
    error_codes = [c.code for c in run.checks if c.severity.value == "error"]
    assert "missing_sefd_file" not in error_codes
    if telescope != "SKA-MID-AAstar":
        assert any(c.code == "generated_sefd_file" for c in run.checks)
    est = estimate_observation(run, tag="wsclean")
    assert est.natural_rms_jy is not None
    assert est.natural_rms_jy * 1e6 == pytest.approx(expected_nat_ujy, rel=0.01)

    with TestClient(
        create_app(allow_local_paths=True),
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 50000),
    ) as client:
        res = client.post("/api/config/bundle", json={"config": cfg})
        assert res.status_code == 200, res.text
        zf = zipfile.ZipFile(io.BytesIO(res.content))
        member = f"skasim-plan/{sefd_file}"
        assert member in zf.namelist()
        table = json.loads(zf.read(member))
        assert len(table["antennas"]) == n_stations


def test_unrelated_missing_sefd_still_reports_error():
    cfg = {
        "telescope": "SKA-LOW-AA1",
        "telescope_version": "SKA_OST_ARRAY_CONFIG_2_3_1",
        "center": "21h16m36.09s -20d55m43.92s",
        "observation": {
            "frequency_mhz": 184.0,
            "bandwidth_mhz": 50.0,
            "n_channels": 64,
            "observation_time_s": 14400,
        },
        "noise_injection": {"enabled": True, "sefd_file": "data/sefd/ska-low-sefd.json"},
        "imaging": [{"tag": "cont", "imager": "wsclean", "pixels": 512, "fov_deg": 5.6}],
    }
    run = resolve_run(cfg)
    assert any(c.code == "missing_sefd_file" and c.severity.value == "error" for c in run.checks)


# ---------------------------------------------------------------------------
# Case 4 — Redshifted radio galaxies (Band 2/5a/5b + passthrough WSClean flags)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("freq_mhz", "bw_mhz", "expected_stations"),
    [(1310.0, 720.0, 144), (6550.0, 3900.0, 80), (11850.0, 5000.0, 80)],
)
def test_case4_redshift_bands_and_wsclean_passthrough(freq_mhz, bw_mhz, expected_stations):
    cfg = {
        "telescope": "SKA-MID-AAstar",
        "telescope_version": "SKA_OST_ARRAY_CONFIG_2_3_1",
        "center": "0h0m0s, +0d0m0.0000s",
        "observation": {
            "frequency_mhz": freq_mhz,
            "bandwidth_mhz": bw_mhz,
            "n_channels": 64,
            "observation_time_s": 600,
        },
        "noise_rms_start": 0.001,
        "noise_rms_end": 0.001,
        "imaging": [
            {
                "tag": "wsclean",
                "imager": "wsclean",
                "pixels": 2048,
                "fov_deg": 0.02,
                "robust": -2,
                "clean_iterations": 10000,
                "mgain": 0.5,
                "channels_out": 8,
                "join_channels": True,
                "auto_threshold": 2.0,
                "auto_mask": 8.0,
                "multiscale": True,
                "local_rms": False,
                "wsclean_command": (
                    "wsclean -multiscale-scale-bias 0.55 -multiscale-gain 0.1 "
                    "-multiscale-max-scales 6 -clean-border 1"
                ),
            }
        ],
    }
    run = resolve_run(cfg)
    assert run.array.n_stations == expected_stations
    cmd = wsclean_commands(run)[0].command or ""
    for token in (
        "-multiscale-scale-bias 0.55",
        "-multiscale-gain 0.1",
        "-multiscale-max-scales 6",
        "-clean-border 1",
    ):
        assert token in cmd


# ---------------------------------------------------------------------------
# Case 5 — HI cubes (VELO-HEL + ALTRVAL radio Doppler, cube multiscale warning,
#          and 1 GiB localhost session memory cap)
# ---------------------------------------------------------------------------


def test_case5_velo_hel_altrval_radio_doppler_and_cube_multiscale_warning(tmp_path):
    rest = 1_420_405_751.7667
    vel = 5_575_576.367150828
    c = 299_792_458.0
    radio_hz = rest * (1.0 - vel / c)
    cube_path = _write_velo_cube(
        tmp_path / "hi_i45.fits",
        ctype3="VELO-HEL",
        vel_m_s=vel,
        dv_m_s=1_333.3333333333333,
        n_chan=9,
        restfrq_hz=rest,
        altrval_hz=radio_hz,
    )
    cube = load_spectral_cube(cube_path)
    assert cube.frequencies_hz is not None
    # Central channel matches ALTRVAL (radio Doppler) within 1 Hz, NOT optical (~477 kHz off)
    assert cube.frequencies_hz[4] == pytest.approx(radio_hz, abs=1.0)
    assert cube.checks[-1].code == "cube_velocity_axis"

    # Match the observing band to the radio-Doppler cube extent -> no false cube_outside_band
    lo_hz, hi_hz = cube.frequency_range_hz
    cfg = {
        "telescope": "SKA-MID-AAstar",
        "telescope_version": "SKA_OST_ARRAY_CONFIG_2_3_1",
        "center": "04h37m44.4695s +07d35m27.0086s",
        "models": [{"type": "spectral_cube", "cube": cube_path.name}],
        "observation": {
            "frequency_mhz": 0.5 * (lo_hz + hi_hz) / 1e6,
            "bandwidth_mhz": (hi_hz - lo_hz) / 1e6,
            "n_channels": 9,
            "observation_time_s": 1200,
        },
        "imaging": [
            {
                "tag": "wsclean-cube",
                "imager": "wsclean",
                "pixels": 512,
                "fov_deg": 512 * 0.75 / 3600.0,
                "robust": 1.0,
                "multiscale": True,
                "multiscale_scales": [0, 3, 9, 27, 81],
                "join_channels": False,
                "channels_out": 9,
            }
        ],
    }
    run = resolve_run(cfg, base_dir=tmp_path)
    codes = {c.code for c in run.checks}
    assert "cube_outside_band" not in codes
    assert "cube_disables_multiscale" in codes
    ws_pass = wsclean_commands(run)[0]
    assert ws_pass.spectral_mode == "cube"
    assert "-multiscale" not in (ws_pass.command or "")
    assert any("multiscale" in n for n in ws_pass.notes)


@pytest.mark.parametrize(
    ("altrval_mode", "velref", "expected_formula"),
    [
        ("optical", None, "optical"),
        ("radio", None, "radio"),
        (None, 257, "radio"),
        (None, 1, "optical"),
    ],
)
def test_velo_hel_convention_inference_variants(tmp_path, altrval_mode, velref, expected_formula):
    rest = 1_420_405_751.7667
    vel = 5_575_576.367150828
    c = 299_792_458.0
    radio_hz = rest * (1.0 - vel / c)
    optical_hz = rest / (1.0 + vel / c)
    altrval = (
        radio_hz if altrval_mode == "radio" else (optical_hz if altrval_mode == "optical" else None)
    )
    cube_path = _write_velo_cube(
        tmp_path / f"cube_{altrval_mode}_{velref}.fits",
        ctype3="VELO-HEL",
        vel_m_s=vel,
        restfrq_hz=rest,
        altrval_hz=altrval,
        velref=velref,
    )
    cube = load_spectral_cube(cube_path)
    expected = radio_hz if expected_formula == "radio" else optical_hz
    assert cube.frequencies_hz[4] == pytest.approx(expected, abs=1.0)


def test_localhost_session_store_allows_1gib_local_cubes_while_remote_stays_512mb(tmp_path):
    local_store = SessionStore(allow_local_paths=True, base_dir=tmp_path / "local")
    remote_store = SessionStore(allow_local_paths=False, base_dir=tmp_path / "remote")
    capped_store = SessionStore(
        allow_local_paths=True, max_session_bytes=128 * 1024 * 1024, base_dir=tmp_path / "cap"
    )
    assert local_store.max_session_bytes == DEFAULT_FITS_MAX_BYTES == 1024 * 1024 * 1024
    assert remote_store.max_session_bytes == 512 * 1024 * 1024
    assert capped_store.max_session_bytes == 128 * 1024 * 1024


# ---------------------------------------------------------------------------
# M82 — WSClean -MFS-model-pb.fits Jy/pixel flux preservation + v1 sessions
# ---------------------------------------------------------------------------


def test_m82_wsclean_model_pb_preserves_jy_per_pixel_flux(tmp_path):
    model_path = _write_wsclean_4d_fits(tmp_path / "m82_r-1.0-MFS-model-pb.fits")
    image_path = _write_wsclean_4d_fits(tmp_path / "m82_r-1.0-MFS-image-pb.fits")

    model_desc = load_stokes_i_fits(model_path)
    image_desc = load_stokes_i_fits(image_path)

    # WSClean model-pb is already Jy/pixel (total flux = 2.5 Jy preserved!)
    assert model_desc.bunit == "Jy/pixel"
    assert model_desc.converted is True
    assert float(model_desc.data.sum()) == pytest.approx(2.5, rel=1e-5)
    assert any(
        c.code == "image_converted" and "without dividing by the beam" in c.message
        for c in model_desc.checks
    )

    # Restored WSClean image-pb IS in Jy/beam and must be divided by beam area (~60.3 px/beam)
    assert image_desc.bunit == "Jy/pixel"
    assert image_desc.converted is True
    assert float(image_desc.data.sum()) == pytest.approx(2.5 / 60.335, rel=0.01)


def test_v1_session_roundtrip():
    v1_payload = {
        "format": "skasim-planner-session",
        "format_version": 1,
        "planner_version": "0.1.0",
        "state": {
            "title": "M82 e-MERLIN",
            "active_tag": "cont",
            "flagged_stations": [],
            "config": {
                "telescope": "e-MERLIN",
                "center": "09h55m50.69s +69d40m43.77s",
                "observation": {
                    "frequency_mhz": 1510,
                    "bandwidth_mhz": 512,
                    "n_channels": 64,
                    "observation_time_s": 43200,
                },
                "noise_injection": {"enabled": True, "sefd_file": "data/sefd/emerlin-sefd.json"},
                "imaging": [
                    {
                        "tag": "cont",
                        "imager": "wsclean",
                        "fov_deg": 0.03,
                        "pixels": 512,
                        "robust": -0.5,
                    }
                ],
            },
        },
    }
    sess = deserialize_planner_session(json.dumps(v1_payload))
    assert sess["format_version"] == 1
    assert sess["sky_models"] is None
    run = resolve_run(sess["state"]["config"])
    est = estimate_observation(run, tag="cont")
    assert est.continuum_rms_jy is not None and est.continuum_rms_jy > 0


# ---------------------------------------------------------------------------
# SKAO Pulse Fig. 4 — Wrapped {"meta", "sources"} GLEAM-X JSON bundle export
# ---------------------------------------------------------------------------


def test_skao_pulse_wrapped_gleamx_catalogue_bundles_flat_json(tmp_path):
    wrapped = {
        "meta": {"survey": "GLEAM-X DR2", "target": "PKS 2113-21"},
        "sources": [
            {
                "ra": 319.1504,
                "dec": -20.9289,
                "I": 5.2,
                "Q": 0.0,
                "U": 0.0,
                "V": 0.0,
                "ref_freq": 200e6,
                "spec_index": -0.8,
                "rot_meas": 0.0,
                "major_axis": 0.0,
                "minor_axis": 0.0,
                "pa": 0.0,
                "true_redshift": 0.0,
                "obs_redshift": 0.0,
            }
        ],
    }
    cat_path = tmp_path / "gleamx_dr2_pks2113-21.json"
    cat_path.write_text(json.dumps(wrapped), encoding="utf-8")
    desc = load_catalogue(cat_path)
    assert desc.converted is True
    assert len(desc.sources) == 1

    with TestClient(
        create_app(allow_local_paths=True),
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 50000),
    ) as client:
        up = client.post("/api/models/local", json={"path": str(cat_path)}).json()
        cfg = {
            "telescope": "SKA-LOW-AA1",
            "telescope_version": "SKA_OST_ARRAY_CONFIG_2_3_1",
            "center": "21h16m36.09s -20d55m43.92s",
            "observation": {
                "frequency_mhz": 184.0,
                "bandwidth_mhz": 50.0,
                "n_channels": 64,
                "observation_time_s": 14400,
            },
            "noise_injection": {"enabled": True, "sefd_file": "ska-low-aa1-bandLOW-sefd.json"},
            "imaging": [{"tag": "continuum", "imager": "wsclean", "pixels": 512, "fov_deg": 5.6}],
        }
        res = client.post(
            "/api/config/bundle", json={"config": cfg, "session_id": up["session_id"]}
        )
        assert res.status_code == 200, res.text
        zf = zipfile.ZipFile(io.BytesIO(res.content))
        plan_cfg = json.loads(zf.read("skasim-plan/skasim-plan.json"))
        cat_member = f"skasim-plan/{plan_cfg['models'][0]['path']}"
        assert cat_member in zf.namelist()
        bundled_rows = json.loads(zf.read(cat_member))
        assert isinstance(bundled_rows, list) and len(bundled_rows) == 1
        assert bundled_rows[0]["I"] == pytest.approx(5.2)
