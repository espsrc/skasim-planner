import json
import math
from datetime import UTC, datetime, timedelta
from importlib.resources import files

import numpy as np
import pytest
from pydantic import ValidationError

from skasim_planner.provenance import CheckSeverity, Provenance
from skasim_planner.registry import get_array, list_telescopes, pick_band, station_sefds
from skasim_planner.skasim_adapter import (
    GaussianStationBeam,
    ObsConfig,
    SimConfig,
    channel_frequencies,
    derive_px,
    export_skasim_config,
    import_skasim_config,
    resolve_grid,
    resolve_image_geometry,
    resolve_run,
    simulation_fov_deg,
)


@pytest.mark.parametrize(
    ("inputs", "grid"),
    [
        ((None, None, None), (100, 8, 12.5)),
        ((None, 8, 3.0), (24, 8, 3)),
        ((24, 8, None), (24, 8, 3)),
        ((25, None, 10), (20, 2, 10)),
        ((35, None, 10), (40, 4, 10)),
        ((0.25, None, 1), (1, 1, 1)),
        ((24.0000005, 8, 3), (24.0000005, 8, 3)),
    ],
)
def test_resolve_grid(inputs, grid):
    assert resolve_grid(*inputs) == grid


@pytest.mark.parametrize(
    "inputs", [(24.000002, 8, 3), (25, None, None), (24, 2.5, None), (24, 0, None)]
)
def test_invalid_grid(inputs):
    with pytest.raises(ValueError):
        resolve_grid(*inputs)


def test_centered_grid_and_legacy_offset():
    modern = channel_frequencies(1400, 4, 2.5)
    assert modern.tolist() == [1396.25, 1398.75, 1401.25, 1403.75]
    legacy = channel_frequencies(1400, 4, 2.5, legacy_half_channel_offset=True)
    np.testing.assert_array_equal(legacy, modern - 1.25)
    assert modern.mean() == 1400
    assert channel_frequencies(1400, 1, 2.5)[0] == 1400
    with pytest.raises(ValidationError, match="lower band edge"):
        ObsConfig(frequency_mhz=50)


def test_geometry_and_sampling():
    def geometry(fov=None, pixels=None, cell=None):
        return resolve_image_geometry(fov, pixels, cell, 1400, 80_000, 15)

    assert derive_px(1) == 64
    assert derive_px(1024.01) == 2048
    with pytest.raises(ValueError, match="16384"):
        derive_px(16384.01)
    assert geometry().legacy_fallback
    assert geometry().effective_pixels == 512
    assert geometry(pixels=256).effective_fov_deg == geometry().effective_fov_deg
    assert geometry(pixels=256, cell=0.5).effective_fov_deg == pytest.approx(128 / 3600)
    assert geometry(1.0, 2048).effective_cell_size_arcsec == pytest.approx(3600 / 2048)
    rounded = geometry(0.1, cell=0.6)
    assert rounded.effective_pixels == 1024
    assert rounded.pixels_rounded_up
    assert rounded.effective_fov_deg == pytest.approx(1024 * 0.6 / 3600)
    assert geometry(cell=1).effective_pixels == 4096
    auto = geometry(0.1)
    assert 5 <= auto.pixels_per_beam < 10
    capped = geometry(10)
    assert capped.effective_pixels == 16384
    assert any("maximum dimension" in message for message in capped.warnings)
    assert any("under-samples" in message for message in capped.warnings)
    assert any("over-samples" in message for message in geometry(0.001, 512).warnings)
    with pytest.raises(ValueError, match="Inconsistent image geometry"):
        geometry(1, 256, 1)


def test_oskar_station_beam():
    beam = GaussianStationBeam(3, 200e6)
    sigma = math.sin(math.radians(3)) / (2 * math.sqrt(2 * math.log(2)))
    assert beam.sigma_rad(200e6) == pytest.approx(sigma)
    for freq in (100e6, 200e6, 350e6):
        half_power_rad = math.radians(beam.power_fwhm_deg(freq) / 2)
        np.testing.assert_allclose(beam.power_response([0, half_power_rad], freq), [1, 0.5])
    assert beam.power_fwhm_deg(200e6) == pytest.approx(2.1204722, rel=1e-7)
    assert simulation_fov_deg(2, []) == 2
    assert simulation_fov_deg(2, [1, 3, 2.5]) == 3


def test_registry_layouts_and_mid_sefd():
    arrays = [a for a in list_telescopes() if a.instrument in ("MID", "LOW")]
    assert len(arrays) == 12
    assert get_array("SKA1MID").telescope_version is None
    assert get_array("SKA1LOW").lat_deg == -50
    for array in arrays:
        assert array.e.shape == array.n.shape == array.u.shape == (array.n_stations,)
        assert array.e.dtype == np.float64
        assert array.bmax_m > array.bmin_m > 0
    mid = get_array("SKA-MID-AAstar")
    assert mid.n_stations == 144
    assert mid.telescope_version == "ska-ost-array-config-2.3.1"
    assert mid.skasim_diameter_m == 15
    assert pick_band("MID", 1750).id == "2"
    assert pick_band("MID", 4800).id == "5a"
    assert pick_band("MID", 300) is None
    band2 = station_sefds(mid, 1400)
    is_meerkat = np.array(list(mid.station_types)) == "M"
    assert is_meerkat.sum() == 64
    np.testing.assert_array_equal(band2.value, np.where(is_meerkat, 461.2323, 303.8493))
    assert band2.provenance is Provenance.SKASIM_RULE
    band3 = station_sefds(mid, 2000)
    assert band3.provenance is Provenance.PLACEHOLDER
    np.testing.assert_array_equal(band3.value, np.where(is_meerkat, 1e12, 350))


def test_low_sefd_models_and_band_average():
    low = get_array("SKA-LOW-AAstar")
    assert low.skasim_diameter_m == 38
    assert low.n_stations == 307
    anchor = station_sefds(low, 200)
    assert anchor.provenance is Provenance.PLACEHOLDER
    assert anchor.value[0] == 5283.2201
    assert "2.34×" in anchor.note
    assert len(json.loads(anchor.model_dump_json())["value"]) == 307
    table = json.loads(
        files("skasim_planner").joinpath("data", "braun2019_low_sefd.json").read_text()
    )
    assert table["freq_mhz"] == list(range(50, 351, 10))
    assert table["sefd_jy"][15] == pytest.approx(2761.298 / 1.223)
    assert table["sefd_jy"][0] == pytest.approx(2761.298 / 0.102)
    assert table["sefd_jy"][-1] == pytest.approx(2761.298 / 1.156)
    # Independent midpoint integration. This window clips at the 50 MHz receiver edge.
    lo, hi, count = 50, 100, 200_000
    frequencies = lo + (np.arange(count) + 0.5) * (hi - lo) / count
    sefd = np.exp(
        np.interp(np.log(frequencies), np.log(table["freq_mhz"]), np.log(table["sefd_jy"]))
    ) * (5283.2201 / table["sefd_jy"][15])
    assert station_sefds(low, 60, 80).value[0] == pytest.approx(np.mean(sefd**-2) ** -0.5)
    flat = station_sefds(low, 60, 80, low_model="skasim_flat")
    assert flat.provenance is Provenance.SKASIM_RULE
    assert flat.value[0] == 5283.2201

    def analytic(frequency):
        wavelength = 299792458 / (frequency * 1e6)
        return (40 + 60 * wavelength**2.55) / min(256 * wavelength**2 / 3, math.pi * 19**2)

    poc = station_sefds(low, 75, 40, low_model="poc_v21")
    assert poc.value[0] == pytest.approx(5283.2201 * analytic(75) / analytic(200))
    with pytest.raises(ValueError, match="outside SKA-LOW"):
        station_sefds(low, 40)


def test_resolve_reference_run_and_track_modes():
    config = SimConfig.model_validate(
        {
            "telescope": "SKA-MID-AAstar",
            "telescope_version": "ska-ost-array-config-2.3.1",
            "center": "10h00m00s -30d00m00s",
            "observation": {
                "frequency_mhz": 1393.239,
                "bandwidth_mhz": 25,
                "channel_width_mhz": 0.05,
                "observation_time_s": 14400,
            },
            "imaging": [
                {"tag": "cont", "imager": "wsclean", "fov_deg": 0.7, "pixels": 8192},
                {
                    "tag": "hi",
                    "imager": "wsclean",
                    "fov_deg": 0.07,
                    "pixels": 512,
                    "spectral_mode": "cube",
                    "wsclean_command": "wsclean -taper-gaussian 6asec",
                },
            ],
        }
    )
    run = resolve_run(config)
    assert run.n_timesteps == 1800
    assert run.grid == (25, 500, 0.05)
    assert run.track_mode == "centred"
    assert run.hour_angle_start_rad == -run.hour_angle_end_rad
    assert run.channel_frequencies_mhz.mean() == pytest.approx(1393.239)
    assert run.geometries["cont"].effective_cell_size_arcsec == pytest.approx(0.3076171875)
    assert run.beam.power_fwhm_deg(1393.239e6) * 60 == pytest.approx(43.6, abs=0.1)
    assert {"centred_track", "wsclean_taper"} <= {check.code for check in run.checks}
    skasim = resolve_run(config, track_mode="skasim_culmination_start")
    assert skasim.hour_angle_start_rad == 0
    assert "centred_track" not in {check.code for check in skasim.checks}


def test_json_round_trip_and_explicit_start(tmp_path):
    imported, checks = import_skasim_config(
        json.dumps(
            {
                "seed": 0,
                "center": "10 -30",
                "observation": {
                    "start_time": "2024-01-21T02:03:00+02:00",
                    "phase_center_dec_deg": None,
                },
                "fits_image": "relative.fits",
                "imaging": {"imager": "wsclean", "fov_deg": 0.2, "local_rms": False},
            }
        ),
        base_dir=tmp_path,
    )
    assert imported.seed == 0
    assert imported.observation.start_time == datetime(2024, 1, 21, 0, 3)
    assert {"legacy_sky_field", "missing_model_file", "numeric_center_ra_hours"} <= {
        check.code for check in checks
    }
    run = resolve_run(imported)
    assert run.track_mode == "explicit_start"
    assert run.start_time == imported.observation.start_time
    assert run.center.ra.deg == pytest.approx(150)
    assert run.hour_angle_start_rad != 0
    assert "centred_track" not in {check.code for check in run.checks}
    exported = export_skasim_config(
        run, extra_flags={"default": "-size 30 30 -j 4 -taper-gaussian 5asec"}
    )
    assert "pixels" not in json.loads(exported)["imaging"][0]
    restored, _ = import_skasim_config(exported, base_dir=tmp_path)
    assert restored.observation.start_time == run.start_time
    assert restored.imaging[0].wsclean_command == "wsclean -taper-gaussian 5asec"
    assert restored.imaging[0].threads == 4
    assert restored.imaging[0].local_rms is False
    assert restored.fits_image == "relative.fits"


@pytest.mark.parametrize("days_ahead", [0, 45, 400, 3000])
def test_future_start_times_do_not_expire(days_ahead):
    """The packaged Earth rotation table ages; planning for next month or next cycle must not."""
    start = (datetime.now(UTC) + timedelta(days=days_ahead)).replace(tzinfo=None, microsecond=0)
    run = resolve_run(
        {
            "telescope": "SKA-MID-AAstar",
            "center": "10h00m00s -30d00m00s",
            "observation": {"start_time": start.isoformat()},
        }
    )
    # Mean sidereal time from the IAU 1982 polynomial, which needs no Earth rotation table.
    days = (start - datetime(2000, 1, 1, 12)) / timedelta(days=1)
    gmst_deg = 280.46061837 + 360.98564736629 * days
    expected = math.remainder(gmst_deg + run.array.lon_deg - 150.0, 360)
    # |UT1 - UTC| stays below 0.9 s, that is 0.004 deg.
    assert math.degrees(run.hour_angle_start_rad) == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize(
    ("config", "match"),
    [
        ('{"observation":{"phase_center_ra_deg":0}}', 'top-level "center"'),
        ('{"imaging":{"mystery":12}}', "extra_forbidden"),
        ('{"invalid":true}', "extra_forbidden"),
        ('{"models":[{"type":"spectral_cube","cube":"x","bad":2}]}', "extra_forbidden"),
        ('{"imaging":[{},{}]}', "Duplicate imaging tags"),
        ('{"imaging":{"spectral_mode":"cube"}}', "requires imager"),
        ('{"noise_injection":{"enabled":true}}', "sefd_file is required"),
        (
            '{"models":[{"type":"component_sky_model","catalog":"GLEAM"},'
            '{"type":"component_sky_model","path":"x"}]}',
            "at most one",
        ),
    ],
)
def test_import_rejects_bad_config(config, match):
    with pytest.raises(ValidationError, match=match):
        import_skasim_config(config)


def test_run_checks_band_5_and_wide_taylor():
    run = resolve_run(
        {
            "telescope": "SKA-MID-AAstar",
            "observation": {"frequency_mhz": 6500, "bandwidth_mhz": 2500, "n_channels": 8},
            "models": [
                {
                    "type": "continuum_i_alpha",
                    "stokes_i": "i.fits",
                    "alpha": "a.fits",
                    "reference_frequency_hz": 6.5e9,
                }
            ],
        }
    )
    checks = {check.code: check.severity for check in run.checks}
    assert checks["band5_oskar_dirty"] == checks["wideband_linear_taylor"] == CheckSeverity.WARNING
    assert checks["missing_model_file"] == CheckSeverity.ERROR
    assert json.loads(export_skasim_config(run))["telescope_version"] == run.array.telescope_version


def test_import_cube_fields_are_ignored(tmp_path):
    (tmp_path / "cube.fits").touch()
    _, checks = import_skasim_config(
        '{"models":[{"type":"spectral_cube","cube":"cube.fits","n_channels":4}]}',
        base_dir=tmp_path,
    )
    assert [(check.code, check.field) for check in checks] == [
        ("ignored_cube_field", "models[0].n_channels")
    ]


def test_run_reports_geometry_error_for_the_affected_pass():
    run = resolve_run(
        {
            "imaging": [
                {"tag": "too_small", "cell_size_arcsec": 1e-5},
                {"tag": "valid", "pixels": 1024, "spectral_mode": "continuum"},
            ],
        }
    )
    assert list(run.geometries) == ["valid"]
    errors = [check for check in run.checks if check.severity == CheckSeverity.ERROR]
    assert [(check.code, check.field) for check in errors] == [("image_geometry", "imaging[0]")]
    assert "ignored_wsclean_flags" not in {check.code for check in run.checks}
