"""The planner against what SKASim 0.5 does with the same config."""

import json

import pytest

from skasim_planner import skasim_adapter as adapter
from skasim_planner.models import load_json_catalogue


def _config(**fields):
    return {
        "telescope": "SKA-MID-AAstar",
        "observation": {"frequency_mhz": 1400, "bandwidth_mhz": 100, "n_channels": 8},
        "imaging": [{"tag": "cont", "imager": "wsclean", "fov_deg": 0.5, "pixels": 512}],
        **fields,
    }


def _codes(config, **kwargs):
    return {check.code: check for check in adapter.resolve_run(config, **kwargs).checks}


@pytest.mark.parametrize("version", ["dutch", "ilt"])
def test_lofar_export_names_no_configuration(version):
    """Karabo has one LOFAR telescope and stops when a version is given."""
    config = _config(telescope="LOFAR", telescope_version=version, center="10h00m00s +50d00m00s")
    exported = json.loads(adapter.export_skasim_config(config))
    assert exported["telescope"] == "LOFAR"
    assert "telescope_version" not in exported
    check = _codes(config)["skasim_other_layout"]
    assert check.severity is adapter.Severity.WARNING
    # The exported file can be opened again.
    assert adapter.resolve_run(exported).array.label == "LOFAR Dutch"


def test_other_exports_keep_their_configuration():
    config = _config(telescope="VLA", telescope_version="a", center="10h00m00s +20d00m00s")
    assert json.loads(adapter.export_skasim_config(config))["telescope_version"] == "a"
    assert not {"skasim_other_layout", "skasim_no_layout"} & set(_codes(config))


def test_emerlin_cannot_be_simulated_yet():
    config = _config(telescope="e-MERLIN", center="10h00m00s +50d00m00s")
    assert "Karabo 0.36.0 has no station layout" in _codes(config)["skasim_no_layout"].message


def _catalogue(*ra):
    row = {"dec": -30.0, "I": 1.0, "Q": 0, "U": 0, "V": 0, "ref_freq": 1.4e9, "spec_index": 0}
    row |= {"rot_meas": 0, "major_axis": 0, "minor_axis": 0, "pa": 0}
    row |= {"true_redshift": 0, "obs_redshift": 0}
    return [{"ra": value, **row} for value in ra]


def test_missing_phase_centre_across_ra_zero():
    """SKASim averages 359.9 and 0.1 to 180 deg."""
    model = load_json_catalogue(json.dumps(_catalogue(359.9, 0.1)))
    check = _codes(_config(), models=[model])["skasim_phase_center"]
    assert "(180.0000°, -30.0000°)" in check.message
    with_center = _config(center="00h00m00s -30d00m00s")
    assert "skasim_phase_center" not in _codes(with_center, models=[model])
    elsewhere = load_json_catalogue(json.dumps(_catalogue(149.9, 150.1)))
    assert "skasim_phase_center" not in _codes(_config(), models=[elsewhere])


def test_catalogue_with_one_source_per_line():
    rows = _catalogue(150.0, 150.1)
    lines = "\n".join(json.dumps(row) for row in rows) + "\n"
    model = load_json_catalogue(lines)
    assert not model.converted  # SKASim reads the file as it is
    assert model.sources == load_json_catalogue(json.dumps(rows)).sources
    assert load_json_catalogue(lines.encode()).sources == model.sources
    with pytest.raises(json.JSONDecodeError, match="line 3 column 1"):
        load_json_catalogue('[\n{"ra": 1},\n')
