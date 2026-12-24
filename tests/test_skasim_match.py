"""The planner against what SKASim 0.5 does with the same config."""

import json

import pytest

from skasim_planner import skasim_adapter as adapter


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
