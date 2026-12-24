import json
import re
import shlex
from io import BytesIO

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.coordinates.name_resolve import NameResolveError
from astropy.io import fits
from astropy.wcs import WCS
from pydantic import ValidationError

from skasim_planner.flags import extra_checks, extra_from_import, parse_extra
from skasim_planner.models import (
    DEMOS,
    InlineSourceInput,
    build_inline_catalogue,
    load_alpha_fits,
    load_continuum_i_alpha,
    load_csv_catalogue,
    load_json_catalogue,
    load_spectral_cube,
    load_stokes_i_fits,
    validate_models,
)
from skasim_planner.presets import (
    CHW,
    CONT,
    LINEF,
    TARGETS,
    ZOOMW,
    parse_center,
    parse_coords,
    resolve_target_name,
)
from skasim_planner.provenance import CheckSeverity as Severity
from skasim_planner.skasim_adapter import resolve_run


def _fits_bytes(
    data,
    *,
    ctypes=("RA---SIN", "DEC--SIN"),
    reference=None,
    steps=None,
    units=None,
    bunit="Jy/pixel",
    rest_freq=None,
):
    wcs = WCS(naxis=len(ctypes))
    wcs.wcs.ctype = ctypes
    wcs.wcs.crval = [150, -30] if reference is None else reference
    wcs.wcs.crpix = [1] * len(ctypes)
    wcs.wcs.cdelt = [-0.001, 0.001] if steps is None else steps
    if units is not None:
        wcs.wcs.cunit = units
    header = wcs.to_header()
    if bunit is not None:
        header["BUNIT"] = bunit
    if rest_freq is not None:
        header["RESTFRQ"] = rest_freq
    buffer = BytesIO()
    fits.PrimaryHDU(np.array(data, dtype=np.float32), header).writeto(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("10h00m00s −30d00m00s", (150, -30)),
        ("10:02:30, -00:12:00", (150.625, -0.2)),
        ("10 02 30 -00 12 00", (150.625, -0.2)),
        ("150.625, -.2", (150.625, -0.2)),
        ("10h02m30s -00°12′00″", (150.625, -0.2)),
        ("24:00:00 10:00:00", None),
        ("10:60:00 00:00:00", None),
        ("40 93", None),
    ],
)
def test_parse_coords(value, expected):
    assert parse_coords(value) == expected


def test_offline_presets_and_online_fallback(monkeypatch):
    assert len(TARGETS) == 39
    assert CONT["LOW"]["full"] == (200, 300)
    assert CONT["MID"]["5a"] == (6550, 3900)
    assert LINEF["HI 21 cm"] == pytest.approx(1420.405752)
    assert ZOOMW[0] == 0.78125
    assert CHW[-1] == 1000
    assert parse_center("NGC_4486").name == "M87"
    assert parse_center("booTES").name == "Boötes"
    assert parse_center("150 -30").source == "coords"
    calls = []

    def from_name(query):
        calls.append(query)
        if query == "online target":
            return SkyCoord(1, 2, unit="deg")
        raise NameResolveError("Name service unavailable")

    monkeypatch.setattr(SkyCoord, "from_name", from_name)
    assert resolve_target_name("demo").source == "list"
    assert resolve_target_name("online target", allow_online=False) is None
    assert not calls
    assert resolve_target_name("online target").source == "sesame"
    assert resolve_target_name("unresolved") is None

    def never(query):
        raise AssertionError(f"{query!r} was looked up online")

    monkeypatch.setattr(SkyCoord, "from_name", never)
    for text in ("", " ", "10h00m00s -95d00m00s", "150.0", "10:00:00"):
        assert resolve_target_name(text) is None
    assert calls == ["online target", "unresolved"]


def test_parse_extra_and_import_round_trip():
    parsed = parse_extra(
        "-weight briggs -0.5 -size 512 512 -mgain 0.8 -j 3.5 -multiscale-scales 0,4,16 "
        "-taper-gaussian 0.1arcmin -minuv-l 1e2 -maxuv-l 1500 -log-file 'run 1.log'"
    )
    assert parsed.managed == ["-weight", "-size"]
    assert parsed.fields == {"mgain": 0.8, "threads": 4, "multiscale_scales": [0, 4, 16]}
    assert (parsed.taper, parsed.minuv, parsed.maxuv) == (6, 100, 1500)
    assert parsed.passthrough[-2:] == ["-log-file", "run 1.log"]
    result = extra_from_import(
        {
            "wsclean_command": "'/path with spaces/wsclean' -taper-gaussian 1arcsec",
            "threads": 4,
            "local_rms": False,
            "multiscale_scales": [0, 8],
            "join_channels": True,
        }
    )
    assert shlex.split(result.cmd) == ["/path with spaces/wsclean"]
    assert result.keep == {"local_rms": False, "join_channels": True}
    assert parse_extra(result.extra).fields == {"threads": 4, "multiscale_scales": [0, 8]}


def test_flag_diagnostics():
    checks = extra_checks(
        [
            {
                "tag": "cube",
                "imager": "wsclean",
                "extra": "-niter 2 -size 64 64 -mgain no -minuv-l -100 "
                "-taper-gaussian 6asec -padding 1.3",
            },
            {"tag": "dirty", "extra": "-j 2"},
            {
                "tag": "clean",
                "imager": "wsclean",
                "local_rms": False,
                "join_channels": False,
                "multiscale": False,
                "auto_threshold": 0.0,
                "auto_mask": 0.0,
            },
        ]
    )
    assert sum(check.code == "invalid_wsclean_flag" for check in checks) == 2
    assert {check.code for check in checks} >= {
        "managed_wsclean_flag",
        "wsclean_taper",
        "mapped_wsclean_fields",
        "ignored_wsclean_flags",
    }
    assert not any(check.field == "imaging[2]" for check in checks)
    assert parse_extra("-file 'unclosed").bad


def test_flags_outside_the_estimates_are_named():
    extra = (
        "-super-weight 2 -maxuvw-m 5000 -nosuchflag 3 -maxuvw-m 6000 "
        "-abs-mem 100 -parallel-gridding 4 -no-update-model-required -gain 0.2 -threshold 1mJy"
    )
    assert parse_extra(extra).not_modelled == ["-super-weight", "-maxuvw-m", "-nosuchflag"]
    for block in ({"extra": extra}, {"wsclean_command": f"wsclean {extra}"}):
        checks = extra_checks([{"tag": "cont", "imager": "wsclean", **block}])
        (check,) = [c for c in checks if c.code == "wsclean_flags_not_in_estimates"]
        assert check.severity == "warning"
        assert "-super-weight, -maxuvw-m, -nosuchflag" in check.message


def test_double_dash_flags_mean_the_same():
    single = '-weight briggs 1 -taper-gaussian 6" -minuv-l 100 -mgain 0.7 -abs-mem 9 -niter 5'
    double = re.sub(r"(^| )-(?=[a-z])", r"\1--", single)
    assert double.startswith("--weight briggs 1 --taper-gaussian")
    assert parse_extra(double) == parse_extra(single)
    commands = [extra_from_import({"wsclean_command": f"wsclean {f}"}) for f in (single, double)]
    assert parse_extra(commands[0].extra) == parse_extra(commands[1].extra)
    assert len(commands[0].overridden) == len(commands[1].overridden) == 3


def test_primary_beam_limit_flag_validation_and_passthrough():
    parsed = parse_extra("-taper-gaussian 6asec -primary-beam-limit 0.1")
    assert parsed.pb_limit == pytest.approx(0.1)
    assert not parsed.bad
    assert "-primary-beam-limit" in parsed.passthrough
    assert "0.1" in parsed.passthrough

    for bad_flag in (
        "-primary-beam-limit 0",
        "-primary-beam-limit 1",
        "-primary-beam-limit -0.1",
        "-primary-beam-limit 1.5",
        "-primary-beam-limit nan",
        "-primary-beam-limit",
    ):
        bad = parse_extra(bad_flag)
        assert bad.pb_limit is None
        assert bad.bad
        checks = extra_checks([{"tag": "cont", "imager": "wsclean", "extra": bad_flag}])
        assert any(c.severity == "error" and c.code == "invalid_wsclean_flag" for c in checks)


def test_inline_sources_and_catalogue_import():
    model = build_inline_catalogue(
        [
            InlineSourceInput(flux_jy=1.0),
            {
                "flux_jy": 2.0,
                "east_offset_arcsec": 10,
                "north_offset_arcsec": -4,
                "major_axis_arcsec": 3,
                "minor_axis_arcsec": 2,
                "pa_deg": 45,
            },
            {"flux_jy": 0.5, "ra_deg": 42, "dec_deg": -21},
        ],
        150,
        -30,
        "My field",
    )
    assert model.path == "models/My_field.json"
    assert model.sources[0].ra == pytest.approx(150)
    source = model.sources[1]
    east, north = SkyCoord(150, -30, unit="deg").spherical_offsets_to(
        SkyCoord(source.ra, source.dec, unit="deg")
    )
    assert (east.arcsec, north.arcsec) == pytest.approx((10, -4))
    assert source.major_axis == 3
    assert model.sources[2].ra == 42
    rows = model.catalogue_json()
    assert load_json_catalogue(json.dumps(rows)).sources == model.sources
    del rows[1]["ref_freq"]
    with pytest.raises(ValueError, match="Source 2 lacks ref_freq"):
        load_json_catalogue(json.dumps(rows))
    rows[1]["ref_freq"] = -1
    with pytest.raises(ValueError, match="Source 2, ref_freq: .*greater than or equal to 0"):
        load_json_catalogue(json.dumps(rows))
    with pytest.raises(ValidationError, match="Gaussian"):
        InlineSourceInput(flux_jy=1, major_axis_arcsec=3)
    multi = validate_models([model, model])[0]
    assert multi.code == "multiple_component_models"
    assert multi.severity == Severity.INFO  # export merges them (merge_catalogues=True)
    assert "merges" in multi.message


def test_csv_aliases_and_bad_rows():
    catalogue = load_csv_catalogue("# header\nRA_deg;dec;flux;alpha;maj;min\n150;-30;0.12;-0.5;2;1")
    source = catalogue.sources[0]
    assert (source.ra, source.dec, source.I) == (150, -30, 0.12)
    assert (source.ref_freq, source.spec_index, source.major_axis) == (1.4e9, -0.5, 2)
    assert catalogue.checks[0].code == "csv_converted"
    with pytest.raises(ValueError, match="row 2"):
        load_csv_catalogue("ra,dec,I\n5,-999,2")


@pytest.mark.parametrize("blank", [np.nan, np.inf])
def test_blank_pixels(blank):
    """Blank borders are normal and count as zero; an image with nothing else is refused."""
    data = np.full((48, 64), blank)
    with pytest.raises(ValueError, match="only blank pixels"):
        load_stokes_i_fits(_fits_bytes(data))
    data[20:30, 20:30] = 2
    assert load_stokes_i_fits(_fits_bytes(data)).data.sum() == 200


def test_blank_pixels_of_integer_images():
    header = fits.getheader(BytesIO(_fits_bytes(np.zeros((48, 64)))))
    header["BLANK"] = -99
    data = np.full((48, 64), -99, dtype=np.int16)

    def load():
        buffer = BytesIO()
        fits.PrimaryHDU(data, header).writeto(buffer)
        return load_stokes_i_fits(buffer.getvalue())

    with pytest.raises(ValueError, match="only blank pixels"):
        load()
    data[0, 0] = 3
    assert load().data.sum() == 3


def test_images_units_wcs_and_footprint():
    stokes = _fits_bytes(np.ones((48, 64)), bunit=None)
    model = load_stokes_i_fits(stokes)
    assert model.spatial_shape == (48, 64)
    assert {check.code for check in model.checks} == {"image_bunit", "non_square_image"}
    alpha = _fits_bytes(np.ones((47, 64)), reference=[151, -30], bunit="Jy")
    model = load_continuum_i_alpha(stokes, alpha, 1.4e9)
    assert {check.code for check in model.checks} >= {"alpha_bunit", "alpha_shape", "alpha_wcs"}
    alpha = load_alpha_fits(_fits_bytes(np.ones((48, 64)), bunit="dimensionless"))
    assert not alpha.checks
    opposite = SkyCoord(330, 30, unit="deg")
    assert "model_footprint" in {check.code for check in validate_models([model], center=opposite)}


@pytest.mark.parametrize("descending", [False, True])
def test_frequency_cubes_and_band_validation(descending):
    shape = (4, 64, 64)
    data = np.broadcast_to(np.arange(4)[:, None, None], shape)
    first, step = (1401.5, -1) if descending else (1398.5, 1)
    raw = _fits_bytes(
        data[None, ...],
        ctypes=("RA---SIN", "DEC--SIN", "FREQ", "STOKES"),
        reference=[150, -30, first, 1],
        steps=[-0.001, 0.001, step, 1],
        units=["deg", "deg", "MHz", ""],
    )
    cube = load_spectral_cube(raw)
    assert cube.data.shape == shape
    np.testing.assert_array_equal(cube.data[:, 0, 0], np.arange(4))
    np.testing.assert_allclose(cube.frequencies_hz, (first + np.arange(4) * step) * 1e6)
    assert cube.frequency_range_hz == pytest.approx((1398e6, 1402e6))
    # With 4 MHz bandwidth, an offset of 0.03 MHz is tolerated but 0.05 MHz is outside.
    assert "cube_outside_band" not in {
        c.code for c in validate_models([cube], frequency_mhz=1400.03, bandwidth_mhz=4)
    }
    # SKASim simulates the part inside the band and stops only when there is none.
    for frequency, severity in ((1400.05, "warning"), (1403.9, "warning"), (1404.1, "error")):
        checks = validate_models([cube], frequency_mhz=frequency, bandwidth_mhz=4)
        assert [c.severity for c in checks if c.code == "cube_outside_band"] == [severity]
    assert "cube_channel_smoothing" in {
        c.code for c in validate_models([cube], channel_width_mhz=2)
    }


def test_permuted_small_cube():
    # FITS axes are frequency, longitude and latitude. NumPy stores the reverse.
    data = np.broadcast_to(np.arange(4)[None, None, :], (32, 64, 4))
    cube = load_spectral_cube(
        _fits_bytes(
            data,
            ctypes=("FREQ", "RA---SIN", "DEC--SIN"),
            reference=[1400e6, 150, -30],
            steps=[1e6, -0.001, 0.001],
            units=["Hz", "deg", "deg"],
        )
    )
    assert cube.data.shape == (4, 32, 64)
    np.testing.assert_array_equal(cube.data[:, 0, 0], np.arange(4))
    assert {check.code for check in cube.checks} == {"cube_spatial_size", "non_square_image"}


@pytest.mark.parametrize("velocity", ["VRAD", "VOPT"])
def test_velocity_cube_preview_and_export_diagnostic(velocity):
    data = np.ones((3, 64, 64))
    kwargs = dict(
        ctypes=("RA---SIN", "DEC--SIN", velocity),
        reference=[150, -30, 0],
        steps=[-0.001, 0.001, 10_000],
        units=["deg", "deg", "m/s"],
    )
    raw = _fits_bytes(data, **kwargs, rest_freq=1.420405752e9)
    cube = load_spectral_cube(raw)
    fraction = np.arange(3) * 10_000 / 299792458
    expected = 1 - fraction if velocity == "VRAD" else 1 / (1 + fraction)
    np.testing.assert_allclose(cube.frequencies_hz, 1.420405752e9 * expected)
    assert cube.checks[-1].code == "cube_velocity_axis"
    with pytest.raises(ValueError, match="RESTFRQ"):
        load_spectral_cube(_fits_bytes(data, **kwargs))


def test_demos_are_deterministic_and_flux_normalized():
    cat, fr, hi = (DEMO() for DEMO in DEMOS.values())
    assert len(cat.sources) == 160
    assert cat.sources == DEMOS["cat"]().sources
    center = SkyCoord(150, -30, unit="deg")
    positions = SkyCoord([s.ra for s in cat.sources], [s.dec for s in cat.sources], unit="deg")
    radii = center.separation(positions).deg
    assert 1.4 < radii.max() <= 1.85
    inner = radii <= 0.55
    assert inner.sum() == 105
    flux = np.array([s.I for s in cat.sources])
    alpha = np.array([s.spec_index for s in cat.sources])
    for mask, lo, hi_flux in [(inner, 8e-4, 0.14), (~inner, 6e-3, 0.22)]:
        assert np.all((lo <= flux[mask]) & (flux[mask] <= hi_flux))
        assert np.any(alpha[mask] >= 0.30) and np.any(alpha[mask] <= -0.7)
    assert np.count_nonzero(alpha >= 0.30) >= 20
    assert np.count_nonzero(flux[inner] >= 0.01) >= 8
    assert all(s.ref_freq == 1.4e9 for s in cat.sources)
    assert fr.data.sum() / 2 < flux.max() < 3 * fr.data.sum()
    assert fr.alpha.data[80, 80] == 0.25
    assert fr.alpha.data.min() < -0.75
    assert fr.data.shape == fr.alpha.data.shape == (160, 160)
    assert fr.data.sum() == pytest.approx(0.085)
    assert hi.data.shape == (128, 64, 64)
    np.testing.assert_array_equal(hi.data, DEMOS["hi"]().data)
    integrated = hi.data.sum() * 25e3 * (299792458 / 1000) / hi.frequencies_hz.mean()
    assert integrated == pytest.approx(2.0)
    run = resolve_run(
        {
            "telescope": "SKA-MID-AAstar",
            "center": "10h -30d",
            "observation": {"frequency_mhz": 1393.239, "bandwidth_mhz": 25, "n_channels": 500},
            "imaging": {"imager": "wsclean", "fov_deg": 0.7},
            "models": [{"type": "spectral_cube", "cube": hi.path}],
        },
        models=[cat, fr, hi],
    )
    assert run.spectral_modes["default"] == "cube"
    assert "missing_model_file" not in {check.code for check in run.checks}


def test_run_loads_local_models_and_checks_bunit(tmp_path):
    path = tmp_path / "image.fits"
    path.write_bytes(_fits_bytes(np.ones((64, 64)), bunit="K"))
    run = resolve_run(
        {
            "models": [{"type": "static_stokes_maps", "stokes_i": path.name}],
        },
        base_dir=tmp_path,
    )
    assert run.models == ()
    error = next(check for check in run.checks if check.code == "model_load_error")
    assert "image.fits is in K" in error.message
    assert "missing_model_file" not in {check.code for check in run.checks}


def test_alpha_wcs_uses_celestial_transform():
    image = _fits_bytes(np.ones((8, 8)))

    def alpha(shift):
        hdu = fits.PrimaryHDU.readfrom(BytesIO(image))
        hdu.header["DATE-OBS"] = "2020-01-01"
        hdu.header["BUNIT"] = ""
        for ax in [1, 2]:
            hdu.header[f"CD{ax}_{ax}"] = hdu.header.pop(f"CDELT{ax}")
        hdu.header["CRVAL1"] += shift
        data = BytesIO()
        hdu.writeto(data)
        return data.getvalue()

    for shift, mismatch in [(1e-12, False), (0.001, True)]:
        model = load_continuum_i_alpha(image, alpha(shift), 1.4e9)
        assert any(c.code == "alpha_wcs" for c in model.checks) == mismatch


def test_4d_degenerate_fits_comp_image_and_ra0_wrap():
    from types import SimpleNamespace

    from skasim_planner.estimate.smearing import model_detectability

    # 1. Standard WSClean / CASA 4D (STOKES, FREQ, DEC, RA) = (1, 1, 64, 64) FITS image
    wcs4 = WCS(naxis=4)
    wcs4.wcs.ctype = ["RA---SIN", "DEC--SIN", "FREQ", "STOKES"]
    wcs4.wcs.crval = [150.0, -30.0, 1.4e9, 1.0]
    wcs4.wcs.crpix = [32.5, 32.5, 1.0, 1.0]
    wcs4.wcs.cdelt = [-0.5 / 3600.0, 0.5 / 3600.0, 1.0e8, 1.0]
    arr4 = np.zeros((1, 1, 64, 64), dtype=np.float32)
    arr4[0, 0, 32, 32] = 1.25
    hdr4 = wcs4.to_header()
    hdr4["BUNIT"] = "Jy/pixel"
    buf4 = BytesIO()
    fits.PrimaryHDU(arr4, hdr4).writeto(buf4)

    desc4 = load_stokes_i_fits(buf4.getvalue(), name="wsclean_4d.fits")
    assert desc4.spatial_shape == (64, 64)
    assert float(desc4.data.sum()) == pytest.approx(1.25)

    # 2. CompImageHDU (.fits.fz) with empty PrimaryHDU
    buf_fz = BytesIO()
    hdul_fz = fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.CompImageHDU(data=arr4[0, 0], header=desc4.wcs.to_header()),
        ]
    )
    hdul_fz[1].header["BUNIT"] = "Jy/pixel"
    hdul_fz.writeto(buf_fz)
    desc_fz = load_stokes_i_fits(buf_fz.getvalue(), name="compressed.fits.fz")
    assert desc_fz.spatial_shape == (64, 64)

    # 3. Single-pixel 1.25 Jy point source detectability with 5" restoring beam on 0.5" pixels:
    # must give ~1.25 Jy/beam (not ~142 Jy/beam) and larger_than_las=False.
    run = resolve_run(
        {
            "telescope": "SKA-MID-AAstar",
            "center": "10h00m00s -30d00m00s",
            "observation": {"frequency_mhz": 1400.0, "bandwidth_mhz": 20.0, "n_channels": 4},
            "imaging": [{"tag": "cont", "imager": "wsclean", "fov_deg": 0.1}],
        }
    )
    psf5 = SimpleNamespace(maj_arcsec=5.0, min_arcsec=5.0, pa_deg=0.0)
    det = model_detectability(desc4, run, "cont", psf5, 20.0, 1e-4, 2e-4)
    assert det.peak_jy_per_beam == pytest.approx(1.25, rel=0.03)
    assert det.larger_than_las is False

    # 4. Catalogue straddling RA = 0h / 360 deg resolves phase centre near RA = 0 deg (not 180 deg)
    cat_ra0 = load_csv_catalogue("ra,dec,I\n359.8,-30.0,1.0\n0.2,-30.0,1.0\n")
    run_ra0 = resolve_run(
        {
            "telescope": "SKA-MID-AAstar",
            "observation": {"frequency_mhz": 1400.0, "bandwidth_mhz": 20.0, "n_channels": 4},
            "imaging": [{"tag": "cont", "imager": "wsclean", "fov_deg": 1.0}],
        },
        models=[cat_ra0],
    )
    ra_resolved = float(run_ra0.center.ra.deg) % 360.0
    assert min(ra_resolved, 360.0 - ra_resolved) < 0.05


def test_every_continuum_preset_fits_inside_a_receiver_band():
    from skasim_planner.registry import BANDS

    assert set(CONT) <= set(BANDS)
    for inst, table in CONT.items():
        for band_id, (freq, bw) in table.items():
            lo, hi = freq - bw / 2, freq + bw / 2
            assert any(b.lo_mhz <= lo and hi <= b.hi_mhz for b in BANDS[inst]), (inst, band_id)
    # Wideband continuum defaults, not narrow line setups (VLA L must be the full 1 GHz).
    assert CONT["VLA"]["L"] == (1500, 1000)
    assert CONT["e-MERLIN"]["L"] == (1510, 512)
    for inst in ("ATCA", "ALMA", "SMA", "CARMA"):
        assert min(bw for _, bw in CONT[inst].values()) >= 2000
