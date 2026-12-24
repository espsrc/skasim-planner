"""Unit and API tests for the demo field declination choice and synthetic background sources."""

from __future__ import annotations

import io
import json
import math
import time
import zipfile

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from fastapi.testclient import TestClient

from skasim_planner.api import create_app
from skasim_planner.estimate.primary_beam import resolve_primary_beam
from skasim_planner.models import (
    EXTENDED_MORPHOLOGY_PROBS,
    MAX_BACKGROUND_HOSTS,
    S_FLOOR_JY,
    S_MAX_JY,
    differential_counts_per_sr,
    flux_limit_for_density_deg2,
    flux_limit_for_density_sr,
    generate_background_catalogue,
    integral_counts_per_deg2,
    integral_counts_per_sr,
)
from skasim_planner.skasim_adapter import resolve_run


def _galaxies(result):
    rows = result.descriptor.sources
    start = 0
    for kind in result.galaxy_types:
        count = {"fr_i": 5, "fr_ii": 5, "bent": 7}.get(kind, 1)
        yield kind, rows[start : start + count]
        start += count
    assert start == len(rows)


def test_integral_counts_match_matthews2021_benchmarks():
    """1.4 GHz integral counts match Matthews+2021 values (+-3%) and direct quadrature."""
    n_10u = integral_counts_per_deg2(10e-6)
    n_100u = integral_counts_per_deg2(100e-6)
    n_1m = integral_counts_per_deg2(1e-3)
    n_10m = integral_counts_per_deg2(10e-3)
    assert n_10u > n_100u > n_1m > n_10m > 0
    # DEEP2 reports ~1.63e4 deg^-2 above 10 uJy at 1.266 GHz (~1.58e4 deg^-2 at 1.4 GHz).
    assert n_10u == pytest.approx(15_832.0, rel=0.03)
    assert n_100u == pytest.approx(973.0, rel=0.03)
    assert n_1m == pytest.approx(81.86, rel=0.03)
    assert n_10m == pytest.approx(16.78, rel=0.03)

    # Quadrature check: int_{S_min}^{1 Jy} n(S) dS = int_{ln S_min}^{0} S n(S) d(ln S).
    deg2_per_sr = (180.0 / math.pi) ** 2
    for s_min in (1e-6, 10e-6, 100e-6, 1e-3, 10e-3):
        u = np.linspace(math.log(s_min), math.log(S_MAX_JY), 40_001)
        s = np.exp(u)
        integrand = s * differential_counts_per_sr(s)
        quad_deg2 = float(0.5 * np.sum((integrand[:-1] + integrand[1:]) * np.diff(u))) / deg2_per_sr
        assert integral_counts_per_deg2(s_min) == pytest.approx(quad_deg2, rel=1e-5)


def test_background_integer_parameter_validation():
    """n_sources and seed reject bools and accept NumPy integer scalars."""
    base_kw = dict(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        pb_fwhm_deg=1.0,
        pb_fraction=0.25,
    )
    for bad_n in (True, False, 10.5):
        with pytest.raises(ValueError, match="n_sources"):
            generate_background_catalogue(**base_kw, n_sources=bad_n, seed=1)  # type: ignore[arg-type]
    for bad_seed in (True, False, 1.5, -1):
        with pytest.raises(ValueError, match="seed"):
            generate_background_catalogue(**base_kw, n_sources=50, seed=bad_seed)  # type: ignore[arg-type]

    res = generate_background_catalogue(
        **base_kw,
        n_sources=np.int64(50),  # type: ignore[arg-type]
        seed=np.int32(3),  # type: ignore[arg-type]
    )
    assert res.n_sources == 50
    assert type(res.n_requested) is int
    assert type(res.seed) is int and res.seed == 3


def test_background_deterministic_seed_and_realizations():
    kw = dict(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1393.24,
        pb_fwhm_deg=0.95,
        pb_fraction=0.25,
        n_sources=300,
    )
    r1a = generate_background_catalogue(**kw, seed=2)
    r1b = generate_background_catalogue(**kw, seed=2)
    r2 = generate_background_catalogue(**kw, seed=3)

    assert r1a.n_sources == 300
    assert r1a.n_extended > 0
    assert r1a.descriptor.catalogue_json() == r1b.descriptor.catalogue_json()
    assert r1a.descriptor.description == r1b.descriptor.description
    assert r1a.descriptor.catalogue_json() != r2.descriptor.catalogue_json()
    # Deterministic S_min depends only on area and count, not seed.
    assert r1a.s_min_1400_jy == pytest.approx(r2.s_min_1400_jy, rel=1e-12)


@pytest.mark.parametrize("n_sources", [100, 300, 1000])
def test_background_count_and_positions_inside_field(n_sources):
    ra0, dec0 = 359.9, -80.0
    pb_fwhm_deg = 1.2
    pb_fraction = 0.5
    res = generate_background_catalogue(
        center_ra_deg=ra0,
        center_dec_deg=dec0,
        frequency_mhz=1400.0,
        pb_fwhm_deg=pb_fwhm_deg,
        pb_fraction=pb_fraction,
        n_sources=n_sources,
        seed=1,
    )
    groups = list(_galaxies(res))
    srcs = [rows[0] for _, rows in groups]
    assert len(srcs) == n_sources
    center = SkyCoord(ra0, dec0, unit="deg")
    coords = SkyCoord([s.ra for s in srcs], [s.dec for s in srcs], unit="deg")
    seps_deg = center.separation(coords).deg
    radius_deg = 0.5 * pb_fraction * pb_fwhm_deg
    assert float(seps_deg.max()) <= radius_deg + 1e-9
    # Uniform cap has median radius ~ R / sqrt(2) (within sampling tolerance).
    assert abs(float(np.median(seps_deg)) / radius_deg - math.sqrt(0.5)) < 0.12
    # Elliptical Gaussian constraints and flux range.
    for _, rows in groups:
        assert res.s_min_1400_jy * (1 - 1e-4) <= sum(s.I for s in rows) <= S_MAX_JY
    for s in res.descriptor.sources:
        assert 0.0 <= s.ra < 360.0
        assert -90.0 <= s.dec <= 90.0
        assert s.I > 0
        assert 0.0 <= s.minor_axis <= s.major_axis
        assert 0.0 <= s.pa <= 180.0


def test_background_s_min_area_relation_and_exact_inversion():
    """Larger field area gives strictly brighter S_min, and N(>S_min) * Omega == n_sources."""
    small = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        pb_fwhm_deg=1.0,
        pb_fraction=0.1,
        n_sources=300,
        seed=1,
    )
    medium = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        pb_fwhm_deg=1.0,
        pb_fraction=0.5,
        n_sources=300,
        seed=1,
    )
    large = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        pb_fwhm_deg=1.0,
        pb_fraction=1.0,
        n_sources=300,
        seed=1,
    )
    assert small.s_min_1400_jy < medium.s_min_1400_jy < large.s_min_1400_jy < S_MAX_JY
    for res in (small, medium, large):
        omega_sr = 2.0 * math.pi * (1.0 - math.cos(math.radians(res.field_diameter_deg / 2.0)))
        expected_n = integral_counts_per_sr(res.s_min_1400_jy) * omega_sr
        assert expected_n == pytest.approx(res.n_sources, rel=1e-9)
        assert flux_limit_for_density_sr(res.n_sources / omega_sr) == pytest.approx(
            res.s_min_1400_jy, rel=1e-12
        )


def test_background_frequency_scaling_and_sizes():
    base = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        pb_fwhm_deg=1.0,
        pb_fraction=0.25,
        n_sources=300,
        seed=4,
    )
    low = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=150.0,
        pb_fwhm_deg=1.0,
        pb_fraction=0.25,
        n_sources=300,
        seed=4,
    )
    high = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=5000.0,
        pb_fwhm_deg=1.0,
        pb_fraction=0.25,
        n_sources=300,
        seed=4,
    )
    for s0, s_lo, s_hi in zip(
        base.descriptor.sources,
        low.descriptor.sources,
        high.descriptor.sources,
        strict=True,
    ):
        assert s0.spec_index == s_lo.spec_index == s_hi.spec_index
        assert s_lo.ref_freq == pytest.approx(150e6)
        assert s_hi.ref_freq == pytest.approx(5000e6)
        assert s_lo.I == pytest.approx(s0.I * (150.0 / 1400.0) ** s0.spec_index, rel=1e-4)
        assert s_hi.I == pytest.approx(s0.I * (5000.0 / 1400.0) ** s0.spec_index, rel=1e-4)

    # Check spectral index distribution roughly N(-0.7, 0.2) (widened slightly by flat cores
    # and steep lobes) and sub-arcsecond faint-end sizes.
    alphas = np.array([s.spec_index for s in base.descriptor.sources])
    assert -0.78 < float(alphas.mean()) < -0.62
    assert 0.15 < float(alphas.std()) < 0.28
    assert 0.35 < base.median_major_arcsec < 0.75
    assert base.frac_below_0p5_arcsec > 0.30
    assert base.frac_below_1p0_arcsec > 0.70


def test_extended_hosts_conserve_counts_and_change_lobe_contrast():
    kw = dict(
        center_ra_deg=359.99,
        center_dec_deg=89.9,
        pb_fwhm_deg=2,
        pb_fraction=0.5,
        n_sources=1000,
        seed=3,
    )
    legacy = generate_background_catalogue(**kw, frequency_mhz=1400, extended_agn=False)
    low = generate_background_catalogue(**kw, frequency_mhz=150)
    high = generate_background_catalogue(**kw, frequency_mhz=9200)
    mid = generate_background_catalogue(**kw, frequency_mhz=1400)
    sfg_singles = [
        (original, rows[0])
        for original, (kind, rows) in zip(legacy.descriptor.sources, _galaxies(mid), strict=True)
        if kind == "sfg"
    ]
    assert sfg_singles and all(original == row for original, row in sfg_singles)
    compact_singles = [
        (original, rows[0])
        for original, (kind, rows) in zip(legacy.descriptor.sources, _galaxies(mid), strict=True)
        if kind == "compact"
    ]
    assert compact_singles
    for original, row in compact_singles:
        assert (row.ra, row.dec, row.I, row.spec_index, row.pa) == (
            original.ra,
            original.dec,
            original.I,
            original.spec_index,
            original.pa,
        )
    # Rows pinned for RNG draw order (positions, fluxes, spectra, PAs unchanged; SFG sizes).
    for i, expected in (
        (0, (127.262798521, 89.862544891, 0.000145204, -0.477, 0.4766, 0.2101, 40.7)),
        (499, (284.622672873, 89.634541458, 0.000137357, -0.862, 0.5754, 0.3178, 160.9)),
        (999, (351.508787050, 89.573140399, 0.000272459, -0.502, 0.8871, 0.2971, 125.3)),
    ):
        s = legacy.descriptor.sources[i]
        got = (s.ra, s.dec, s.I, s.spec_index, s.major_axis, s.minor_axis, s.pa)
        assert got == pytest.approx(expected, rel=1e-9)
    assert "extended" not in legacy.descriptor.description
    assert "components" not in legacy.descriptor.description
    # Size statistics are per host: extended hosts contribute their largest extent.
    sizes = []
    for _, rows in _galaxies(mid):
        if len(rows) == 1:
            sizes.append(rows[0].major_axis)
        else:
            pos = SkyCoord([s.ra for s in rows], [s.dec for s in rows], unit="deg")
            sizes.append(max(pos.separation(p).arcsec.max() for p in pos))
    assert mid.median_major_arcsec == pytest.approx(np.median(sizes), abs=1e-3)
    assert mid.frac_below_1p0_arcsec == pytest.approx(np.mean(np.array(sizes) < 1), abs=2e-3)
    assert low.galaxy_types == high.galaxy_types
    assert {"fr_i", "fr_ii", "bent"} <= set(low.galaxy_types)
    assert 0 < low.n_extended < 0.15 * low.n_sources
    for original, (kind, lo), (_, hi) in zip(
        legacy.descriptor.sources, _galaxies(low), _galaxies(high), strict=True
    ):
        assert (lo[0].ra, lo[0].dec) == (original.ra, original.dec)
        for group in (lo, hi):
            recovered = sum(s.I * (1.4e9 / s.ref_freq) ** s.spec_index for s in group)
            assert recovered == pytest.approx(original.I, rel=1e-5, abs=0)
        if len(lo) == 1:
            continue
        assert lo[0].major_axis == 0 and -0.3 <= lo[0].spec_index <= 0
        low_ratio = sum(s.I for s in lo[1:]) / lo[0].I
        high_ratio = sum(s.I for s in hi[1:]) / hi[0].I
        assert low_ratio > 5 and low_ratio > 8 * high_ratio
        if kind == "bent":
            for arm in (lo[1:4], lo[4:]):
                assert arm[0].spec_index > arm[1].spec_index > arm[2].spec_index
                assert len({round(s.pa, 2) for s in arm}) == 3


def test_agn_incidence_increases_with_flux():
    from skasim_planner.models.background import _draw_populations

    flux = np.repeat([1e-5, 1e-4, 1e-3, 1e-2], 10000)
    classes = _draw_populations(flux, np.random.default_rng(42)).reshape(4, -1)
    np.testing.assert_allclose((classes != "sfg").mean(axis=1), [0.10, 0.40, 0.75, 0.95], atol=0.02)
    extended = np.isin(classes, ["fr_i", "fr_ii", "bent"])
    assert extended.sum() / (classes != "sfg").sum() == pytest.approx(0.14, abs=0.01)

    # Extended AGN morphology split: FR II slightly more common than FR I, bent ~8%.
    ext_classes = classes[extended]
    n_ext = ext_classes.size
    frac_fri = float((ext_classes == "fr_i").sum() / n_ext)
    frac_frii = float((ext_classes == "fr_ii").sum() / n_ext)
    frac_bent = float((ext_classes == "bent").sum() / n_ext)
    assert EXTENDED_MORPHOLOGY_PROBS == (0.45, 0.47, 0.08)
    assert frac_fri == pytest.approx(0.45, abs=0.025)
    assert frac_frii == pytest.approx(0.47, abs=0.025)
    assert frac_bent == pytest.approx(0.08, abs=0.015)
    assert frac_frii > frac_fri


def test_background_generation_performance():
    t0 = time.perf_counter()
    res = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1393.24,
        pb_fwhm_deg=0.95,
        pb_fraction=1.0,
        n_sources=1000,
        seed=1,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    assert res.n_sources == 1000
    assert 1000 < len(res.descriptor.sources) <= 1000 + 6 * res.n_extended
    assert elapsed_ms < 100.0


def test_api_demo_field_declinations_and_background_end_to_end():
    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        default = client.get("/api/presets").json()["default_state"]
        default["config"]["observation"]["observation_time_s"] = 1800

        # 1. Load demo field at a northern declination (e.g. +50 deg for e-MERLIN / LOFAR).
        demos = client.post(
            "/api/models/demos",
            json={"center_ra_deg": 150.0, "center_dec_deg": 50.0},
        )
        assert demos.status_code == 200, demos.text
        dbody = demos.json()
        sid = dbody["session_id"]
        assert len(dbody["models"]) == 3
        for m in dbody["models"]:
            assert m["demo"] is True
            assert abs(m["center_dec_deg"] - 50.0) < 0.5
            assert abs(m["center_ra_deg"] - 150.0) < 0.5

        # 2. Add synthetic background sources around the current phase centre.
        bg1 = client.post(
            "/api/models/background",
            json={
                "session_id": sid,
                "extended_agn": False,
                "pb_fraction": 0.1,
                "n_sources": 300,
                "seed": 1,
                "config": default["config"],
                "beam_model": "physical",
            },
        )
        assert bg1.status_code == 200, bg1.text
        b1 = bg1.json()
        assert b1["session_id"] == sid
        model = b1["model"]
        assert model["model_id"] == "synthetic_background"
        assert model["kind"] == "component_sky_model"
        assert model["demo"] is False
        assert model["n_sources"] == 300
        assert b1["summary"]["n_extended"] == 0
        assert b1["summary"]["n_galaxies"] == b1["summary"]["n_components"] == 300
        assert model["size_token"] == "300 src"
        assert "extended" not in model["description"]
        assert "Synthetic background" in model["name"]
        assert "Matthews" in model["name"]
        assert model["description"] and "seed 1" in model["description"]
        assert abs(model["center_dec_deg"] - (-30.0)) < 0.1

        # 3. Calling /models/background again replaces the synthetic background in place.
        bg2 = client.post(
            "/api/models/background",
            json={
                "session_id": sid,
                "pb_fraction": 1.0,
                "n_sources": 1000,
                "seed": 2,
                "config": default["config"],
                "beam_model": "physical",
            },
        )
        assert bg2.status_code == 200, bg2.text
        b2 = bg2.json()
        assert b2["model"]["model_id"] == "synthetic_background"
        assert b2["summary"]["n_sources"] == b2["summary"]["n_galaxies"] == 1000
        n_components = b2["summary"]["n_components"]
        assert b2["model"]["n_sources"] == n_components > 1000
        assert b2["summary"]["n_extended"] > 0
        assert b2["model"]["size_token"] == f"{n_components} components"
        assert b2["summary"]["s_min_1400_jy"] > b1["summary"]["s_min_1400_jy"]

        # 4. Reloading demo field at -30 deg keeps the synthetic background intact.
        demos2 = client.post(
            "/api/models/demos",
            json={"session_id": sid, "center_ra_deg": 150.0, "center_dec_deg": -30.0},
        )
        assert demos2.status_code == 200
        cat_dl = client.get(
            "/api/models/synthetic_background/catalogue", params={"session_id": sid}
        )
        assert cat_dl.status_code == 200
        assert len(cat_dl.json()) == n_components

        # 5. Export bundle and preview work with 1000 background sources.
        exp = client.post(
            "/api/config/export",
            json={
                "session_id": sid,
                "model_ids": ["synthetic_background"],
                "config": default["config"],
                "extra_flags": default["extra_flags"],
            },
        )
        assert exp.status_code == 200, exp.text
        cfg_out = json.loads(exp.json()["json"])
        assert cfg_out["models"] == [
            {"type": "component_sky_model", "path": "models/synthetic_background.json"}
        ]
        bundle = client.post(
            "/api/config/bundle",
            json={
                "session_id": sid,
                "model_ids": ["synthetic_background"],
                "config": default["config"],
                "extra_flags": default["extra_flags"],
                "folder": "bg-plan",
            },
        )
        assert bundle.status_code == 200
        with zipfile.ZipFile(io.BytesIO(bundle.content)) as zf:
            rows = json.loads(zf.read("bg-plan/models/synthetic_background.json"))
            assert rows == cat_dl.json()
            assert sum(s["major_axis"] == 0 for s in rows) == b2["summary"]["n_extended"]

        # Merged export with demo_catalogue + synthetic_background -> combined_catalogue.json.
        exp_merged = client.post(
            "/api/config/export",
            json={
                "session_id": sid,
                "model_ids": ["demo_catalogue", "synthetic_background"],
                "config": default["config"],
                "extra_flags": default["extra_flags"],
            },
        )
        assert exp_merged.status_code == 200, exp_merged.text
        assert exp_merged.json()["component_catalogue_count"] == 2
        assert "models/combined_catalogue.json" in exp_merged.json()["catalogues"]
        assert (
            len(exp_merged.json()["catalogues"]["models/combined_catalogue.json"])
            == n_components + 160
        )

        # Estimate + preview with 1000 background sources.
        req = {
            "config": default["config"],
            "active_tag": "cont",
            "session_id": sid,
            "model_ids": ["synthetic_background"],
            "extra_flags": default["extra_flags"],
        }
        est = client.post("/api/estimate", json=req)
        assert est.status_code == 200, est.text
        assert len(est.json()["detectability"]) == 1
        assert est.json()["detectability"][0]["apparent_flux_jy"] > 0

        prev = client.post(
            "/api/preview", json={**req, "view": "restored", "size": 256, "zoom": 1.0}
        )
        assert prev.status_code == 200, prev.text
        arr = np.frombuffer(prev.content, dtype=np.float32)
        assert arr.size == 256 * 256 and np.all(np.isfinite(arr)) and float(arr.max()) > 0


def test_background_flux_floor_binds_emerlin_10pct_and_not_mid_100pct():
    """1 uJy floor binds on e-MERLIN 10% PB / 300 src, but not on SKA-MID 100% PB / 300 src."""
    emerlin_cfg = {
        "telescope": "e-MERLIN",
        "center": "10h00m00.00s +50d00m00.0s",
        "observation": {
            "frequency_mhz": 1510.0,
            "bandwidth_mhz": 512.0,
            "n_channels": 64,
            "observation_time_s": 3600,
        },
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.36,
                "pixels": 1024,
            }
        ],
    }
    mid_cfg = {
        "telescope": "SKA-MID-AAstar",
        "telescope_version": "ska-ost-array-config-2.3.1",
        "center": "10h00m00.00s -30d00m00.0s",
        "observation": {
            "frequency_mhz": 1393.24,
            "bandwidth_mhz": 25.0,
            "channel_width_mhz": 0.05,
            "observation_time_s": 3600,
        },
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.7,
                "pixels": 1024,
            }
        ],
    }
    em_run = resolve_run(emerlin_cfg)
    em_pb = float(resolve_primary_beam(em_run).fwhm_deg(1510.0e6))
    em_res = generate_background_catalogue(
        center_ra_deg=float(em_run.center.ra.deg),
        center_dec_deg=float(em_run.center.dec.deg),
        frequency_mhz=1510.0,
        pb_fwhm_deg=em_pb,
        pb_fraction=0.1,
        n_sources=300,
        seed=1,
    )
    assert em_res.floor_hit is True
    assert em_res.s_min_1400_jy == pytest.approx(S_FLOOR_JY, rel=1e-12)
    assert em_res.n_requested == 300
    assert 1 <= em_res.n_sources < 300
    assert len(list(_galaxies(em_res))) == em_res.n_sources
    expected_n = int(
        math.floor(integral_counts_per_deg2(S_FLOOR_JY) * em_res.solid_angle_deg2 + 0.5)
    )
    assert em_res.n_sources == expected_n
    assert "flux floor 1 µJy reached" in em_res.message
    assert "for 300" in em_res.message
    # Reconstructed 1.4 GHz flux of every drawn source must respect the 1 uJy floor.
    for _, rows in _galaxies(em_res):
        s_14 = sum(src.I / ((1510.0 / 1400.0) ** src.spec_index) for src in rows)
        assert s_14 >= S_FLOOR_JY * (1.0 - 1e-4)

    mid_run = resolve_run(mid_cfg)
    mid_pb = float(resolve_primary_beam(mid_run).fwhm_deg(1393.24e6))
    mid_res = generate_background_catalogue(
        center_ra_deg=float(mid_run.center.ra.deg),
        center_dec_deg=float(mid_run.center.dec.deg),
        frequency_mhz=1393.24,
        pb_fwhm_deg=mid_pb,
        pb_fraction=1.0,
        n_sources=300,
        seed=1,
    )
    assert mid_res.floor_hit is False
    assert mid_res.n_sources == 300
    assert mid_res.n_requested == 300
    assert len(list(_galaxies(mid_res))) == 300
    assert mid_res.s_min_1400_jy > S_FLOOR_JY


def test_background_flux_floor_boundary_and_api():
    """Expected count >= 0.5 yields >= 1 source; < 0.5 yields 0 with clear message & API fields."""
    n_per_sr = integral_counts_per_sr(S_FLOOR_JY)

    def diam_for_expected(target_n: float) -> float:
        omega = target_n / n_per_sr
        radius_rad = math.acos(1.0 - omega / (2.0 * math.pi))
        return 2.0 * math.degrees(radius_rad)

    # Just above 0.5 expected -> must generate 1 source (margin 1e-4: the cap solid angle of a
    # field this small loses ~1e-6 relative precision through cos/acos).
    res_half = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        pb_fwhm_deg=diam_for_expected(0.5 + 1e-4),
        pb_fraction=1.0,
        n_sources=300,
        seed=1,
    )
    assert res_half.floor_hit is True
    assert res_half.n_sources == 1
    assert res_half.s_min_1400_jy == pytest.approx(S_FLOOR_JY)
    assert len(res_half.descriptor.sources) == 1

    # 0.2 expected (< 0.5) -> 0 sources and clear message.
    res_zero = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        pb_fwhm_deg=diam_for_expected(0.2),
        pb_fraction=1.0,
        n_sources=300,
        seed=1,
    )
    assert res_zero.floor_hit is True
    assert res_zero.n_sources == 0
    assert res_zero.s_min_1400_jy == pytest.approx(S_FLOOR_JY)
    assert len(res_zero.descriptor.sources) == 0
    assert "0 sources" in res_zero.message
    assert "flux floor 1 µJy reached" in res_zero.message

    # API response carries actual count, S_min, floor_hit, and handles 0-source floor cleanly.
    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        # e-MERLIN 10% / 300 via API -> floor binds.
        r_em = client.post(
            "/api/models/background",
            json={
                "center_ra_deg": 150.0,
                "center_dec_deg": 50.0,
                "frequency_mhz": 1510.0,
                "pb_fwhm_deg": 0.2477,
                "pb_fraction": 0.1,
                "n_sources": 300,
                "seed": 1,
            },
        )
        assert r_em.status_code == 200, r_em.text
        body_em = r_em.json()
        sid = body_em["session_id"]
        assert body_em["summary"]["floor_hit"] is True
        assert body_em["summary"]["s_min_1400_jy"] == pytest.approx(S_FLOOR_JY)
        assert body_em["summary"]["n_requested"] == 300
        assert 1 <= body_em["summary"]["n_sources"] < 300
        assert body_em["model"]["n_sources"] == body_em["summary"]["n_components"]
        assert "flux floor 1 µJy reached" in body_em["summary"]["message"]

        # Tiny field -> 0 sources, clears previous synthetic_background, model is None.
        r_zero = client.post(
            "/api/models/background",
            json={
                "session_id": sid,
                "center_ra_deg": 150.0,
                "center_dec_deg": 50.0,
                "frequency_mhz": 1400.0,
                "pb_fwhm_deg": diam_for_expected(0.2),
                "pb_fraction": 1.0,
                "n_sources": 300,
                "seed": 1,
            },
        )
        assert r_zero.status_code == 200, r_zero.text
        body_zero = r_zero.json()
        assert body_zero["model"] is None
        assert body_zero["summary"]["floor_hit"] is True
        assert body_zero["summary"]["n_sources"] == 0
        assert body_zero["summary"]["s_min_1400_jy"] == pytest.approx(S_FLOOR_JY)
        assert "0 sources" in body_zero["summary"]["message"]

        # SKA-MID 100% / 300 via API -> floor does not bind.
        r_mid = client.post(
            "/api/models/background",
            json={
                "session_id": sid,
                "center_ra_deg": 150.0,
                "center_dec_deg": -30.0,
                "frequency_mhz": 1393.24,
                "pb_fwhm_deg": 0.935,
                "pb_fraction": 1.0,
                "n_sources": 300,
                "seed": 1,
            },
        )
        assert r_mid.status_code == 200, r_mid.text
        body_mid = r_mid.json()
        assert body_mid["summary"]["floor_hit"] is False
        assert body_mid["summary"]["n_sources"] == 300
        assert body_mid["summary"]["s_min_1400_jy"] > S_FLOOR_JY
        assert body_mid["model"]["n_sources"] == body_mid["summary"]["n_components"]


def test_api_background_blank_center_follows_moved_target():
    """With blank Target, regenerating background follows the moved FITS/catalogue target."""
    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        default = client.get("/api/presets").json()["default_state"]
        cfg = {**default["config"], "center": None}

        # 1. Start with only a FITS target (demo_frii) at RA 150, Dec -30.
        demos1 = client.post(
            "/api/models/demos",
            json={"center_ra_deg": 150.0, "center_dec_deg": -30.0},
        )
        assert demos1.status_code == 200, demos1.text
        sid = demos1.json()["session_id"]
        for mid in ("demo_catalogue", "demo_hi"):
            assert (
                client.delete(f"/api/models/{mid}", params={"session_id": sid}).status_code == 200
            )

        bg1 = client.post(
            "/api/models/background",
            json={
                "session_id": sid,
                "pb_fraction": 0.1,
                "n_sources": 100,
                "seed": 1,
                "config": cfg,
                "track_mode": "skasim_culmination_start",
                "beam_model": "physical",
            },
        )
        assert bg1.status_code == 200, bg1.text
        assert abs(bg1.json()["model"]["center_dec_deg"] - (-30.0)) < 0.2

        # 2. Move the FITS target to RA 150, Dec +40 while synthetic_background still exists.
        demos2 = client.post(
            "/api/models/demos",
            json={"session_id": sid, "center_ra_deg": 150.0, "center_dec_deg": 40.0},
        )
        assert demos2.status_code == 200, demos2.text
        for mid in ("demo_catalogue", "demo_hi"):
            assert (
                client.delete(f"/api/models/{mid}", params={"session_id": sid}).status_code == 200
            )

        bg2 = client.post(
            "/api/models/background",
            json={
                "session_id": sid,
                "pb_fraction": 0.1,
                "n_sources": 100,
                "seed": 2,
                "config": cfg,
                "track_mode": "centred",
                "beam_model": "physical",
            },
        )
        assert bg2.status_code == 200, bg2.text
        assert abs(bg2.json()["model"]["center_dec_deg"] - 40.0) < 0.2

        # 3. Replace with a moved catalogue target at RA 210, Dec +15 and regenerate.
        assert client.delete("/api/models/demo_frii", params={"session_id": sid}).status_code == 200
        cat = client.post(
            "/api/models/builder",
            json={
                "session_id": sid,
                "name": "Target cat",
                "center_ra_deg": 210.0,
                "center_dec_deg": 15.0,
                "sources": [
                    {
                        "east_offset_arcsec": 0.0,
                        "north_offset_arcsec": 0.0,
                        "flux_jy": 0.05,
                        "reference_frequency_hz": 1.4e9,
                        "spectral_index": -0.7,
                        "major_axis_arcsec": 0.0,
                        "minor_axis_arcsec": 0.0,
                        "pa_deg": 0.0,
                    }
                ],
            },
        )
        assert cat.status_code == 200, cat.text

        bg3 = client.post(
            "/api/models/background",
            json={
                "session_id": sid,
                "pb_fraction": 0.1,
                "n_sources": 100,
                "seed": 3,
                "config": cfg,
                "beam_model": "physical",
            },
        )
        assert bg3.status_code == 200, bg3.text
        assert abs(bg3.json()["model"]["center_ra_deg"] - 210.0) < 0.2
        assert abs(bg3.json()["model"]["center_dec_deg"] - 15.0) < 0.2


def test_demo_field_follows_phase_center_and_preserves_offsets():
    """POST /api/models/demos places demos at config.center (south & north) keeping offsets."""
    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        default_cfg = client.get("/api/presets").json()["default_state"]["config"]

        for center_str, exp_ra, exp_dec in (
            ("10h00m00.00s -30d00m00.0s", 150.0, -30.0),
            ("12h30m00.00s +55d00m00.0s", 187.5, 55.0),
            ("23h40m00.00s +02d12m21.0s", 355.0, 2.2058333),
        ):
            r = client.post("/api/models/demos", json={"center": center_str})
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["center_ra_deg"] == pytest.approx(exp_ra, abs=1e-4)
            assert body["center_dec_deg"] == pytest.approx(exp_dec, abs=1e-4)
            by_id = {m["model_id"]: m for m in body["models"]}
            assert set(by_id) == {"demo_catalogue", "demo_frii", "demo_hi"}
            # Relative offsets: FR II (+5', +3'), HI (-5', -4').
            cos_d = math.cos(math.radians(exp_dec))
            frii = by_id["demo_frii"]
            hi = by_id["demo_hi"]
            assert frii["center_dec_deg"] == pytest.approx(exp_dec + 3.0 / 60.0, abs=1e-3)
            assert (frii["center_ra_deg"] - exp_ra) % 360.0 == pytest.approx(
                (5.0 / 60.0) / cos_d, abs=5e-3
            )
            assert hi["center_dec_deg"] == pytest.approx(exp_dec - 4.0 / 60.0, abs=1e-3)
            assert (exp_ra - hi["center_ra_deg"]) % 360.0 == pytest.approx(
                (5.0 / 60.0) / cos_d, abs=5e-3
            )

        # Config with explicit northern center resolves identically.
        r_cfg = client.post(
            "/api/models/demos",
            json={"config": {**default_cfg, "center": "06h00m00.0s +45d00m00.0s"}},
        )
        assert r_cfg.status_code == 200, r_cfg.text
        assert r_cfg.json()["center_ra_deg"] == pytest.approx(90.0, abs=1e-4)
        assert r_cfg.json()["center_dec_deg"] == pytest.approx(45.0, abs=1e-4)

        # Config with empty center and no models falls back to RA 150, Dec -30.
        r_empty = client.post(
            "/api/models/demos",
            json={"config": {**default_cfg, "center": None}},
        )
        assert r_empty.status_code == 200, r_empty.text
        assert r_empty.json()["center_ra_deg"] == pytest.approx(150.0)
        assert r_empty.json()["center_dec_deg"] == pytest.approx(-30.0)
        assert r_empty.json()["fallback_center"] is True
        assert r_cfg.json()["fallback_center"] is False

        # Empty center with a non-demo model: demos go to that model's centre, and demos
        # already in the session (here at Dec -30) do not pull the derived centre.
        sid = r_empty.json()["session_id"]
        r_bg = client.post(
            "/api/models/background",
            json={
                "session_id": sid,
                "config": {**default_cfg, "center": "06h00m00.0s +45d00m00.0s"},
                "pb_fraction": 0.1,
                "density_per_deg2": 1000,
            },
        )
        assert r_bg.status_code == 200, r_bg.text
        r_derived = client.post(
            "/api/models/demos",
            json={"session_id": sid, "config": {**default_cfg, "center": None}},
        )
        assert r_derived.status_code == 200, r_derived.text
        assert r_derived.json()["fallback_center"] is False
        assert r_derived.json()["center_ra_deg"] == pytest.approx(90.0, abs=0.05)
        assert r_derived.json()["center_dec_deg"] == pytest.approx(45.0, abs=0.05)

        # Invalid center or half-specified coordinates return 422.
        assert client.post("/api/models/demos", json={"center": "not-a-coord"}).status_code == 422
        assert client.post("/api/models/demos", json={"center_ra_deg": 150.0}).status_code == 422


@pytest.mark.parametrize("pb_frac", [0.1, 0.25, 0.5, 1.0, 1.2, 1.5, 2.0])
def test_background_field_size_pb_up_to_200_percent(pb_frac):
    res = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        pb_fwhm_deg=1.0,
        pb_fraction=pb_frac,
        density_per_deg2=100.0,
        seed=1,
    )
    assert res.field_size_mode == "pb"
    assert res.pb_fraction == pytest.approx(pb_frac)
    assert res.field_diameter_deg == pytest.approx(pb_frac)
    expected_n = int(math.floor(100.0 * res.solid_angle_deg2 + 0.5))
    assert res.n_sources == expected_n


@pytest.mark.parametrize("diam_deg", [0.01, 0.25, 1.5, 10.0])
def test_background_field_size_degrees_mode(diam_deg):
    res = generate_background_catalogue(
        center_ra_deg=180.0,
        center_dec_deg=25.0,
        frequency_mhz=1400.0,
        field_diameter_deg=diam_deg,
        density_per_deg2=100.0,
        seed=2,
    )
    assert res.field_size_mode == "deg"
    assert res.field_diameter_deg == pytest.approx(diam_deg)
    assert res.pb_fwhm_deg == 0.0
    if res.n_sources > 0:
        center = SkyCoord(180.0, 25.0, unit="deg")
        hosts = [rows[0] for _, rows in _galaxies(res)]
        coords = SkyCoord([s.ra for s in hosts], [s.dec for s in hosts], unit="deg")
        assert float(center.separation(coords).deg.max()) <= diam_deg / 2.0 + 1e-9

    with pytest.raises(ValueError, match="not both"):
        generate_background_catalogue(
            center_ra_deg=150.0,
            center_dec_deg=-30.0,
            frequency_mhz=1400.0,
            pb_fwhm_deg=1.0,
            pb_fraction=0.5,
            field_diameter_deg=1.0,
            density_per_deg2=100.0,
        )
    for bad_diam in (0.0, -1.0, 180.0):
        with pytest.raises(ValueError, match="field_diameter_deg"):
            generate_background_catalogue(
                center_ra_deg=150.0,
                center_dec_deg=-30.0,
                frequency_mhz=1400.0,
                field_diameter_deg=bad_diam,
                density_per_deg2=100.0,
            )


def test_background_density_mode_counts_s_min_and_determinism():
    # Verify density -> S_min mapping across all UI options.
    assert flux_limit_for_density_deg2(1000.0) == pytest.approx(98e-6, rel=0.02)
    assert flux_limit_for_density_deg2(10000.0) == pytest.approx(16e-6, rel=0.02)
    for d in (10, 30, 100, 300, 1000, 3000, 10000, 30000):
        s_min = flux_limit_for_density_deg2(float(d))
        assert integral_counts_per_deg2(s_min) == pytest.approx(float(d), rel=1e-9)

    # Poisson-free N = round(d * Omega) and exact S_min on a 0.5 deg field.
    r1 = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        pb_fwhm_deg=1.0,
        pb_fraction=0.5,
        density_per_deg2=1000.0,
        seed=3,
    )
    r1_dup = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        pb_fwhm_deg=1.0,
        pb_fraction=0.5,
        density_per_deg2=1000.0,
        seed=3,
    )
    r2 = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        pb_fwhm_deg=1.0,
        pb_fraction=0.5,
        density_per_deg2=1000.0,
        seed=4,
    )
    expected_n = int(math.floor(1000.0 * r1.solid_angle_deg2 + 0.5))
    assert r1.n_sources == expected_n
    assert r1.floor_hit is False
    assert r1.cap_hit is False
    assert integral_counts_per_deg2(r1.s_min_1400_jy) == pytest.approx(1000.0, rel=1e-9)
    assert r1.descriptor.catalogue_json() == r1_dup.descriptor.catalogue_json()
    assert r1.descriptor.catalogue_json() != r2.descriptor.catalogue_json()
    assert r1.s_min_1400_jy == pytest.approx(r2.s_min_1400_jy, rel=1e-12)
    for _, rows in _galaxies(r1):
        assert r1.s_min_1400_jy * (1 - 1e-4) <= sum(s.I for s in rows) <= S_MAX_JY

    # Tiny field with low density -> expected < 0.5 -> 0 sources cleanly.
    r_zero = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        field_diameter_deg=0.01,
        density_per_deg2=10.0,
        seed=1,
    )
    assert r_zero.n_sources == 0
    assert r_zero.floor_hit is False
    assert r_zero.cap_hit is False
    assert "0 sources" in r_zero.message


def test_background_density_floor_cap_and_total_host_cap():
    # 1. Density exceeding N(>1 uJy) = 76,702 deg^-2 is capped by the 1 uJy flux floor.
    d_floor = integral_counts_per_deg2(S_FLOOR_JY)
    assert d_floor == pytest.approx(76_701.7, rel=1e-3)
    res_floor = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        field_diameter_deg=0.1,
        density_per_deg2=100_000.0,
        seed=1,
    )
    assert res_floor.floor_hit is True
    assert res_floor.cap_hit is False
    assert res_floor.s_min_1400_jy == pytest.approx(S_FLOOR_JY, rel=1e-12)
    assert res_floor.density_per_deg2 == pytest.approx(d_floor, rel=1e-9)
    assert res_floor.n_sources == int(math.floor(d_floor * res_floor.solid_angle_deg2 + 0.5))
    assert "density capped" in res_floor.message
    assert "1 µJy flux floor" in res_floor.message

    # 2. Hard cap binds on a wide dense field, raising S_min accordingly.
    res_cap = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        field_diameter_deg=2.0,
        density_per_deg2=1000.0,
        max_hosts=500,
        seed=2,
    )
    assert res_cap.cap_hit is True
    assert res_cap.floor_hit is False
    assert res_cap.n_sources == 500
    assert res_cap.max_hosts == 500
    assert res_cap.n_requested > 500
    assert res_cap.s_min_1400_jy > flux_limit_for_density_deg2(1000.0)
    assert integral_counts_per_deg2(res_cap.s_min_1400_jy) * res_cap.solid_angle_deg2 == (
        pytest.approx(500.0, rel=1e-9)
    )
    assert "Capped at 500 sources" in res_cap.message
    assert "S_min(1.4 GHz) =" in res_cap.message


def test_background_api_density_degrees_cap_and_backward_compat():
    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        default_cfg = client.get("/api/presets").json()["default_state"]["config"]

        # 1. New density + 200% PB mode.
        r_pb200 = client.post(
            "/api/models/background",
            json={
                "pb_fraction": 2.0,
                "density_per_deg2": 300.0,
                "seed": 1,
                "config": default_cfg,
            },
        )
        assert r_pb200.status_code == 200, r_pb200.text
        s_pb200 = r_pb200.json()["summary"]
        sid = r_pb200.json()["session_id"]
        assert s_pb200["field_size_mode"] == "pb"
        assert s_pb200["pb_fraction"] == pytest.approx(2.0)
        assert s_pb200["requested_density_per_deg2"] == pytest.approx(300.0)
        assert s_pb200["cap_hit"] is False
        assert s_pb200["max_hosts"] == MAX_BACKGROUND_HOSTS
        assert integral_counts_per_deg2(s_pb200["s_min_1400_jy"]) == pytest.approx(300.0, rel=1e-9)

        # 2. Degrees mode without pb_fwhm_deg or config.
        r_deg = client.post(
            "/api/models/background",
            json={
                "session_id": sid,
                "center_ra_deg": 150.0,
                "center_dec_deg": -30.0,
                "frequency_mhz": 1400.0,
                "field_diameter_deg": 0.5,
                "density_per_deg2": 1000.0,
                "seed": 1,
            },
        )
        assert r_deg.status_code == 200, r_deg.text
        s_deg = r_deg.json()["summary"]
        assert s_deg["field_size_mode"] == "deg"
        assert s_deg["field_diameter_deg"] == pytest.approx(0.5)
        assert s_deg["n_sources"] == int(math.floor(1000.0 * s_deg["solid_angle_deg2"] + 0.5))

        # 3. Default request with only config uses 200% PB and 1000 deg^-2.
        r_def = client.post(
            "/api/models/background",
            json={"session_id": sid, "config": default_cfg},
        )
        assert r_def.status_code == 200, r_def.text
        s_def = r_def.json()["summary"]
        assert s_def["pb_fraction"] == pytest.approx(2.0)
        assert s_def["requested_density_per_deg2"] == pytest.approx(1000.0)

        # 4. Backward-compatible n_sources + pb_fraction request.
        r_legacy = client.post(
            "/api/models/background",
            json={
                "session_id": sid,
                "pb_fraction": 0.25,
                "n_sources": 200,
                "seed": 2,
                "config": default_cfg,
            },
        )
        assert r_legacy.status_code == 200, r_legacy.text
        s_legacy = r_legacy.json()["summary"]
        assert s_legacy["n_sources"] == 200
        assert s_legacy["requested_density_per_deg2"] is None
        assert s_legacy["cap_hit"] is False

        # 5. Production hard cap via API (5 deg field at 10,000 deg^-2 -> capped).
        r_cap = client.post(
            "/api/models/background",
            json={
                "session_id": sid,
                "center_ra_deg": 150.0,
                "center_dec_deg": -30.0,
                "frequency_mhz": 1400.0,
                "field_diameter_deg": 5.0,
                "density_per_deg2": 10_000.0,
                "extended_agn": False,
                "seed": 1,
            },
        )
        assert r_cap.status_code == 200, r_cap.text
        s_cap = r_cap.json()["summary"]
        assert s_cap["cap_hit"] is True
        assert s_cap["n_sources"] == MAX_BACKGROUND_HOSTS
        assert f"Capped at {MAX_BACKGROUND_HOSTS:,} sources" in s_cap["message"]

        # 6. Conflicting parameters return 422.
        r_both_size = client.post(
            "/api/models/background",
            json={
                "config": default_cfg,
                "pb_fraction": 0.5,
                "field_diameter_deg": 1.0,
                "density_per_deg2": 100.0,
            },
        )
        assert r_both_size.status_code == 422
        r_both_ab = client.post(
            "/api/models/background",
            json={
                "config": default_cfg,
                "pb_fraction": 0.5,
                "n_sources": 100,
                "density_per_deg2": 100.0,
            },
        )
        assert r_both_ab.status_code == 422


def test_demo_cube_outside_the_band_is_left_out():
    """The user never chose the demo models: no errors about them, and exports that run."""
    with TestClient(create_app()) as client:
        demos = client.post("/api/models/demos", json={}).json()
        config = client.get("/api/presets").json()["default_state"]["config"]
        request = {
            "config": config,
            "session_id": demos["session_id"],
            "model_ids": [m["model_id"] for m in demos["models"]],
        }

        def plan():
            checks = client.post("/api/estimate", json=request).json()["checks"]
            exported = client.post("/api/config/export", json=request).json()
            models = json.loads(exported["json"])["models"]
            return {c["code"] for c in checks}, [m["type"] for m in models]

        codes, models = plan()
        assert "demo_left_out" not in codes and "spectral_cube" in models
        config["observation"].update(frequency_mhz=700.0, bandwidth_mhz=400.0)
        config["noise_injection"]["sefd_file"] = "data/sefd/ska-mid-aastar-band1-sefd.json"
        codes, models = plan()
        assert "demo_left_out" in codes and "cube_outside_band" not in codes
        assert "spectral_cube" not in models and len(models) == 2
