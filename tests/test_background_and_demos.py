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
    S_FLOOR_JY,
    S_MAX_JY,
    differential_counts_per_sr,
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

    # Check spectral index distribution roughly N(-0.7, 0.2) and faint sizes around ~1".
    alphas = np.array([s.spec_index for s in base.descriptor.sources])
    assert -0.78 < float(alphas.mean()) < -0.62
    assert 0.15 < float(alphas.std()) < 0.25
    assert 0.8 < base.median_major_arcsec < 2.2
    assert base.frac_below_0p5_arcsec < 0.20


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
    singles = [
        (original, rows[0])
        for original, (kind, rows) in zip(legacy.descriptor.sources, _galaxies(mid), strict=True)
        if kind in ("sfg", "compact")
    ]
    assert singles and all(original == row for original, row in singles)
    # Rows pinned from the single-Gaussian generator at 41c3a78: guards the RNG draw order.
    for i, expected in (
        (0, (127.262798521, 89.862544891, 0.000145204, -0.477, 1.075, 0.474, 40.7)),
        (499, (284.622672873, 89.634541458, 0.000137357, -0.862, 1.271, 0.702, 160.9)),
        (999, (351.508787050, 89.573140399, 0.000272459, -0.502, 1.932, 0.647, 125.3)),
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
