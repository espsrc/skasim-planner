"""Tests for cited physical primary beams, heterogeneous effective beams, and SKASim parity."""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass

import numpy as np
import pytest
from pydantic import ValidationError

from skasim_planner.estimate.primary_beam import (
    COSINE_TAPER_A,
    DEFAULT_PB_CUTOFF,
    _registry_key_to_telescope,
    airy_jinc,
    airy_power,
    baseline_class_weights,
    baseline_power,
    beam_provenance,
    bessel_j1,
    cosine_taper_power,
    cosine_taper_voltage,
    gaussian_power,
    load_primary_beam_data,
    pb_correct,
    pb_cutoff_presets,
    pb_noise_map,
    primary_beam_for_array,
    resolve_primary_beam,
    station_beam,
    station_types_for_array,
)
from skasim_planner.estimate.smearing import primary_beam
from skasim_planner.estimate.uv import compute_uv_samples
from skasim_planner.estimate.weighting import compute_weights
from skasim_planner.provenance import Provenance
from skasim_planner.registry import filter_array, get_array, list_telescopes, station_sefds
from skasim_planner.skasim_adapter import SimConfig, export_skasim_config, resolve_run


def _j1_power_series(x: float, n_terms: int = 45) -> float:
    """Reference J_1(x) from the convergent power series for |x| <= 20."""
    total = 0.0
    for k in range(n_terms):
        total += (
            ((-1.0) ** k) * ((0.5 * x) ** (2 * k + 1)) / (math.factorial(k) * math.factorial(k + 1))
        )
    return total


def _simple_config(
    telescope: str,
    freq_mhz: float,
    *,
    telescope_version: str | None = None,
    bw_mhz: float = 25.0,
    n_channels: int = 16,
    duration_s: float = 3600.0,
    center: str = "10h -30d",
    robust: float = 0.0,
    noise_enabled: bool = True,
) -> dict:
    cfg: dict = {
        "telescope": telescope,
        "center": center,
        "observation": {
            "frequency_mhz": freq_mhz,
            "bandwidth_mhz": bw_mhz,
            "n_channels": n_channels,
            "observation_time_s": duration_s,
        },
        "noise_injection": (
            {"enabled": True, "sefd_file": "injected.json"} if noise_enabled else {"enabled": False}
        ),
        "imaging": [{"tag": "cont", "imager": "wsclean", "robust": robust, "pixels": 512}],
    }
    if telescope_version is not None:
        cfg["telescope_version"] = telescope_version
    return cfg


def test_bessel_j1_accuracy_against_tabulated_and_series():
    # Abramowitz & Stegun Table 9.1 values (rounded to 10 decimals) and zeros.
    tabulated = [
        (0.0, 0.0),
        (0.5, 0.2422684577),
        (1.0, 0.4400505857),
        (1.5, 0.5579365079),
        (2.0, 0.5767248078),
        (2.5, 0.4970941025),
        (3.0, 0.3390589585),
        (3.8317059702, 0.0),
        (5.0, -0.3275791376),
        (7.0155866698, 0.0),
        (10.0, 0.0434727462),
        (15.0, 0.2051040386),
        (20.0, 0.0668331242),
    ]
    xs = np.array([p[0] for p in tabulated], dtype=np.float64)
    expected = np.array([p[1] for p in tabulated], dtype=np.float64)
    got = bessel_j1(xs)
    assert np.max(np.abs(got - expected)) < 4e-8

    # Odd symmetry and high-precision series check across the branch boundary x = 3.
    dense = np.linspace(-18.0, 18.0, 73)
    ref = np.array([_j1_power_series(float(v)) for v in dense])
    assert np.max(np.abs(bessel_j1(dense) - ref)) < 4e-8
    np.testing.assert_allclose(bessel_j1(-xs), -bessel_j1(xs), atol=1e-15, rtol=0)

    # Airy jinc 2 J1(x)/x at origin and half-power point.
    assert float(airy_jinc(0.0)) == 1.0
    assert float(airy_power(0.0)) == 1.0
    assert float(airy_power(0.5)) == pytest.approx(0.5, abs=1e-7)


def test_normalised_shapes_properties_and_vectorisation():
    for fn, r10_expected in (
        (gaussian_power, 0.9113),
        (cosine_taper_power, 0.8573),
        (airy_power, 0.8449),
    ):
        assert float(fn(0.0)) == pytest.approx(1.0, abs=1e-12)
        assert float(fn(0.5)) == pytest.approx(0.5, abs=1e-6)
        assert float(fn(r10_expected)) == pytest.approx(0.10, abs=5e-4)

    # Removable singularity of cosine taper at a * t = 0.5: V = pi / 4.
    t_sing = 0.5 / COSINE_TAPER_A
    assert float(cosine_taper_voltage(t_sing)) == pytest.approx(math.pi / 4.0, rel=1e-12)
    # Smoothness across the singularity.
    eps = np.array([-1e-7, -1e-9, 0.0, 1e-9, 1e-7])
    vals = cosine_taper_voltage(t_sing + eps)
    assert np.all(np.isfinite(vals))
    assert np.max(np.abs(vals - math.pi / 4.0)) < 1e-5

    # First nulls and sidelobe levels from pb_models.md Table 1.2.
    assert float(cosine_taper_power(1.2616)) < 1e-6
    assert float(airy_power(1.1853)) < 1e-6
    t_sl = np.linspace(1.26, 2.2, 2000)
    assert 10.0 * math.log10(float(np.max(cosine_taper_power(t_sl)))) == pytest.approx(
        -23.0, abs=0.1
    )
    t_sl_a = np.linspace(1.19, 2.0, 2000)
    assert 10.0 * math.log10(float(np.max(airy_power(t_sl_a)))) == pytest.approx(-17.6, abs=0.1)

    # Vectorised over both radius and frequency (broadcasting).
    sb = station_beam("SKA-MID", "SKA15")
    radii = np.deg2rad(np.linspace(0.0, 1.0, 21))[None, :]
    freqs = np.array([700e6, 1360e6, 6500e6])[:, None]
    p_mat = sb.power(radii, freqs)
    assert p_mat.shape == (3, 21)
    np.testing.assert_allclose(p_mat[:, 0], 1.0, atol=1e-12)
    # Higher frequency has narrower beam -> lower power at fixed nonzero radius.
    assert np.all(p_mat[2, 1:5] < p_mat[1, 1:5])
    assert np.all(p_mat[1, 1:5] < p_mat[0, 1:5])


def test_fwhm_against_cited_values():
    data = load_primary_beam_data()
    for tv in data["test_vectors"]:
        sb = station_beam(tv["telescope"], tv["type"])
        f_hz = float(tv["freq_mhz"]) * 1e6
        el = tv.get("elevation_deg", 90.0)
        if "fwhm_el_deg" in tv:
            az_deg, el_deg = sb.fwhm_axes_deg(f_hz, elevation_deg=el)
            assert az_deg == pytest.approx(tv["fwhm_az_deg"], rel=0.003)
            assert el_deg == pytest.approx(tv["fwhm_el_deg"], rel=0.003)
        elif "fwhm_deg" in tv:
            assert sb.fwhm_deg(f_hz, elevation_deg=el) == pytest.approx(tv["fwhm_deg"], rel=0.003)
        elif "fwhm_arcmin_mean" in tv:
            assert sb.fwhm_deg(f_hz) * 60.0 == pytest.approx(tv["fwhm_arcmin_mean"], rel=0.003)
        elif "fwhm_arcmin" in tv:
            assert sb.fwhm_deg(f_hz) * 60.0 == pytest.approx(tv["fwhm_arcmin"], rel=0.003)
        elif "fwhm_arcsec" in tv:
            assert sb.fwhm_deg(f_hz) * 3600.0 == pytest.approx(tv["fwhm_arcsec"], rel=0.003)
        else:
            raise AssertionError(f"Unhandled test vector format: {tv}")

    # Additional published spot checks from pb_models.md.
    assert station_beam("e-MERLIN", "EM25").fwhm_deg(1500e6) * 60.0 == pytest.approx(30.0, rel=0.01)
    assert station_beam("LOFAR", "LBA_OUTER").fwhm_deg(54e6) == pytest.approx(4.30, rel=0.01)
    assert station_beam("VLA", "VLA25").fwhm_deg(74e6) == pytest.approx(11.9, rel=1e-6)


def test_vla_memo195_polynomial_and_clipping():
    vla = station_beam("VLA", "VLA25")
    data = load_primary_beam_data()
    bands = data["telescopes"]["VLA"]["station_types"]["VLA25"]["model"]["bands"]

    # Check representative Memo 195 rows across P, L, S, C, X, Q bands.
    checks = [
        ("P", 232),
        ("P", 344),  # plateau where p_at_clip = 0.1363 > 0.05
        ("L", 1488),
        ("S", 2564),
        ("C", 4564),
        ("X", 10052),
        ("X", 11052),  # duplicate 10052 slot corrected to 11052
        ("Q", 43948),
    ]
    for band_name, freq_mhz in checks:
        row = next(r for r in bands[band_name]["rows"] if r["freq_mhz"] == freq_mhz)
        f_hz = freq_mhz * 1e6
        f_ghz = freq_mhz / 1e3

        # FWHM matches Memo 195 tabulated value.
        assert vla.fwhm_deg(f_hz) * 60.0 * f_ghz == pytest.approx(row["fwhm_arcmin_ghz"], rel=1e-3)
        # Half-power radius gives P = 0.5.
        r_half = math.radians(row["fwhm_arcmin_ghz"] / 2.0 / f_ghz / 60.0)
        assert float(vla.power(r_half, f_hz)) == pytest.approx(0.5, abs=2e-3)
        # 5% radius check when defined before plateau/clip.
        if row["r_p05_arcmin_ghz"] is not None:
            r05 = math.radians(row["r_p05_arcmin_ghz"] / f_ghz / 60.0)
            assert float(vla.power(r05, f_hz)) == pytest.approx(0.05, abs=2e-3)
        # Clipped strictly to 0 at and beyond r_clip, and never negative anywhere.
        r_clip = math.radians(row["r_clip_arcmin_ghz"] / f_ghz / 60.0)
        rs = np.linspace(0.0, 2.0 * r_clip, 500)
        ps = vla.power(rs, f_hz)
        assert np.all(ps >= 0.0)
        assert np.all(ps[rs >= r_clip] == 0.0)

    # Multi-frequency vectorisation across bands (including 4-band Gaussian).
    freqs = np.array([74e6, 328e6, 1488e6, 10052e6])[:, None]
    thetas = np.deg2rad(np.array([0.0, 0.1, 0.25, 1.0]))[None, :]
    mat = vla.power(thetas, freqs)
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat[:, 0], 1.0, atol=1e-12)
    assert np.all(mat >= 0.0)

    # ATCA 16 cm CABB interpolation between adjacent bins (1844 and 2100 MHz -> midpoint 1972 MHz)
    # and clipping below cutoff.
    atca = station_beam("ATCA", "ATCA22")
    fw_lo = atca.fwhm_deg(1844e6) * 60.0 * 1.844
    fw_hi = atca.fwhm_deg(2100e6) * 60.0 * 2.100
    fw_mid = atca.fwhm_deg(1972e6) * 60.0 * 1.972
    assert min(fw_lo, fw_hi) < fw_mid < max(fw_lo, fw_hi)
    assert float(atca.power(math.radians(3.0), 2100e6)) == 0.0


def test_heterogeneous_beams_mid_emerlin_lofar_carma():
    # 1. Baseline power equals sqrt(P_i * P_j) in main lobe, signed V_i * V_j beyond first null.
    s_beam = station_beam("SKA-MID", "SKA15")
    m_beam = station_beam("MeerKAT", "MeerKAT13.5")
    r_main = np.deg2rad(np.linspace(0.0, 0.8, 17))
    p_sm = baseline_power(s_beam, m_beam, r_main, 1360e6)
    p_sqrt = np.sqrt(s_beam.power(r_main, 1360e6) * m_beam.power(r_main, 1360e6))
    np.testing.assert_allclose(p_sm, p_sqrt, rtol=1e-12, atol=1e-12)

    # Beyond Lovell first null (at ~13.7' for 1.42 GHz), Lovell voltage is negative while EM25 > 0.
    lovell = station_beam("e-MERLIN", "LOVELL76")
    em25 = station_beam("e-MERLIN", "EM25")
    r_sidelobe = math.radians(15.0 / 60.0)
    assert float(lovell.voltage(r_sidelobe, 1420e6)) < 0.0
    assert float(em25.voltage(r_sidelobe, 1420e6)) > 0.0
    assert float(baseline_power(lovell, em25, r_sidelobe, 1420e6)) < 0.0

    # 2. SKA-MID AA* Band 2 at 1360 MHz (pb_models.md §2 worked example).
    mid_arr = get_array("SKA-MID-AAstar")
    mid_sefd = station_sefds(mid_arr, 1360.0)
    mid_eff = primary_beam_for_array(mid_arr, freq_mhz=1360.0, sefd=mid_sefd)
    assert mid_eff.is_heterogeneous
    assert mid_eff.class_weights[("SKA15", "SKA15")] == pytest.approx(0.427, abs=0.002)
    assert mid_eff.class_weights[("MeerKAT13.5", "SKA15")] == pytest.approx(0.455, abs=0.002)
    assert mid_eff.class_weights[("MeerKAT13.5", "MeerKAT13.5")] == pytest.approx(0.118, abs=0.002)
    assert mid_eff.fwhm_deg(1360e6) == pytest.approx(0.957, abs=0.003)

    # SKA-MID AA* Band 5a excludes MeerKAT -> homogeneous SKA15 beam.
    run_b5a = resolve_run(_simple_config("SKA-MID-AAstar", 6550.0))
    eff_b5a = resolve_primary_beam(run_b5a, beam_model="physical")
    assert not eff_b5a.is_heterogeneous
    assert eff_b5a.class_weights == {("SKA15", "SKA15"): 1.0}

    # 3. e-MERLIN at 1.42 GHz (pb_models.md §8 check: ~16.1' with Lovell, ~29.4' without).
    em_arr = get_array("e-MERLIN")
    em_sefd = station_sefds(em_arr, 1420.0)
    # Lovell=5, Mark2=4; eMCP flags the Lovell-Mk2 baseline.
    em_with = primary_beam_for_array(
        em_arr, freq_mhz=1420.0, sefd=em_sefd, flagged_baselines=[(4, 5)]
    )
    # Without Lovell: flag station 5.
    run_no_lovell = resolve_run(_simple_config("e-MERLIN", 1420.0), flagged_stations=(5,))
    em_without = resolve_primary_beam(run_no_lovell, beam_model="physical")
    assert em_with.fwhm_deg(1420e6) * 60.0 == pytest.approx(16.1, abs=0.5)
    assert em_without.fwhm_deg(1420e6) * 60.0 == pytest.approx(29.4, abs=0.8)

    # 4. CARMA mixed pair 10.4 x 6.1 m at 100 GHz: 87.6" (pb_models.md §2).
    ovro = station_beam("CARMA", "OVRO10.4")
    bima = station_beam("CARMA", "BIMA6.1")
    pair_eff = primary_beam_for_array(
        get_array("CARMA:a"), freq_mhz=100_000.0, use_sefd_weights=False
    )
    assert pair_eff.is_heterogeneous
    # Verify pure mixed pair FWHM = 87.6".
    r_grid = np.deg2rad(np.linspace(0.0, 0.05, 5000))
    p_mix = baseline_power(ovro, bima, r_grid, 100e9)
    idx = int(np.argmax(p_mix < 0.5))
    hwhm = float(np.interp(0.5, [p_mix[idx], p_mix[idx - 1]], [r_grid[idx], r_grid[idx - 1]]))
    assert math.degrees(2.0 * hwhm) * 3600.0 == pytest.approx(87.6, abs=0.5)

    # 5. LOFAR ILT imaging-pass weights (Briggs robust=-1 down-weights Dutch core vs natural).
    # Use cell_size_arcsec=0.15 so international baselines (~500 klambda) fall inside uv limits.
    ilt_cfg = _simple_config(
        "LOFAR",
        144.0,
        telescope_version="ilt",
        center="12h +52d",
        robust=-1.0,
        noise_enabled=False,
    )
    ilt_cfg["imaging"][0] = {
        "tag": "cont",
        "imager": "wsclean",
        "robust": -1.0,
        "pixels": 512,
        "cell_size_arcsec": 0.15,
    }
    run_ilt = resolve_run(ilt_cfg)
    uv = compute_uv_samples(run_ilt)
    wt = compute_weights(run_ilt, uv, "cont")
    eff_nat = resolve_primary_beam(run_ilt, beam_model="physical", elevation_deg=90.0)
    eff_briggs = resolve_primary_beam(
        run_ilt, beam_model="physical", weights=wt, uv=uv, elevation_deg=90.0
    )
    assert eff_briggs.is_heterogeneous
    # Briggs robust=-1 boosts international baselines -> smaller Dutch-Dutch share & narrower FWHM.
    assert (
        eff_briggs.class_weights[("HBA_DUTCH_24TILE", "HBA_DUTCH_24TILE")]
        < eff_nat.class_weights[("HBA_DUTCH_24TILE", "HBA_DUTCH_24TILE")]
    )
    assert eff_briggs.fwhm_deg(144e6) < eff_nat.fwhm_deg(144e6)


def test_ska_low_planar_foreshortening():
    low_sb = station_beam("SKA-LOW", "LOW38")
    # Zenith vs 45 deg elevation on a 2D SIN grid (north = elevation axis at transit).
    offs = np.linspace(0.0, 5.0, 1001)
    p_az = low_sb.power_2d(offs, np.zeros_like(offs), 110e6, elevation_deg=45.0)
    p_el = low_sb.power_2d(np.zeros_like(offs), offs, 110e6, elevation_deg=45.0)
    # SIN offset at half-power -> true angle = arcsin(deg2rad(off)) in deg.
    az_hwhm = math.degrees(math.asin(math.radians(float(offs[np.argmax(p_az < 0.5)]))))
    el_hwhm = math.degrees(math.asin(math.radians(float(offs[np.argmax(p_el < 0.5)]))))
    assert 2.0 * az_hwhm == pytest.approx(4.195, rel=0.01)
    assert 2.0 * el_hwhm == pytest.approx(5.93, rel=0.01)

    # Mean track elevation widens beam for lower-elevation target compared to near-zenith target.
    run_high = resolve_run(_simple_config("SKA-LOW-AAstar", 110.0, center="10h -27d"))
    run_low = resolve_run(_simple_config("SKA-LOW-AAstar", 110.0, center="10h +20d"))
    beam_high = resolve_primary_beam(run_high, beam_model="physical")
    beam_low = resolve_primary_beam(run_low, beam_model="physical")
    assert (
        beam_high.default_elevation_deg is not None and beam_low.default_elevation_deg is not None
    )
    assert beam_high.default_elevation_deg > beam_low.default_elevation_deg
    assert beam_low.fwhm_deg(110e6) > beam_high.fwhm_deg(110e6)


def test_radius_at_power_and_pb_correction():
    cases = [
        (station_beam("SKA-MID", "SKA15"), 1360e6, (0.5, 0.2, 0.1, 0.05)),
        (station_beam("SKA-LOW", "LOW38"), 110e6, (0.5, 0.2, 0.1, 0.05)),
        (station_beam("CARMA", "OVRO10.4"), 100e9, (0.5, 0.2, 0.1, 0.05)),
        (station_beam("VLA", "VLA25"), 1488e6, (0.5, 0.2, 0.1, 0.05)),
        (station_beam("ATCA", "ATCA22"), 2100e6, (0.5, 0.2, 0.1)),
    ]
    for sb, f_hz, levels in cases:
        prev = 0.0
        for lvl in levels:
            r = sb.radius_at_power_rad(lvl, f_hz)
            assert r > prev
            assert float(sb.power(r, f_hz)) == pytest.approx(lvl, abs=1e-4)
            prev = r

    # Heterogeneous effective beam radius_at_power + Phase-2 circles helper.
    mid_arr = get_array("SKA-MID-AAstar")
    mid_eff = primary_beam_for_array(mid_arr, freq_mhz=1360.0, sefd=station_sefds(mid_arr, 1360.0))
    circles = mid_eff.circles_deg(1360e6)
    assert circles["cutoff"] == DEFAULT_PB_CUTOFF == 0.2
    assert float(mid_eff.power(math.radians(circles["fwhm_radius_deg"]), 1360e6)) == pytest.approx(
        0.5, abs=1e-5
    )
    assert float(
        mid_eff.power(math.radians(circles["cutoff_radius_deg"]), 1360e6)
    ) == pytest.approx(0.2, abs=1e-5)
    assert pb_cutoff_presets()["casa_pblimit"] == 0.2

    # PB correction & noise map helpers.
    img = np.array([1.0, 0.5, 0.2, 0.1])
    pb_map = np.array([1.0, 0.5, 0.2, 0.19])
    corr = pb_correct(img, pb_map, cutoff=0.2)
    np.testing.assert_allclose(corr[:3], [1.0, 1.0, 1.0])
    assert np.isnan(corr[3])
    nmap = pb_noise_map(1e-5, pb_map, cutoff=0.2)
    np.testing.assert_allclose(nmap[:3], [1e-5, 2e-5, 5e-5])
    assert np.isnan(nmap[3])


def test_skasim_parity_bit_identical_and_export_unchanged():
    assert beam_provenance("physical") == Provenance.ESTIMATE
    assert beam_provenance("skasim") == Provenance.SKASIM_RULE

    configs = [
        _simple_config("SKA-MID-AAstar", 1360.0),
        _simple_config("SKA-LOW-AAstar", 200.0),
        _simple_config("ALMA", 100_000.0, telescope_version="cycle11.1", noise_enabled=False),
        _simple_config("e-MERLIN", 1420.0),
    ]
    for cfg in configs:
        run_skasim = resolve_run(cfg, beam_model="skasim")
        run_phys = resolve_run(cfg, beam_model="physical")
        f_hz = float(cfg["observation"]["frequency_mhz"]) * 1e6
        span = 1.5 * run_skasim.beam.power_fwhm_deg(f_hz)
        grid = np.linspace(-span, span, 17)
        east, north = np.meshgrid(grid, grid)
        east = east.copy()
        east[0, 0] = np.nan
        east[0, 1] = np.inf

        # Reference legacy formula from smearing.py::primary_beam.
        r2 = np.deg2rad(east) ** 2 + np.deg2rad(north) ** 2
        legacy = np.exp(
            -np.where(np.isfinite(r2), r2, np.inf) / run_skasim.beam.sigma_rad(f_hz) ** 2
        )

        got_smearing = primary_beam(run_skasim, east, north, f_hz)
        got_eff = resolve_primary_beam(run_skasim, beam_model="skasim").power_2d(east, north, f_hz)

        # Bit-for-bit equality (zero ULP difference).
        np.testing.assert_array_equal(got_smearing.view(np.uint64), legacy.view(np.uint64))
        np.testing.assert_array_equal(got_eff.view(np.uint64), legacy.view(np.uint64))

        # Scalar call parity as well.
        r2_s = np.deg2rad(0.25) ** 2 + np.deg2rad(-0.15) ** 2
        legacy_s = np.exp(
            -np.where(np.isfinite(r2_s), r2_s, np.inf) / run_skasim.beam.sigma_rad(f_hz) ** 2
        )
        got_s = primary_beam(run_skasim, 0.25, -0.15, f_hz)
        assert np.float64(got_s).view(np.uint64) == np.float64(legacy_s).view(np.uint64)

        # Physical mode dispatches cleanly through smearing.primary_beam and differs from SKASim.
        got_phys = primary_beam(run_phys, east, north, f_hz)
        assert not np.allclose(got_phys, got_smearing, atol=1e-3)
        assert float(got_phys[8, 8]) == pytest.approx(1.0, abs=1e-12)
        assert float(got_phys[0, 0]) == 0.0 and float(got_phys[0, 1]) == 0.0

        # Exported SKASim config is byte-for-byte unchanged regardless of beam_model.
        assert export_skasim_config(run_phys) == export_skasim_config(run_skasim)

    # beam_model is a planner-side option, NOT in the SKASim config schema.
    bad_cfg = {**_simple_config("SKA-MID-AAstar", 1360.0), "beam_model": "physical"}
    with pytest.raises(ValidationError):
        SimConfig.model_validate(bad_cfg)


def test_every_registry_array_mapped_and_citations_valid(monkeypatch):
    from dataclasses import replace

    from skasim_planner.registry import _arrays

    data = load_primary_beam_data()

    # Every citation referenced resolves and no citation is unused.
    cites = set(data["citations"].keys())
    used: set[str] = set()

    def _collect(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("source", "method_source", "cross_check_source") and isinstance(v, list):
                    used.update(v)
                else:
                    _collect(v)
        elif isinstance(obj, list):
            for item in obj:
                _collect(item)

    _collect({k: v for k, v in data.items() if k != "citations"})
    assert used == cites

    # Isolate from any SKASIM_TM_DIR / SKASIM_KARABO_ROOT leaked by earlier CLI tests.
    monkeypatch.delenv("SKASIM_TM_DIR", raising=False)
    monkeypatch.delenv("SKASIM_KARABO_ROOT", raising=False)
    _arrays.cache_clear()
    try:
        arrays = list_telescopes()
    finally:
        _arrays.cache_clear()

    # Every packaged registry array has a valid per-station mapping and evaluates cleanly.
    rep_freq_mhz = {
        "SKA-MID": 1360.0,
        "MeerKAT": 1284.0,
        "SKA-LOW": 150.0,
        "LOFAR": 144.0,
        "VLA": 1488.0,
        "e-MERLIN": 1510.0,
        "ALMA": 100_000.0,
        "ATCA": 2100.0,
        "CARMA": 100_000.0,
        "SMA": 230_000.0,
    }
    assert len(arrays) == 59
    for arr in arrays:
        tel, st_types = station_types_for_array(arr, freq_mhz=144.0)
        assert len(st_types) == arr.n_stations
        f_mhz = rep_freq_mhz[tel]
        eff = primary_beam_for_array(
            arr, freq_mhz=f_mhz, use_sefd_weights=False, allow_generic_fallback=False
        )
        assert eff.provenance == Provenance.ESTIMATE
        f_hz = f_mhz * 1e6
        fwhm = eff.fwhm_rad(f_hz)
        assert fwhm > 0.0 and math.isfinite(fwhm)
        assert float(eff.power(0.0, f_hz)) == pytest.approx(1.0, abs=1e-12)
        assert float(eff.power(0.5 * fwhm, f_hz)) == pytest.approx(0.5, abs=1e-4)

    # Custom user .tm arrays outside primary_beams.json fall back cleanly to 1.13 lambda/D.
    custom = replace(
        get_array("MeerKAT"),
        key="CUSTOM45",
        name="CUSTOM45",
        observatory="CUSTOM45",
        skasim_diameter_m=45.0,
    )
    fallback = primary_beam_for_array(custom, freq_mhz=610.0, use_sefd_weights=False)
    assert fallback.provenance == Provenance.PLACEHOLDER
    assert fallback.fwhm_deg(610e6) == pytest.approx(
        math.degrees(1.13 * 299792458.0 / (610e6 * 45.0)), rel=1e-6
    )

    # Also verify baseline_class_weights error handling.
    with pytest.raises(ValueError):
        baseline_class_weights(["A"])


def test_flagged_stations_and_baselines_consistent_and_validated():
    # Carbon's MID example: flagging all 64 MeerKAT dishes (0..63) leaves SKA15 only.
    mid = get_array("SKA-MID-AAstar")
    mid_sefd = station_sefds(mid, 1360.0)
    eff_mid_ska = primary_beam_for_array(
        mid, freq_mhz=1360.0, sefd=mid_sefd, flagged_stations=range(64)
    )
    assert eff_mid_ska.class_weights == {("SKA15", "SKA15"): 1.0}
    assert not eff_mid_ska.is_heterogeneous
    assert eff_mid_ska.fwhm_deg(1360e6) == pytest.approx(0.9169, abs=1e-4)

    # e-MERLIN: unfiltered array with Lovell (5) flagged matches resolve_run(..., flagged_stations).
    em = get_array("e-MERLIN")
    em_sefd = station_sefds(em, 1420.0)
    eff_em_direct = primary_beam_for_array(em, freq_mhz=1420.0, sefd=em_sefd, flagged_stations=[5])
    run_no_lovell = resolve_run(_simple_config("e-MERLIN", 1420.0), flagged_stations=(5,))
    eff_em_run = resolve_primary_beam(run_no_lovell, beam_model="physical")
    assert eff_em_direct.class_weights == pytest.approx(eff_em_run.class_weights, rel=1e-12)
    assert eff_em_direct.fwhm_deg(1420e6) * 60.0 == pytest.approx(28.89, abs=0.05)

    # Raw (pre-filter) flagged_baselines consistency when stations are also flagged:
    # flagging Defford (0) + raw baseline (4, 5) = Mark2-Lovell matches across both entry points.
    eff_em_both_direct = primary_beam_for_array(
        em, freq_mhz=1420.0, sefd=em_sefd, flagged_stations=[0], flagged_baselines=[(4, 5)]
    )
    run_no_defford = resolve_run(_simple_config("e-MERLIN", 1420.0), flagged_stations=(0,))
    eff_em_both_run = resolve_primary_beam(
        run_no_defford, beam_model="physical", flagged_baselines=[(4, 5)]
    )
    assert eff_em_both_direct.class_weights == pytest.approx(
        eff_em_both_run.class_weights, rel=1e-12
    )
    # Without flagging (4, 5), the Lovell-Mk2 class is present (confirming no auto-flagging).
    eff_em_no_bl_flag = resolve_primary_beam(run_no_defford, beam_model="physical")
    assert ("LOVELL76", "MK2") in eff_em_no_bl_flag.class_weights
    assert ("LOVELL76", "MK2") not in eff_em_both_run.class_weights

    # Unflagged e-MERLIN run includes Lovell-Mk2 by default (SKASim run rule, not auto-flagged).
    run_em_full = resolve_run(_simple_config("e-MERLIN", 1420.0))
    eff_em_unflagged = resolve_primary_beam(run_em_full, beam_model="physical")
    eff_em_emcp = resolve_primary_beam(
        run_em_full, beam_model="physical", flagged_baselines=[(4, 5)]
    )
    assert ("LOVELL76", "MK2") in eff_em_unflagged.class_weights
    assert ("LOVELL76", "MK2") not in eff_em_emcp.class_weights
    assert eff_em_emcp.fwhm_deg(1420e6) > eff_em_unflagged.fwhm_deg(1420e6)

    # Custom baseline_weights on an unfiltered array are subsetted when stations are flagged.
    raw_bw = np.arange(1, em.n_stations * (em.n_stations - 1) // 2 + 1, dtype=np.float64)
    eff_bw = primary_beam_for_array(
        em, freq_mhz=1420.0, baseline_weights=raw_bw, flagged_stations=[5]
    )
    assert "LOVELL76" not in eff_bw.station_beams

    # All four assignment methods respect flagged_stations consistently in station_types_for_array.
    for key, flag_idx in (
        ("ALMA:cycle11.1", [0, 1]),  # uniform
        ("SKA-MID-AAstar", list(range(64))),  # registry_types_string
        ("e-MERLIN", [5]),  # index_list
        ("CARMA:a", list(range(6))),  # index_ranges (flag all 6 OVRO -> BIMA only)
        ("LOFAR:ilt", list(range(62, 76))),  # index_ranges by_mode (flag all 14 intl -> Dutch only)
    ):
        arr = get_array(key)
        _, sts = station_types_for_array(arr, flagged_stations=flag_idx, freq_mhz=144.0)
        assert len(sts) == arr.n_stations - len(flag_idx)
    _, carma_bima = station_types_for_array(get_array("CARMA:a"), flagged_stations=range(6))
    assert set(carma_bima) == {"BIMA6.1"}
    _, lofar_dutch = station_types_for_array(
        get_array("LOFAR:ilt"), flagged_stations=range(62, 76), freq_mhz=144.0
    )
    assert set(lofar_dutch) == {"HBA_DUTCH_24TILE"}

    # Out-of-range, negative, and boolean indices must raise across all four methods.
    em_filt = filter_array(em, [5])
    carma_filt = filter_array(get_array("CARMA:a"), [0])
    for arr, bad_flags in (
        (get_array("ALMA:cycle11.1"), [43]),
        (get_array("ALMA:cycle11.1"), [-1]),
        (mid, [144]),
        (mid, [True]),
        (em, [7]),
        (em_filt, [99]),
        (carma_filt, [99]),
        (get_array("LOFAR:ilt"), [76]),
    ):
        with pytest.raises(ValueError):
            station_types_for_array(arr, flagged_stations=bad_flags)
        with pytest.raises(ValueError):
            primary_beam_for_array(
                arr, freq_mhz=1420.0, use_sefd_weights=False, flagged_stations=bad_flags
            )

    # Flagging down to < 2 stations raises ValueError.
    with pytest.raises(ValueError):
        primary_beam_for_array(
            em, freq_mhz=1420.0, use_sefd_weights=False, flagged_stations=range(6)
        )

    # Out-of-range or self-pair flagged_baselines raise ValueError.
    for bad_bl in ([(0, 99)], [(-1, 2)], [(3, 3)]):
        with pytest.raises(ValueError):
            primary_beam_for_array(
                em, freq_mhz=1420.0, use_sefd_weights=False, flagged_baselines=bad_bl
            )


def test_run_beam_cache_thread_safety_and_non_weakrefable_run():
    run = resolve_run(_simple_config("SKA-MID-AAstar", 1360.0), beam_model="physical")

    # Non-weakrefable slots dataclass bypasses cache cleanly without TypeError.
    @dataclass(frozen=True, slots=True)
    class _SlotsRun:
        array: object
        config: object
        sefd: object
        beam: object
        beam_model: str = "physical"

    mock_run = _SlotsRun(run.array, run.config, run.sefd, run.beam)
    eff_mock = resolve_primary_beam(mock_run)
    assert eff_mock.telescope == "SKA-MID"
    assert eff_mock.fwhm_deg(1360e6) == pytest.approx(0.957, abs=0.003)

    # Concurrent multi-threaded cache access returns the same cached instance without error.
    results: list[object] = []
    errors: list[Exception] = []
    barrier = threading.Barrier(8)

    def _worker() -> None:
        try:
            barrier.wait()
            for _ in range(10):
                results.append(resolve_primary_beam(run, beam_model="physical"))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(results) == 80
    assert all(r is results[0] for r in results)


def test_non_finite_and_non_positive_frequencies_raise():
    bad_scalars = (0.0, -100.0, float("nan"), float("inf"), float("-inf"))
    beams = (
        station_beam("MeerKAT", "MeerKAT13.5"),
        station_beam("SKA-MID", "SKA15"),
        station_beam("SKA-LOW", "LOW38"),
        station_beam("VLA", "VLA25"),
        station_beam("ATCA", "ATCA22"),
    )
    for sb in beams:
        for bad_f in bad_scalars:
            with pytest.raises(ValueError):
                sb.zenith_fwhm_rad(bad_f)
            with pytest.raises(ValueError):
                sb.fwhm_rad(bad_f)
            with pytest.raises(ValueError):
                sb.power(0.01, bad_f)
            with pytest.raises(ValueError):
                sb.voltage(0.01, bad_f)
            with pytest.raises(ValueError):
                sb.power_2d(0.1, 0.1, bad_f)
            with pytest.raises(ValueError):
                sb.radius_at_power_rad(0.5, bad_f)
            with pytest.raises(ValueError):
                sb.is_extrapolated(bad_f)
            with pytest.raises(ValueError):
                sb.power(0.01, np.array([1360e6, bad_f]))

    # EffectivePrimaryBeam validates frequencies in both "physical" and "skasim" modes.
    run = resolve_run(_simple_config("SKA-MID-AAstar", 1360.0))
    for bm in ("physical", "skasim"):
        eff = resolve_primary_beam(run, beam_model=bm)
        for bad_f in bad_scalars:
            with pytest.raises(ValueError):
                eff.power(0.01, bad_f)
            with pytest.raises(ValueError):
                eff.power_2d(0.1, 0.1, bad_f)
            with pytest.raises(ValueError):
                eff.power_2d(np.array([0.1]), np.array([0.1]), np.array([1360e6, bad_f])[:, None])
            with pytest.raises(ValueError):
                eff.fwhm_rad(bad_f)
            with pytest.raises(ValueError):
                eff.radius_at_power_rad(0.5, bad_f)
            with pytest.raises(ValueError):
                eff.is_extrapolated(bad_f)

    # Optional freq_mhz validation on factory functions.
    mid = get_array("SKA-MID-AAstar")
    for bad_f in bad_scalars:
        with pytest.raises(ValueError):
            station_types_for_array(mid, freq_mhz=bad_f)
        with pytest.raises(ValueError):
            primary_beam_for_array(mid, freq_mhz=bad_f, use_sefd_weights=False)


def test_skasim_power_2d_multifreq_bit_identical_and_per_frequency_sigma():
    run_sk = resolve_run(_simple_config("SKA-MID-AAstar", 1360.0), beam_model="skasim")
    eff_sk = resolve_primary_beam(run_sk, beam_model="skasim")

    grid = np.linspace(-0.5, 0.5, 32)
    east, north = np.meshgrid(grid, grid)
    east = east.copy()
    east[0, 0] = np.nan
    east[0, 1] = np.inf
    f_1d = np.linspace(1300e6, 1400e6, 8)
    f_cube = f_1d[:, None, None]

    # Reference per-channel legacy expression.
    r2 = np.deg2rad(east) ** 2 + np.deg2rad(north) ** 2
    r2_safe = np.where(np.isfinite(r2), r2, np.inf)
    expected = np.stack(
        [np.exp(-r2_safe / run_sk.beam.sigma_rad(float(fv)) ** 2) for fv in f_1d], axis=0
    )

    got = eff_sk.power_2d(east[None, :, :], north[None, :, :], f_cube)
    assert got.shape == (8, 32, 32)
    np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))

    # Timing-insensitive check: sigma_rad is evaluated once per unique frequency (8, not 8192).
    calls = 0
    orig_beam = run_sk.beam

    class _CountingBeam:
        def sigma_rad(self, freq_hz: float) -> float:
            nonlocal calls
            calls += 1
            return orig_beam.sigma_rad(freq_hz)

    eff_counting = primary_beam_for_array(
        run_sk.array, beam_model="skasim", skasim_beam=_CountingBeam()
    )
    got_counting = eff_counting.power_2d(east[None, :, :], north[None, :, :], f_cube)
    assert calls == 8
    np.testing.assert_array_equal(got_counting.view(np.uint64), expected.view(np.uint64))


def test_scalar_inputs_return_np_float64_in_both_modes():
    for tel, freq_mhz in (("SKA-MID-AAstar", 1360.0), ("ALMA", 100_000.0)):
        ver = "cycle11.1" if tel == "ALMA" else None
        f_hz = freq_mhz * 1e6
        for bm in ("skasim", "physical"):
            run = resolve_run(
                _simple_config(tel, freq_mhz, telescope_version=ver, noise_enabled=tel != "ALMA"),
                beam_model=bm,
            )
            eff = resolve_primary_beam(run, beam_model=bm)
            for val in (
                primary_beam(run, 0.25, -0.15, f_hz),
                eff.power_2d(0.25, -0.15, f_hz),
                eff.power(0.005, f_hz),
            ):
                assert type(val) is np.float64
                assert isinstance(val, float)
                assert json.dumps(val)

    sb = station_beam("SKA-MID", "SKA15")
    mk = station_beam("MeerKAT", "MeerKAT13.5")
    for val in (
        sb.power(0.005, 1360e6),
        sb.voltage(0.005, 1360e6),
        sb.power_2d(0.25, -0.15, 1360e6),
        sb.voltage_2d(0.25, -0.15, 1360e6),
        baseline_power(sb, mk, 0.005, 1360e6),
    ):
        assert type(val) is np.float64


def test_station_radius_at_power_clamped_to_half_pi():
    low_sb = station_beam("SKA-LOW", "LOW38")
    r_low = low_sb.radius_at_power_rad(0.05, 50e6, elevation_deg=5.0, axis="el")
    assert r_low == pytest.approx(math.pi / 2.0, abs=1e-15)
    assert float(low_sb.power(r_low, 50e6, elevation_deg=5.0, axis="el")) >= 0.05

    lba_sb = station_beam("LOFAR", "LBA_INNER")
    r_lba = lba_sb.radius_at_power_rad(0.2, 15e6, elevation_deg=15.0, axis="el")
    assert r_lba == pytest.approx(math.pi / 2.0, abs=1e-15)
    assert float(lba_sb.power(r_lba, 15e6, elevation_deg=15.0, axis="el")) >= 0.2


def test_nits_presets_extrapolation_copies_parallactic_and_large_x_j1():
    # N1: 0.1 preset and valid_freq_mhz / is_extrapolated coverage.
    presets = pb_cutoff_presets()
    assert presets["ten_percent"] == 0.1
    assert presets["casa_pblimit"] == 0.2

    assert not station_beam("LOFAR", "HBA_INTL_96TILE").is_extrapolated(144e6)
    assert station_beam("LOFAR", "HBA_INTL_96TILE").is_extrapolated(50e6)
    assert not station_beam("LOFAR", "LBA_OUTER").is_extrapolated(54e6)
    assert station_beam("LOFAR", "LBA_OUTER").is_extrapolated(144e6)
    # Lovell has no K-band receiver (valid 1250-7500 MHz), unlike EM25 (1250-25000 MHz).
    assert not station_beam("e-MERLIN", "LOVELL76").is_extrapolated(5000e6)
    assert station_beam("e-MERLIN", "LOVELL76").is_extrapolated(22000e6)
    assert not station_beam("e-MERLIN", "EM25").is_extrapolated(22000e6)
    assert not station_beam("CARMA", "OVRO10.4").is_extrapolated(100e9)
    assert station_beam("CARMA", "OVRO10.4").is_extrapolated(1400e6)
    assert not station_beam("SMA", "SMA6").is_extrapolated(230e9)
    assert station_beam("SMA", "SMA6").is_extrapolated(100e9)
    assert not station_beam("VLA", "VLA25").is_extrapolated(1488e6)
    assert station_beam("VLA", "VLA25").is_extrapolated(120e6)
    assert not station_beam("ATCA", "ATCA22").is_extrapolated(2100e6)
    assert station_beam("ATCA", "ATCA22").is_extrapolated(500e6)

    em_eff = primary_beam_for_array(get_array("e-MERLIN"), freq_mhz=1420.0, use_sefd_weights=False)
    assert not em_eff.is_extrapolated(1420e6)
    assert em_eff.is_extrapolated(22000e6)
    run_sk = resolve_run(_simple_config("SKA-MID-AAstar", 1360.0), beam_model="skasim")
    assert not resolve_primary_beam(run_sk, beam_model="skasim").is_extrapolated(100e6)

    # N3: unbranched cosine taper accuracy across u = 0.5 singularity boundary.
    t_sing = 0.5 / COSINE_TAPER_A
    dts = np.linspace(-5e-7, 5e-7, 201)
    u = COSINE_TAPER_A * (t_sing + dts)
    z = 0.5 * math.pi * (2.0 * u - 1.0)
    exact = (math.pi / 4.0) * (1.0 - z**2 / 6.0 + z**4 / 120.0) / (u + 0.5)
    assert np.max(np.abs(cosine_taper_voltage(t_sing + dts) - exact)) < 1e-14

    # N4: cached dict accessors return defensive copies.
    d1 = load_primary_beam_data()
    d1["telescopes"]["MUTATED"] = {}
    assert "MUTATED" not in load_primary_beam_data()["telescopes"]
    m1 = _registry_key_to_telescope()
    m1["MUTATED"] = "X"
    assert "MUTATED" not in _registry_key_to_telescope()

    # N5: parallactic_angle_deg != 0 rotates planar foreshortening axes (90 deg swaps east/north).
    low_sb = station_beam("SKA-LOW", "LOW38")
    p_e_0 = low_sb.power_2d(2.0, 0.0, 110e6, elevation_deg=45.0, parallactic_angle_deg=0.0)
    p_n_0 = low_sb.power_2d(0.0, 2.0, 110e6, elevation_deg=45.0, parallactic_angle_deg=0.0)
    p_e_90 = low_sb.power_2d(2.0, 0.0, 110e6, elevation_deg=45.0, parallactic_angle_deg=90.0)
    p_n_90 = low_sb.power_2d(0.0, 2.0, 110e6, elevation_deg=45.0, parallactic_angle_deg=90.0)
    assert float(p_n_0) > float(p_e_0)
    assert float(p_e_90) == pytest.approx(float(p_n_0), rel=1e-12)
    assert float(p_n_90) == pytest.approx(float(p_e_0), rel=1e-12)

    # N5: bessel_j1 accuracy for large x > 20 against exact integral (1/pi) int cos(t - x sin t) dt.
    tau = np.linspace(0.0, math.pi, 2049)
    for x_val in (25.0, 50.0, 100.0):
        j1_ref = float(np.trapezoid(np.cos(tau - x_val * np.sin(tau)), tau) / math.pi)
        assert float(bessel_j1(x_val)) == pytest.approx(j1_ref, abs=1e-7)
