"""Unit and regression tests for synthetic background angular-size distributions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from skasim_planner.models.background import (
    COMPACT_AGN_MAS_FRAC,
    COMPACT_AGN_MAS_RANGE,
    COMPACT_AGN_SUB_RANGE,
    FLAT_AGN_RANGE,
    generate_background_catalogue,
    median_angular_size_arcsec,
)


def _galaxies(result):
    rows = result.descriptor.sources
    start = 0
    for kind in result.galaxy_types:
        count = {"fr_i": 5, "fr_ii": 5, "bent": 7}.get(kind, 1)
        yield kind, rows[start : start + count]
        start += count
    assert start == len(rows)


def _peak_flux(flux, maj, mn, beam):
    return flux * (beam**2) / np.sqrt((beam**2 + maj**2) * (beam**2 + mn**2))


def test_sfg_median_angular_size_relation():
    """SFG median FWHM follows 0.45\" floor + 0.85\"*(S/mJy)^0.25 across uJy-mJy."""
    fluxes = np.array([1e-6, 10e-6, 100e-6, 1e-3, 10e-3])
    sizes = median_angular_size_arcsec(fluxes)
    expected = np.hypot(0.45, 0.85 * (fluxes * 1e3) ** 0.25)
    np.testing.assert_allclose(sizes, expected, rtol=1e-12)
    # Faint uJy SFGs sit around ~0.5-0.7", bright nearby mJy SFGs near ~1-1.6".
    assert 0.45 < float(sizes[1]) < 0.60
    assert 0.55 < float(sizes[2]) < 0.75
    assert 0.85 < float(sizes[3]) < 1.10


def test_size_distributions_per_population():
    """Each host class draws physically distinct, valid angular sizes."""
    res = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=30.0,
        frequency_mhz=1400.0,
        field_diameter_deg=2.0,
        density_per_deg2=1000.0,
        seed=7,
    )
    by_kind: dict[str, list] = {"sfg": [], "compact": [], "flat": [], "extended": []}
    for kind, rows in _galaxies(res):
        if kind in ("fr_i", "fr_ii", "bent"):
            by_kind["extended"].append(rows)
        else:
            assert len(rows) == 1
            by_kind[kind].append(rows[0])

    # 1. SFGs: sub-arcsecond discs around ~0.5-0.8", valid positive minor axes.
    sfg_maj = np.array([s.major_axis for s in by_kind["sfg"]])
    sfg_min = np.array([s.minor_axis for s in by_kind["sfg"]])
    assert sfg_maj.size > 500
    assert 0.55 < float(np.median(sfg_maj)) < 0.85
    assert np.all(sfg_min > 0.0) and np.all(sfg_min <= sfg_maj)

    # 2. Flat-spectrum AGN: mas-scale cores in [0.001", 0.03"], positive minor axes.
    flat_maj = np.array([s.major_axis for s in by_kind["flat"]])
    flat_min = np.array([s.minor_axis for s in by_kind["flat"]])
    assert flat_maj.size > 50
    assert np.all(flat_maj >= FLAT_AGN_RANGE[0]) and np.all(flat_maj <= FLAT_AGN_RANGE[1])
    assert float(np.median(flat_maj)) < 0.008
    assert np.all(flat_min > 0.0) and np.all(flat_min <= flat_maj)

    # 3. Compact steep AGN: bimodal mas-scale cores (~35%) + sub-arcsec (~0.25").
    comp_maj = np.array([s.major_axis for s in by_kind["compact"]])
    comp_min = np.array([s.minor_axis for s in by_kind["compact"]])
    assert comp_maj.size > 500
    assert np.all(comp_min > 0.0) and np.all(comp_min <= comp_maj)
    assert np.all(comp_maj >= COMPACT_AGN_MAS_RANGE[0])
    assert np.all(comp_maj <= COMPACT_AGN_SUB_RANGE[1])
    mas_frac = float(np.mean(comp_maj <= COMPACT_AGN_MAS_RANGE[1]))
    assert mas_frac == pytest.approx(COMPACT_AGN_MAS_FRAC, abs=0.06)
    sub_subset = comp_maj[comp_maj > COMPACT_AGN_MAS_RANGE[1]]
    assert 0.18 < float(np.median(sub_subset)) < 0.35

    # 4. Extended AGN: point core (0, 0) + resolved lobes/jets/tails.
    assert len(by_kind["extended"]) > 50
    for rows in by_kind["extended"]:
        assert rows[0].major_axis == 0.0 and rows[0].minor_axis == 0.0
        assert all(r.major_axis > 0.0 and r.minor_axis > 0.0 for r in rows[1:])


def test_vlbi_mas_core_fraction_matches_mjive_and_cosmos():
    """VLBI-detectable fraction matches mJIVE-20 (~20-35% >1 mJy) and VLBA-COSMOS (~20% sub-mJy)."""
    # 1. FIRST-like (>1 mJy, 5" beam) + mJIVE-20 VLBA (10 mas beam, 1 mJy threshold).
    res_bright = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=30.0,
        frequency_mhz=1400.0,
        field_diameter_deg=5.0,
        density_per_deg2=120.0,
        seed=1,
    )
    src = res_bright.descriptor.sources
    flux = np.array([s.I for s in src])
    maj = np.array([s.major_axis for s in src])
    mn = np.array([s.minor_axis for s in src])
    first_det = _peak_flux(flux, maj, mn, 5.0) >= 1e-3
    vlba_det = first_det & (_peak_flux(flux, maj, mn, 0.010) >= 1e-3)
    mjive_frac = float(vlba_det.sum() / first_det.sum())
    assert 0.22 <= mjive_frac <= 0.40

    # 2. Sub-mJy VLBA-COSMOS-like (55 uJy threshold, 10 mas beam, Herrera Ruiz+2017: 20 +- 1%).
    res_deep = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=30.0,
        frequency_mhz=1400.0,
        field_diameter_deg=1.4,
        density_per_deg2=2500.0,
        seed=2,
    )
    dsrc = res_deep.descriptor.sources
    dflux = np.array([s.I for s in dsrc])
    dmaj = np.array([s.major_axis for s in dsrc])
    dmn = np.array([s.minor_axis for s in dsrc])
    vla_det = _peak_flux(dflux, dmaj, dmn, 1.5) >= 55e-6
    theo_det = vla_det & (dflux >= 55e-6)
    vlba_deep = theo_det & (_peak_flux(dflux, dmaj, dmn, 0.010) >= 55e-6)
    cosmos_frac = float(vlba_deep.sum() / theo_det.sum())
    assert 0.14 <= cosmos_frac <= 0.26


def test_emerlin_and_emerge_detectability_regression():
    """Regression guard: e-MERLIN L-band and e-MERGE DR1 detection counts stay realistic."""
    # 1. e-MERLIN L-band (0.15", rms 10 and 20 uJy, 200% PB of 0.465 deg, 1000 deg^-2).
    # Previously detected only ~16 components (5% of point-like) at 10 uJy rms.
    ra0, dec0, fwhm_deg = 150.0, 30.0, 0.465
    res = generate_background_catalogue(
        center_ra_deg=ra0,
        center_dec_deg=dec0,
        frequency_mhz=1510.0,
        pb_fwhm_deg=fwhm_deg,
        pb_fraction=2.0,
        density_per_deg2=1000.0,
        seed=1,
    )
    src = res.descriptor.sources
    ra = np.array([s.ra for s in src])
    dec = np.array([s.dec for s in src])
    flux = np.array([s.I for s in src])
    maj = np.array([s.major_axis for s in src])
    mn = np.array([s.minor_axis for s in src])
    sep_deg = np.degrees(
        np.arccos(
            np.clip(
                np.sin(np.radians(dec)) * math.sin(math.radians(dec0))
                + np.cos(np.radians(dec))
                * math.cos(math.radians(dec0))
                * np.cos(np.radians(ra - ra0)),
                -1.0,
                1.0,
            )
        )
    )
    pb = np.exp(-4.0 * math.log(2.0) * (sep_deg / fwhm_deg) ** 2)
    peak_em = _peak_flux(flux * pb, maj, mn, 0.15)
    det_10 = int((peak_em > 5.0 * 10e-6).sum())
    det_20 = int((peak_em > 5.0 * 20e-6).sum())
    det_pt_10 = int((flux * pb > 5.0 * 10e-6).sum())
    assert det_10 >= 90
    assert det_10 / det_pt_10 >= 0.25
    assert det_20 >= 50

    # 2. e-MERGE DR1 (Muxlow+2020): 15'x15' GOODS-N box at 1.51 GHz.
    em_ra0, em_dec0 = 189.2, 62.2
    em_res = generate_background_catalogue(
        center_ra_deg=em_ra0,
        center_dec_deg=em_dec0,
        frequency_mhz=1510.0,
        field_diameter_deg=21.5 / 60.0,
        density_per_deg2=76_702.0,
        seed=1,
    )
    esrc = em_res.descriptor.sources
    era = np.array([s.ra for s in esrc])
    edec = np.array([s.dec for s in esrc])
    eflux = np.array([s.I for s in esrc])
    emaj = np.array([s.major_axis for s in esrc])
    emn = np.array([s.minor_axis for s in esrc])
    dx = (era - em_ra0) * math.cos(math.radians(em_dec0)) * 60.0
    dy = (edec - em_dec0) * 60.0
    r_am = np.hypot(dx, dy)
    box15 = (np.abs(dx) <= 7.5) & (np.abs(dy) <= 7.5)
    pb_vla = np.exp(-4.0 * math.log(2.0) * (r_am / 29.8) ** 2)
    pb_em = np.exp(-4.0 * math.log(2.0) * (r_am / 24.4) ** 2)

    pk_vla = _peak_flux(eflux * pb_vla, emaj, emn, math.sqrt(1.68 * 1.48))
    pk_em = _peak_flux(eflux * pb_em, emaj, emn, math.sqrt(0.31 * 0.21))
    n_vla = int((box15 & (pk_vla >= 4.8 * 2.04e-6)).sum())
    n_em = int((box15 & (pk_em >= 5.0 * 2.50e-6)).sum())
    # Muxlow+2020 observed 848 VLA sources (target: within factor 1.5, i.e. 565-1272).
    assert 600 <= n_vla <= 1100
    # e-MERLIN-only detects a substantial fraction (~20-35%) of VLA sources (was ~5%).
    assert n_em >= 140
    assert 0.15 <= n_em / n_vla <= 0.45
