"""Tests for published, literature-cited default SEFDs (LOFAR, ATCA, ALMA, CARMA, SMA)."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from skasim_planner.api import create_app
from skasim_planner.estimate import estimate_observation
from skasim_planner.export import build_summary_dict, render_summary_markdown
from skasim_planner.provenance import Provenance
from skasim_planner.registry import (
    BANDS,
    get_array,
    has_literature_sefd,
    literature_sefd_metadata,
    station_sefds,
)
from skasim_planner.skasim_adapter import generated_sefd_name, resolve_run

LIT_TELESCOPES = ("LOFAR", "ATCA", "ALMA", "CARMA", "SMA")


@pytest.fixture
def client():
    with TestClient(create_app()) as c:
        yield c


def _obs_config(
    telescope: str,
    freq_mhz: float,
    bw_mhz: float,
    *,
    version: str | None = None,
    center: str = "10h00m00s -30d00m00s",
    duration_s: float = 3600.0,
    n_channels: int = 16,
    robust: float = 0.0,
    fov_deg: float = 0.05,
    pixels: int = 512,
    spectral_mode: str = "continuum",
) -> dict:
    arr = get_array(telescope, version)
    sefd_file = generated_sefd_name(arr, freq_mhz)
    cfg: dict = {
        "telescope": arr.name,
        "center": center,
        "observation": {
            "frequency_mhz": freq_mhz,
            "bandwidth_mhz": bw_mhz,
            "n_channels": n_channels,
            "observation_time_s": duration_s,
        },
        "noise_injection": {
            "enabled": True,
            "sefd_file": sefd_file,
            "eta_c": 0.88,
        },
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": spectral_mode,
                "fov_deg": fov_deg,
                "pixels": pixels,
                "robust": robust,
            }
        ],
    }
    if version is not None:
        cfg["telescope_version"] = version
    return cfg


def test_every_literature_telescope_and_band_has_verified_citations():
    meta = literature_sefd_metadata()
    citations = meta["citations"]
    for name in LIT_TELESCOPES:
        assert has_literature_sefd(name)
        arr = get_array(name)
        bands = BANDS[arr.instrument]
        assert bands
        for band in bands:
            sefd = station_sefds(arr, band.center_mhz, bw_mhz=0.0)
            assert sefd.unit == "Jy"
            assert sefd.provenance is Provenance.ESTIMATE
            assert sefd.band.id == band.id
            assert len(sefd.value) == arr.n_stations
            assert np.all(np.isfinite(sefd.value))
            assert np.all(sefd.value > 0)
            assert sefd.source
            assert sefd.note
            assert sefd.assumptions
            assert len(sefd.citations) >= 1
            for cit in sefd.citations:
                assert cit["key"] in citations
                assert cit["text"]
                assert cit["url"].startswith(("http://", "https://"))


def test_lofar_dutch_and_ilt_sefd_interpolation_and_lotss_sanity():
    dutch = get_array("LOFAR", "dutch")
    ilt = get_array("LOFAR", "ilt")

    # HBA Low (144 MHz, 48 MHz BW): Dutch ~2850-2950 Jy, International = 0.25x Dutch (Table 4)
    s_dutch = station_sefds(dutch, 144.0, bw_mhz=48.0)
    s_ilt = station_sefds(ilt, 144.0, bw_mhz=48.0)
    assert len(s_dutch.value) == 62
    assert len(s_ilt.value) == 76
    assert 2800.0 <= s_dutch.value[0] <= 3100.0
    np.testing.assert_allclose(s_ilt.value[:62], s_dutch.value)
    np.testing.assert_allclose(s_ilt.value[62:], s_dutch.value[0] * 0.25, rtol=1e-12)

    # LBA (55 MHz): Dutch ~26.5 kJy, International = 0.5x Dutch (96 vs 48 dipoles, Table 1)
    lba_ilt = station_sefds(ilt, 55.0, bw_mhz=10.0)
    assert lba_ilt.band.id == "LBA"
    assert 26000.0 <= lba_ilt.value[0] <= 29000.0
    np.testing.assert_allclose(lba_ilt.value[62:], lba_ilt.value[0] * 0.5, rtol=1e-12)

    # Log-log bandwidth weighting: wide band (120-180 MHz) differs from 150 MHz point value
    narrow = station_sefds(dutch, 150.0, bw_mhz=0.0).value[0]
    wide = station_sefds(dutch, 150.0, bw_mhz=60.0).value[0]
    assert narrow == pytest.approx(2900.0, rel=1e-6)
    assert wide > narrow  # band edges at 120 & 180 MHz have higher SEFD (~3600-3700 Jy)

    # LoTSS sanity check: 8 h, 144 MHz, 48 MHz BW, Dec +53 deg, robust -0.5 -> ~60-95 uJy/beam
    # (LoTSS DR2 median is 83 uJy/beam; Shimwell et al. 2022)
    cfg = _obs_config(
        "LOFAR",
        144.0,
        48.0,
        version="dutch",
        center="12h00m00s +53d00m00s",
        duration_s=8 * 3600,
        n_channels=24,
        robust=-0.5,
        fov_deg=2.0,
        pixels=1024,
    )
    est = estimate_observation(cfg)
    assert 30e-6 <= est.natural_rms_jy <= 42e-6
    assert 45e-6 <= est.continuum_rms_jy <= 115e-6
    assert est.sensitivity_provenance is Provenance.ESTIMATE

    # Splitting channels must NOT artificially improve continuum rms (audit H2 invariant!)
    cfg_more_ch = _obs_config(
        "LOFAR",
        144.0,
        48.0,
        version="dutch",
        center="12h00m00s +53d00m00s",
        duration_s=8 * 3600,
        n_channels=64,
        robust=-0.5,
        fov_deg=2.0,
        pixels=1024,
    )
    est_more = estimate_observation(cfg_more_ch)
    assert est_more.natural_rms_jy == pytest.approx(est.natural_rms_jy, rel=1e-6)


def test_atca_all_bands_and_ca06_3mm_exclusion():
    atca = get_array("ATCA", "6a")
    # 16cm at 2.1 GHz matches ATCA Users Guide Table 1.1 (~330 Jy per 22m dish)
    s16 = station_sefds(atca, 2100.0, bw_mhz=0.0)
    assert s16.band.id == "16cm"
    assert s16.value[0] == pytest.approx(331.6, rel=1e-3)
    assert np.all(s16.value == s16.value[0])

    # 4cm at 7 GHz
    s4 = station_sefds(atca, 7000.0, bw_mhz=0.0)
    assert s4.band.id == "4cm"
    assert s4.value[0] == pytest.approx(210.5, rel=1e-3)

    # 3mm at 95 GHz: CA01-CA05 active (~5761 Jy), CA06 (index 5) lacks 3mm receiver -> 1e12 Jy
    s3 = station_sefds(atca, 95000.0, bw_mhz=0.0)
    assert s3.band.id == "3mm"
    assert s3.value[0] == pytest.approx(5761.3, rel=1e-3)
    assert np.all(s3.value[:5] == s3.value[0])
    assert s3.value[5] == 1e12

    # ATCA 16cm 10-min 2 GHz natural rms matches Users Guide Table 1.1 (~40 uJy/beam)
    cfg = _obs_config(
        "ATCA",
        2100.0,
        2048.0,
        version="6a",
        center="10h00m00s -30d00m00s",
        duration_s=600.0,
        fov_deg=0.5,
    )
    est = estimate_observation(cfg)
    assert 35e-6 <= est.natural_rms_jy <= 75e-6

    # Per-channel SEFD varies across ATCA 15mm (17 GHz ~503 Jy -> 24 GHz ~1220 Jy)
    cfg15 = _obs_config(
        "ATCA",
        20500.0,
        7000.0,
        version="6a",
        center="10h00m00s -30d00m00s",
        duration_s=600.0,
        n_channels=8,
        fov_deg=0.1,
        spectral_mode="cube",
    )
    run15 = resolve_run(cfg15)
    est_lo = estimate_observation(run15, channel=0)
    est_hi = estimate_observation(run15, channel=7)
    assert est_hi.channel_rms_jy > est_lo.channel_rms_jy * 1.5


def test_alma_all_bands_and_sensitivity_sanity():
    alma = get_array("ALMA", "cycle11.1")
    expected_monotone = [
        ("1", 40000.0, 1526.0),
        ("3", 100000.0, 2545.0),
        ("4", 145000.0, 2651.0),
        ("5", 198000.0, 3220.0),
        ("6", 230000.0, 3590.0),
        ("7", 345000.0, 5929.0),
        ("8", 405000.0, 11882.0),
        ("9", 690000.0, 56155.0),
        ("10", 870000.0, 125384.0),
    ]
    prev = 0.0
    for band_id, freq, expected in expected_monotone:
        sefd = station_sefds(alma, freq)
        assert sefd.band.id == band_id
        assert len(sefd.value) == 43
        assert sefd.value[0] == pytest.approx(expected, rel=1e-6)
        assert sefd.value[0] > prev
        prev = sefd.value[0]

    # ALMA Band 6 (230 GHz, 7.5 GHz BW, 1 h, 43x 12m): natural rms ~10-20 uJy/beam
    cfg = _obs_config(
        "ALMA",
        230000.0,
        7500.0,
        version="cycle11.1",
        center="10h00m00s -23d00m00s",
        duration_s=3600.0,
        fov_deg=0.01,
    )
    est = estimate_observation(cfg)
    assert 10e-6 <= est.natural_rms_jy <= 25e-6


def test_carma_heterogeneous_ovro_bima_sefds():
    carma = get_array("CARMA", "c")
    for band_id, freq, ovro, bima in [
        ("1cm", 30000.0, 3280.0, 7331.0),
        ("3mm", 100000.0, 9835.0, 21984.0),
        ("1mm", 230000.0, 24871.0, 55597.0),
    ]:
        sefd = station_sefds(carma, freq)
        assert sefd.band.id == band_id
        assert len(sefd.value) == 15
        np.testing.assert_allclose(sefd.value[:6], ovro)
        np.testing.assert_allclose(sefd.value[6:], bima)
        # BIMA 6.1 m / OVRO 10.4 m SEFD ratio equals 145.3 / 65.0 = 2.235 (CARMA Memo #52)
        assert sefd.value[6] / sefd.value[0] == pytest.approx(145.3 / 65.0, rel=5e-3)


def test_sma_230_and_345_ghz_sefds():
    sma = get_array("SMA", "compact")
    s230 = station_sefds(sma, 230000.0)
    s345 = station_sefds(sma, 345000.0)
    assert s230.band.id == "230" and len(s230.value) == 7
    assert s345.band.id == "345" and len(s345.value) == 7
    assert s230.value[0] == pytest.approx(27932.0, rel=1e-6)
    assert s345.value[0] == pytest.approx(78891.0, rel=1e-6)


def test_out_of_band_falls_back_with_placeholder_provenance():
    # LOFAR 100 MHz is in the FM gap between LBA (10-90) and HBA Low (110-190)
    sefd = station_sefds(get_array("LOFAR", "dutch"), 100.0)
    assert sefd.provenance is Provenance.PLACEHOLDER
    assert "Out of nominal LOFAR receiver bands" in sefd.note
    assert sefd.assumptions and "outside nominal LOFAR receiver bands" in sefd.assumptions


@pytest.mark.parametrize(
    ("telescope", "version", "freq", "bw", "center", "fov"),
    [
        ("LOFAR", "dutch", 144.0, 48.0, "12h00m00s +53d00m00s", 2.0),
        ("ATCA", "6a", 2100.0, 2048.0, "10h00m00s -30d00m00s", 0.5),
        ("ALMA", "cycle11.1", 100000.0, 7500.0, "10h00m00s -23d00m00s", 0.02),
        ("CARMA", "c", 100000.0, 4000.0, "12h00m00s +37d00m00s", 0.02),
        ("SMA", "compact", 230000.0, 12000.0, "12h00m00s +20d00m00s", 0.015),
    ],
)
def test_api_estimate_generate_bundle_and_markdown_provenance(
    client, telescope, version, freq, bw, center, fov
):
    cfg = _obs_config(telescope, freq, bw, version=version, center=center, fov_deg=fov)

    # 1. /api/estimate exposes SEFD value, assumptions, and citations
    est_resp = client.post("/api/estimate", json={"config": cfg})
    assert est_resp.status_code == 200, est_resp.text
    data = est_resp.json()
    assert data["kpis"]["continuum_rms_jy"]["value"] > 0
    assert data["kpis"]["continuum_rms_jy"]["provenance"] == "estimate"
    sefd = data["sefd"]
    assert sefd["provenance"] == "estimate"
    assert sefd["source"]
    assert sefd["assumptions"]
    assert len(sefd["citations"]) >= 1

    # 2. /api/sefd/generate creates valid SKASim antenna SEFD JSON
    gen_resp = client.post(
        "/api/sefd/generate",
        json={
            "telescope": telescope,
            "telescope_version": version,
            "frequency_mhz": freq,
            "bandwidth_mhz": bw,
        },
    )
    assert gen_resp.status_code == 200, gen_resp.text
    gen = gen_resp.json()
    assert gen["filename"] == cfg["noise_injection"]["sefd_file"]
    parsed_sefd = json.loads(gen["json"])
    assert len(parsed_sefd["antennas"]) == get_array(telescope, version).n_stations

    # 3. /api/config/bundle packs the generated SEFD JSON automatically
    bundle_resp = client.post("/api/config/bundle", json={"config": cfg})
    assert bundle_resp.status_code == 200, bundle_resp.text
    with zipfile.ZipFile(io.BytesIO(bundle_resp.content)) as zf:
        names = zf.namelist()
        assert any(n.endswith("/skasim-plan.json") or n == "skasim-plan.json" for n in names)
        sefd_name = cfg["noise_injection"]["sefd_file"]
        assert any(n.endswith(f"/{sefd_name}") or n == sefd_name for n in names)

    # 4. Exported Markdown & JSON summary include SEFD provenance and references
    run = resolve_run(cfg)
    est = estimate_observation(run)
    summary = build_summary_dict(run, est)
    assert summary["sefd"]["citations"]
    md = render_summary_markdown(run, est)
    assert "## SEFD & Sensitivity Provenance" in md
    assert "**References:**" in md
