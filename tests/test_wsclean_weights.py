"""Briggs weights, noise and beam against WSClean 3.7."""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from skasim_planner.estimate import compute_psf_detail
from skasim_planner.estimate.uv import ARCSEC, compute_uv_samples, enu_to_xyz
from skasim_planner.estimate.weighting import compute_weights
from skasim_planner.registry import C_M_S
from skasim_planner.skasim_adapter import resolve_run

# Measurement sets with the planner's uv tracks and unit noise, imaged with WSClean 3.7
# (-weight briggs R, its default padding and weight rank filter). `penalty` is the rms of the
# dirty image times the square root of the number of visibilities. `beam` is the planner's
# half-power ellipse (12 position angles) measured on WSClean's PSF image, in arcsec.
VLA = ("VLA", "a", "10h00m28.6s +02d12m21s", 1500, 1000, 64, 3600, 0.25, 2048)
MEERKAT = ("MeerKAT", None, "10h -30d", 1284, 856, 64, 600, 1.0, 2048)
EMERLIN = ("e-MERLIN", None, "10h +50d", 1510, 512, 128, 14400, 0.02, 2048)
MID = ("SKA-MID-AAstar", None, "10h -30d", 1355, 810, 32, 300, 0.35, 4096)
LOW = ("SKA-LOW-AAstar", None, "10h -30d", 200, 150, 24, 240, 3.0, 2048)
WSCLEAN = [
    (VLA, 0.0, 1.338, (1.139, 1.080)),
    (VLA, -1.0, 1.606, (1.040, 1.005)),
    (VLA, 0.5, 1.120, (1.382, 1.169)),
    (MEERKAT, 0.0, 1.452, (8.583, 6.706)),
    (MEERKAT, -1.0, 2.160, (7.152, 5.560)),
    (EMERLIN, 0.0, 1.107, (0.215, 0.116)),
    (EMERLIN, 0.5, 1.051, (0.235, 0.131)),
    (MID, 0.0, 1.403, (2.468, 2.230)),
    (MID, -1.0, 2.452, (1.575, 1.415)),
    (LOW, 0.0, 1.475, (14.499, 12.182)),
]


def _run(case, robust=0.0, **imaging):
    telescope, version, center, freq, bw, channels, duration, fov, pixels = case
    config = {
        "telescope": telescope,
        "center": center,
        "observation": {
            "frequency_mhz": freq,
            "bandwidth_mhz": bw,
            "n_channels": channels,
            "observation_time_s": duration,
        },
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "fov_deg": fov,
                "pixels": pixels,
                "robust": robust,
                **imaging,
            }
        ],
    }
    if version:
        config["telescope_version"] = version
    return resolve_run(config)


@pytest.mark.parametrize("case,robust,penalty,beam", WSCLEAN)
def test_noise_and_beam_match_wsclean(case, robust, penalty, beam):
    run = _run(case, robust)
    weights = compute_weights(run, compute_uv_samples(run), "cont")
    # e-MERLIN's few baselines leave 2% of noise in the measured rms.
    assert weights.penalty == pytest.approx(penalty, rel=0.02 if case is EMERLIN else 0.01)
    psf = compute_psf_detail(run)
    assert (psf.maj_arcsec, psf.min_arcsec) == pytest.approx(beam, rel=0.01)


def _reference(run, *, padding=1.2, taper=0.0, minuv=0.0):
    """Every visibility on WSClean's weight grid, following its imageweights.cpp."""
    geo = run.geometries["cont"]
    n = math.ceil(geo.effective_pixels * padding)
    n += -n % 4
    du = ARCSEC / (n * geo.effective_cell_size_arcsec)
    a = run.array
    xyz = np.array(enu_to_xyz(a.e, a.n, a.u, a.lat_deg)).reshape(3, -1)
    i, j = np.triu_indices(a.n_stations, 1)
    x, y, z = xyz[:, j] - xyz[:, i]
    h = run.sample_hour_angles(np.arange(run.n_timesteps_up), run.n_timesteps_up)[:, None]
    dec = run.center.dec.rad
    u = np.sin(h) * x + np.cos(h) * y
    v = -np.sin(dec) * (np.cos(h) * x - np.sin(h) * y) + np.cos(dec) * z
    u, v = np.where(v < 0, -u, u), np.abs(v)
    grid = np.zeros((n // 2, n))
    total = 0
    for freq in run.channel_frequencies_mhz:
        scale = freq * 1e6 / C_M_S / du
        col = np.floor(u * scale + n // 2).astype(int).ravel()
        row = np.floor(v * scale).astype(int).ravel()
        ok = (col >= 0) & (col < n) & (row < n // 2)
        np.add.at(grid, (row[ok], col[ok]), 1.0)
        total += ok.size
    robust = run.config.imaging[0].robust
    row, col = np.nonzero(grid)
    w = grid[row, col]
    g = 1 / (1 + w * (5 * 10**-robust) ** 2 * w.sum() / np.sum(w * w))
    gains = np.zeros_like(grid)
    gains[row, col] = g
    # RankFilter(3, 16): the window is [x - 8, x + 8) by [y - 8, y + 8), without empty cells.
    sums = [np.pad(np.cumsum(np.cumsum(m, 0), 1), ((1, 0), (1, 0))) for m in (gains, grid > 0)]
    r1, r2 = np.maximum(row - 8, 0), np.minimum(row + 8, n // 2)
    c1, c2 = np.maximum(col - 8, 0), np.minimum(col + 8, n)
    gain_sum, count = (s[r2, c2] - s[r1, c2] - s[r2, c1] + s[r1, c1] for s in sums)
    g = np.minimum(g, 3 * gain_sum / count)
    q2 = ((col - n // 2 + 0.5) ** 2 + (row + 0.5) ** 2) * du**2
    g = g * np.exp(-((np.pi * taper / ARCSEC) ** 2) * q2 / (4 * np.log(2)))
    g = np.where(q2 >= minuv**2, g, 0)
    return math.sqrt(total * np.sum(w * g * g)) / np.sum(w * g)


@pytest.mark.parametrize("robust", [-2.0, -1.0, 0.0])
@pytest.mark.parametrize(
    "case",
    [
        ("VLA", "a", "10h +30d", 1500, 1000, 32, 1800, 0.25, 1024),
        ("VLA", "a", "10h +30d", 1500, 1000, 32, 1800, 1.0, 4096),
        ("ATCA", "6a", "10h -45d", 2100, 2048, 64, 7200, 0.6, 2048),
    ],
)
def test_penalty_matches_a_full_weight_grid(case, robust):
    run = _run(case, robust)
    weights = compute_weights(run, compute_uv_samples(run), "cont")
    assert weights.penalty == pytest.approx(_reference(run), rel=0.01)


def test_padding_taper_and_uv_cut():
    case = ("VLA", "a", "10h +30d", 1500, 1000, 32, 1800, 0.25, 1024)
    for imaging, reference in (
        ({"padding": 2.0}, {"padding": 2.0}),
        ({"wsclean_command": "wsclean -taper-gaussian 2asec"}, {"taper": 2.0}),
        ({"wsclean_command": "wsclean -minuv-l 20000"}, {"minuv": 20000.0}),
    ):
        run = _run(case, 0.0, **imaging)
        weights = compute_weights(run, compute_uv_samples(run), "cont")
        assert weights.penalty == pytest.approx(_reference(run, **reference), rel=0.01), imaging


def test_cube_channels_are_weighted_one_by_one():
    """WSClean gives each output channel its own weights, unless told to use the whole band."""
    case = ("VLA", "a", "10h +30d", 1500, 1000, 32, 1800, 0.25, 1024)
    single = ("VLA", "a", "10h +30d", 1500, 1000 / 32, 1, 1800, 0.25, 1024)
    penalties = {}
    for name, run in {
        "cube": _run(case, 0.0, spectral_mode="cube"),
        "channel": _run(single, 0.0, spectral_mode="continuum"),
        "continuum": _run(case, 0.0, spectral_mode="continuum"),
        "mf": _run(case, 0.0, spectral_mode="cube", wsclean_command="wsclean -mf-weighting"),
    }.items():
        uv = compute_uv_samples(run)
        weights = compute_weights(run, uv, "cont")
        penalties[name] = weights.penalty
        assert np.all(weights.gain_on(uv).any(axis=(0, 2)))
    assert penalties["cube"] == pytest.approx(penalties["channel"], rel=0.01)
    assert penalties["mf"] == pytest.approx(penalties["continuum"], rel=1e-9)
    assert penalties["continuum"] > 1.03 * penalties["cube"]


def test_strips_and_cache_do_not_change_the_weights(monkeypatch):
    from skasim_planner.estimate import weighting

    run = _run(("VLA", "a", "10h +30d", 1500, 1000, 16, 600, 1.0, 4096), -0.5)
    uv = compute_uv_samples(run)
    weighting._FINE_CACHE.clear()
    first = compute_weights(run, uv, "cont")
    cached = compute_weights(run, uv, "cont")
    weighting._FINE_CACHE.clear()
    monkeypatch.setattr(weighting, "_FINE_CELLS_PER_STRIP", 3_000_000)
    strips = compute_weights(run, uv, "cont")
    for other in (cached, strips):
        assert other.penalty == first.penalty
        assert np.array_equal(other.gain, first.gain)
        for a, b in zip(other.beam_cells(), first.beam_cells(), strict=True):
            assert np.array_equal(a, b)


def test_passes_with_other_weights_do_not_share_results():
    """The server keeps weights and beams; a pass must not get those of another one."""
    from skasim_planner.api import create_app, routes

    observation = {"frequency_mhz": 1284, "bandwidth_mhz": 200, "n_channels": 64}
    config = {
        "telescope": "MeerKAT",
        "center": "10h -30d",
        "observation": {**observation, "observation_time_s": 600},
        "imaging": [
            {"tag": tag, "imager": "wsclean", "fov_deg": 0.5, "pixels": 2048, **settings}
            for tag, settings in {
                "cont": {"spectral_mode": "continuum"},
                "line": {"spectral_mode": "cube"},
                "wide": {"spectral_mode": "cube", "channels_out": 4},
                "mf": {"spectral_mode": "cube", "wsclean_command": "wsclean -mf-weighting"},
                "padded": {"spectral_mode": "continuum", "padding": 2.0},
            }.items()
        ],
    }
    tags = [block["tag"] for block in config["imaging"]]
    with TestClient(create_app()) as client:

        def factor(tag):
            reply = client.post("/api/estimate", json={"config": config, "active_tag": tag})
            assert reply.status_code == 200, reply.text
            return reply.json()["kpis"]["weighting_factor"]["value"]

        alone = {}
        for tag in tags:
            routes._PSF_CACHE.clear()
            alone[tag] = factor(tag)
        routes._PSF_CACHE.clear()
        assert {tag: factor(tag) for tag in tags} == alone
        assert {tag: factor(tag) for tag in reversed(tags)} == alone
    assert len({alone[tag] for tag in ("cont", "line", "wide", "padded")}) == 4
    assert alone["mf"] == pytest.approx(alone["cont"], rel=1e-9)


def test_simultaneous_requests_keep_their_own_gains(monkeypatch):
    """Two robust values share one density; a request in between must not change the beam."""
    from skasim_planner.estimate import weighting

    case = ("VLA", "a", "10h +30d", 1500, 1000, 16, 600, 1.0, 2048)
    uv = compute_uv_samples(_run(case))
    natural_ish, uniform_ish = (compute_weights(_run(case, r), uv, "cont") for r in (1.0, -1.0))
    expected = uniform_ish.beam_cells()[2]
    cell_centres = weighting._FineCells.uv

    def interrupted(fine):
        monkeypatch.setattr(weighting._FineCells, "uv", cell_centres)
        natural_ish.beam_cells()
        return cell_centres(fine)

    monkeypatch.setattr(weighting._FineCells, "uv", interrupted)
    assert np.array_equal(uniform_ish.beam_cells()[2], expected)


@pytest.mark.parametrize("robust", [-2.0, 0.0])
def test_beam_of_one_wide_output_channel_is_that_of_the_band(robust):
    """The beam image must resolve the fringes of the highest frequency, not of the centre."""
    case = ("MeerKAT", None, "10h -30d", 1284, 800, 64, 3600, 1.0, 4096)
    band = compute_psf_detail(_run(case, robust, spectral_mode="continuum"))
    channel = compute_psf_detail(_run(case, robust, spectral_mode="cube", channels_out=1))
    assert channel.maj_arcsec == pytest.approx(band.maj_arcsec, rel=0.001)
    assert channel.min_arcsec == pytest.approx(band.min_arcsec, rel=0.001)
