"""CLEAN residuals in the sky preview: CLEAN depth, outside sources and direct-sum accuracy."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from fastapi.testclient import TestClient
from test_estimate_physics import reference

from skasim_planner.api import create_app
from skasim_planner.estimate import residuals as residuals_module
from skasim_planner.estimate.preview import model_plane, render_sky_preview, spec_freqs
from skasim_planner.estimate.primary_beam import resolve_primary_beam
from skasim_planner.estimate.projection import off_deg
from skasim_planner.estimate.psf import VisibilityGrid, compute_psf
from skasim_planner.estimate.residuals import (
    _LEVEL0_CACHE,
    PAD,
    ZONE,
    CleanSettings,
    SplitContext,
    clean_depth,
    clean_settings,
    component_table,
    prepare_split,
)
from skasim_planner.estimate.uv import compute_uv_samples, uv_chunks
from skasim_planner.estimate.weighting import compute_weights
from skasim_planner.models import build_inline_catalogue
from skasim_planner.models.demos import demo_frii
from skasim_planner.registry import filter_array
from skasim_planner.skasim_adapter import resolve_run


def catalogue(*sources):
    return build_inline_catalogue(
        [
            dict(flux_jy=s, spectral_index=0, east_offset_arcsec=e, north_offset_arcsec=n)
            for s, e, n in sources
        ],
        150,
        -30,
        "test",
    )


def field(run):
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "cont")
    return run, "cont", compute_psf(run, uv, weights), weights


# ---------------------------------------------------------------------------------------------
# CLEAN depth
# ---------------------------------------------------------------------------------------------


def test_clean_depth_rules():
    peaks, one = np.array([1.0]), np.ones(1)
    # No deconvolution: everything stays in the residual.
    assert (
        clean_depth(CleanSettings(False, 0, 0.1, 0, 0), peaks, one, 0, 0).threshold_jy == math.inf
    )
    assert clean_depth(CleanSettings(True, 0, 0.1, 0, 0), peaks, one, 0, 0).limited_by == "niter"
    # One 1 Jy component, no noise: ln(1/T)/(-ln 0.9) = niter iterations.
    d = clean_depth(CleanSettings(True, 10, 0.1, 0, 0), peaks, one, 0, 0)
    assert d.limited_by == "niter"
    assert d.threshold_jy == pytest.approx(math.exp(-10 * -math.log(0.9)), rel=1e-6)
    # An auto-threshold reached within the budget stops CLEAN there.
    d = clean_depth(CleanSettings(True, 10_000, 0.1, 0, 3), peaks, one, 1e-5, 100)
    assert (d.threshold_jy, d.limited_by) == (pytest.approx(3e-5), "auto-threshold")
    # The absolute threshold wins when it is the higher one.
    d = clean_depth(CleanSettings(True, 10_000, 0.1, 1e-3, 3), peaks, one, 1e-5, 100)
    assert (d.threshold_jy, d.limited_by) == (pytest.approx(1e-3), "threshold")
    # Noise alone: the depth uses the whole budget on noise peaks, near a few sigma.
    d = clean_depth(CleanSettings(True, 5000, 0.1, 0, 0), np.zeros(0), np.zeros(0), 1.0, 1e6)
    assert 2.5 < d.threshold_jy < 4.5


def pass_run(extra_flags=None, **imaging):
    return resolve_run(
        dict(
            telescope="SKA-MID-AAstar",
            center="10h -30d",
            observation=dict(
                frequency_mhz=1400, bandwidth_mhz=25, n_channels=8, observation_time_s=600
            ),
            imaging=[dict(tag="cont", pixels=1024, fov_deg=0.7, **imaging)],
        ),
        extra_flags=extra_flags,
    )


def test_clean_settings_parse_wsclean_flags():
    run = pass_run(
        imager="wsclean",
        wsclean_command="wsclean -threshold 0.5mJy -gain 0.2 -auto-threshold 4 -niter 7",
        clean_iterations=2000,
        auto_threshold=3,
    )
    s = clean_settings(run, "cont")
    assert (s.cleans, s.niter, s.gain, s.auto_threshold) == (True, 2000, 0.2, 3.0)
    assert s.threshold_jy == pytest.approx(5e-4)
    # Without the field, SKASim adds its default after the command's -auto-threshold.
    default = pass_run(imager="wsclean", wsclean_command="wsclean -auto-threshold 4")
    assert clean_settings(default, "cont").auto_threshold == pytest.approx(0.3)
    assert not clean_settings(pass_run(imager="oskar-dirty"), "cont").cleans
    assert s.multiscale  # SKASim passes -multiscale by default on continuum passes
    assert not clean_settings(pass_run(imager="wsclean", multiscale=False), "cont").multiscale


def test_clean_settings_later_flags_win_and_multiscale_is_flagged():
    """The pass's extra flags come after its command; like parse_extra, the last one wins."""
    run = pass_run(
        extra_flags={"cont": "-gain 0.05 -threshold 20uJy -multiscale"},
        imager="wsclean",
        wsclean_command="wsclean -gain 0.2 -threshold 1mJy",
    )
    s = clean_settings(run, "cont")
    assert s.gain == pytest.approx(0.05) and s.threshold_jy == pytest.approx(2e-5)
    assert s.multiscale
    assert clean_depth(s, np.ones(1), np.ones(1), 0, 0).multiscale


# ---------------------------------------------------------------------------------------------
# Accuracy against direct sums
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_field():
    """40 MID stations, 10 minutes, with smearing switched off so a direct sum is exact."""
    run = reference(duration=600)
    keep = np.sort(np.random.default_rng(3).choice(run.array.n_stations, 40, replace=False))
    flagged = tuple(np.setdiff1d(np.arange(run.array.n_stations), keep))
    array = filter_array(run.array, flagged)
    sefd = run.sefd.model_copy(update={"value": np.asarray(run.sefd.value)[keep]})
    return field(replace(run, array=array, flagged_stations=flagged, sefd=sefd, dump_time_s=1e-6))


def direct_sum(
    run, weights, src, pixels, cs_deg, band_cs_deg=None, *, freqs=None, nt=None, gain_factor=None
):
    """Direct image of a unit point source, by default over every dump and 16 sub-bands.

    Same imaging weights, uv limit and pixel averaging as the preview. The robust gain of a
    sample is read at its uv position scaled to the weights' nearest sub-band frequency, where
    the density grid is tabulated (the real density counts every channel).
    """
    f0, bw = run.channel_frequencies_mhz.mean(), run.grid.bandwidth_mhz
    if freqs is None:
        freqs = f0 + ((np.arange(16) + 0.5) / 16 - 0.5) * bw
    freqs = np.asarray(freqs)
    ref = np.asarray(
        weights.density.frequencies_mhz
        if weights.density.frequencies_mhz is not None
        else weights.frequencies_mhz,
        dtype=float,
    )
    ratio = ref[np.abs(freqs[:, None] - ref[None, :]).argmin(axis=1)] / freqs
    cell = np.deg2rad(cs_deg)
    lim = 1 / (2 * np.deg2rad(band_cs_deg or cs_deg))
    dl = np.deg2rad(pixels[0] - src[0])
    dm = np.deg2rad(pixels[1] - src[1])
    num, sw = np.zeros(len(dl)), 0.0
    row = 0
    for k, u, v in uv_chunks(run, nt or run.n_timesteps, freqs):
        if k == 0:
            time = slice(row, row + len(u))
            row += len(u)
        wt = weights.density.natural * weights.sample_gain(u, v, density_scale=ratio[k])
        sw += 2 * wt.sum()
        keep = (abs(u) < lim) & (abs(v) < lim)
        uu, vv = u[keep], v[keep]
        ww = wt[keep] * np.sinc(uu * cell) * np.sinc(vv * cell)
        angle = 2 * np.pi * (np.outer(dl, uu) + np.outer(dm, vv))
        if gain_factor is None:
            num += 2 * (np.cos(angle) @ ww)
        else:
            change = gain_factor[time][keep]
            num += 2 * (np.cos(angle) @ (ww * change.real) - np.sin(angle) @ (ww * change.imag))
    return num / sw


@pytest.mark.parametrize(
    "zoom,centre,offset_deg,band_limited,tol,size",
    [
        (1, (0.0, 0.0), (0.61, 0.17), False, 0.1, 128),  # source outside the image, full field
        (4, (0.30, 0.05), (0.395, 0.02), False, 0.1, 128),  # zoomed on the edge, just outside
        (4, (0.0, 0.0), (0.62, 0.15), True, 0.1, 128),  # zoomed in the centre, far source
        # At the edge of the level-1 zone, where periodic copies of the padded grid are nearest.
        (4, (0.30, 0.0), (0.30 + 0.97 * ZONE * 0.175, 0.02), False, 0.08, 128),
        # The largest preview: a 2560-cell padded grid, still Kaiser-Bessel oversampled.
        (1, (0.0, 0.0), (0.61, 0.17), False, 0.1, 512),
        # The gain of a sparse 10 min track changes from cell to cell, and the preview and the sum
        # sample it at different dumps.
        (4, (0.30, 0.0), (0.30 + 0.97 * ZONE * 0.175, 0.02), False, 0.13, 512),
    ],
)
def test_residual_layer_matches_direct_sum(
    small_field, zoom, centre, offset_deg, band_limited, tol, size
):
    run, tag, psf, weights = small_field
    cat = catalogue((1.0, offset_deg[0] * 3600, offset_deg[1] * 3600))
    cols = cat.source_columns
    src = off_deg(cols.ra, cols.dec, run.center.ra.deg, run.center.dec.deg)
    p = render_sky_preview(
        run,
        tag,
        psf,
        weights,
        1e-6,
        models=[cat],
        zoom=zoom,
        center_l_deg=centre[0],
        center_m_deg=centre[1],
        size=size,
        noise=False,
        residuals=True,
    )
    assert p.residuals.outside_count == 1 and p.residuals.levels == (1 if zoom == 1 else 2)
    freqs, shares = spec_freqs(run, weights)
    apparent = component_table(
        run, [cat], freqs, shares, "I", effective_beam=resolve_primary_beam(run, weights=weights)
    ).flux[0]
    cs = p.cell_arcsec / 3600
    rows, cols_px = np.random.default_rng(5).integers(0, size, (2, 80))
    pix = (p.center_l_deg - (cols_px - size // 2) * cs, p.center_m_deg - (rows - size // 2) * cs)
    ef = run.geometries[tag].effective_fov_deg
    truth = apparent * direct_sum(
        run,
        weights,
        (float(src[0][0]), float(src[1][0])),
        pix,
        cs,
        ef / size if band_limited else None,
    )
    got = p.image[rows, cols_px]
    rms = np.sqrt(np.mean(truth**2))
    assert np.sqrt(np.mean((got - truth) ** 2)) < tol * rms
    assert np.corrcoef(got, truth)[0, 1] > 0.99


@pytest.mark.parametrize("size", [256, 512])
def test_plain_dirty_view_matches_direct_sum(small_field, size):
    """Without residuals, the dirty view of an off-centre source matches a direct sum.

    At size 512 the residual grids are 2560 cells: Kaiser-Bessel gridding must still be
    oversampled there, since the deapodization assumes the convolution was applied.
    """
    assert VisibilityGrid(PAD * 512, "kaiser_bessel").scale >= 2
    run, tag, psf, weights = small_field
    cat = catalogue((1.0, 0.45 * 3600, 0.35 * 3600))
    cols = cat.source_columns
    src = off_deg(cols.ra, cols.dec, run.center.ra.deg, run.center.dec.deg)
    p = render_sky_preview(
        run, tag, psf, weights, 1e-6, models=[cat], size=size, view="dirty", noise=False
    )
    freqs, shares = spec_freqs(run, weights)
    apparent = component_table(
        run, [cat], freqs, shares, "I", effective_beam=resolve_primary_beam(run, weights=weights)
    ).flux[0]
    cs = p.cell_arcsec / 3600
    rows, cols_px = np.random.default_rng(5).integers(0, size, (2, 80))
    pix = (p.center_l_deg - (cols_px - size // 2) * cs, p.center_m_deg - (rows - size // 2) * cs)
    truth = apparent * direct_sum(run, weights, (float(src[0][0]), float(src[1][0])), pix, cs)
    got = p.image[rows, cols_px]
    # 5-subband snapshot density grid (F-08b) is slightly sparser at nt=43 vs 75 dumps (~7.5%).
    assert np.sqrt(np.mean((got - truth) ** 2)) < 0.08 * np.sqrt(np.mean(truth**2))
    assert np.corrcoef(got, truth)[0, 1] > 0.99


# ---------------------------------------------------------------------------------------------
# Behaviour in the preview
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mid_field():
    return field(reference(duration=1800))


def test_bright_inside_source_is_cleaned_to_the_depth(mid_field):
    run, tag, psf, weights = mid_field
    cat = catalogue((1.0, 0.0, 0.0))
    opts = dict(models=[cat], zoom=32, noise=False)
    plain = render_sky_preview(run, tag, psf, weights, 4.66e-6, **opts)
    res = render_sky_preview(run, tag, psf, weights, 4.66e-6, residuals=True, **opts)
    layer = res.residuals
    depth = layer.depth.threshold_jy
    assert layer.depth.limited_by == "niter" and 0 < depth < 1e-3
    # The restored peak keeps the flux; what is left is the remainder at the CLEAN depth.
    assert res.image.max() == pytest.approx(plain.image.max(), rel=1e-3)
    freqs, shares = spec_freqs(run, weights)
    apparent = component_table(
        run, [cat], freqs, shares, "I", effective_beam=resolve_primary_beam(run, weights=weights)
    ).flux[0]
    # The remainder is the depth's share of the apparent flux, drawn with the dirty beam.
    assert layer.image.max() == pytest.approx(depth / apparent * plain.image.max(), rel=0.05)
    assert layer.outside_count == 0


def test_zoom_does_not_turn_inside_sources_into_outside_ones(mid_field):
    """A bright source inside the image but outside a zoomed view leaves only its remainder."""
    run, tag, psf, weights = mid_field
    cat = catalogue((1.0, 0.2 * 3600, 0.0))  # inside the 0.7 deg image
    opts = dict(models=[cat], zoom=16, noise=False, size=128)
    restored = render_sky_preview(run, tag, psf, weights, 4.66e-6, residuals=True, **opts)
    dirty = render_sky_preview(
        run, tag, psf, weights, 4.66e-6, view="dirty", residuals=True, **opts
    )
    freqs, shares = spec_freqs(run, weights)
    apparent = component_table(
        run, [cat], freqs, shares, "I", effective_beam=resolve_primary_beam(run, weights=weights)
    ).flux[0]
    fraction = restored.residuals.depth.threshold_jy / apparent
    assert restored.residuals.outside_count == 0 and 0 < fraction < 1e-3
    assert restored.image.std() == pytest.approx(fraction * dirty.image.std(), rel=0.02)


def test_dirty_view_draws_every_source_whatever_the_switch(mid_field):
    run, tag, psf, weights = mid_field
    cat = catalogue((1.0, 20.0, -10.0), (0.3, -60.0, 40.0))
    opts = dict(models=[cat], zoom=32, noise=False, view="dirty", size=128)
    off = render_sky_preview(run, tag, psf, weights, 4.66e-6, **opts)
    on = render_sky_preview(run, tag, psf, weights, 4.66e-6, residuals=True, **opts)
    np.testing.assert_array_equal(off.image, on.image)
    assert off.residuals.depth.limited_by == "dirty view"
    # Exact placement: the brightest pixels agree with a direct sum over the visibilities.
    cols = cat.source_columns
    src = off_deg(cols.ra[:1], cols.dec[:1], run.center.ra.deg, run.center.dec.deg)
    r, c = np.unravel_index(np.argmax(off.image), off.image.shape)
    rows, cols_px = np.array([r, r, r + 1, r - 1]), np.array([c, c + 1, c, c])
    cs = off.cell_arcsec / 3600
    pix = (off.center_l_deg - (cols_px - 64) * cs, off.center_m_deg - (rows - 64) * cs)
    truth = direct_sum(run, weights, (float(src[0][0]), float(src[1][0])), pix, cs)
    np.testing.assert_allclose(off.image[rows, cols_px], truth, rtol=0.01)
    # A source inside the image but far beyond the zoomed view's padded grid still shows.
    far = render_sky_preview(run, tag, psf, weights, 4.66e-6, **{**opts, "models": [catalogue(
        (1.0, 0.2 * 3600, 0.0))]})  # fmt: skip
    assert far.image.std() > 1e-5
    # The noise is the same realisation and level either way.
    noisy = dict(opts, noise=True, seed=3)
    a = render_sky_preview(run, tag, psf, weights, 4.66e-6, **noisy)
    b = render_sky_preview(run, tag, psf, weights, 4.66e-6, residuals=True, **noisy)
    np.testing.assert_array_equal(a.image, b.image)
    assert a.sigma_jy == b.sigma_jy > 0


def test_channel_dirty_peak_matches_the_continuum_view():
    """Channels off the weights' sub-band frequencies read the robust gain at scaled uv.

    Without that, samples at other frequencies land in density cells that were never filled
    (zero gain): the plain per-channel path (FITS cubes) over-read a 1 Jy peak by up to 40%.
    """
    import io

    from astropy.io import fits

    from skasim_planner.estimate.preview import render_sky_preview_fits

    cfg = dict(
        telescope="SKA-MID-AAstar",
        center="10h -30d",
        observation=dict(
            frequency_mhz=1393.24, bandwidth_mhz=25, n_channels=10, observation_time_s=1800
        ),
        noise_injection=dict(enabled=True, sefd_file="injected.json"),
        imaging=[
            dict(
                tag="cube", imager="wsclean", spectral_mode="cube", robust=0, pixels=8192,
                fov_deg=0.7,
            )
        ],
    )  # fmt: skip
    run = resolve_run(cfg)
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "cube")
    psf = compute_psf(run, uv, weights)
    cat = catalogue((1.0, 0.0, 0.0))
    opts = dict(models=[cat], zoom=32, size=64, noise=False, view="dirty")
    cont = render_sky_preview(run, "cube", psf, weights, 1e-5, **opts).image.max()
    for ch in (0, 9):
        chan = render_sky_preview(run, "cube", psf, weights, 1e-5, channel=ch, **opts)
        assert chan.image.max() == pytest.approx(cont, rel=0.01)
    data, is_cube, _ = render_sky_preview_fits(run, "cube", psf, weights, 1e-5, **opts)
    assert is_cube
    with fits.open(io.BytesIO(data)) as hdul:
        peaks = hdul[0].data.max(axis=(1, 2))
    np.testing.assert_allclose(peaks, cont, rtol=0.01)


def test_residuals_off_leaves_the_preview_unchanged(mid_field):
    run, tag, psf, weights = mid_field
    cat = catalogue((1.0, 0.6 * 3600, 0.0))
    a = render_sky_preview(run, tag, psf, weights, 4.66e-6, models=[cat], seed=4)
    b = render_sky_preview(run, tag, psf, weights, 4.66e-6, models=[cat], seed=4, residuals=False)
    assert a.residuals is None and np.array_equal(a.image, b.image)


def test_preview_api_reports_residuals_and_estimate_notes_outside_sources():
    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        default = client.get("/api/presets").json()["default_state"]
        default["config"]["observation"]["observation_time_s"] = 1800
        demos = client.post("/api/models/demos", json={}).json()
        req = {
            "config": default["config"],
            "extra_flags": default["extra_flags"],
            "active_tag": "cont",
            "session_id": demos["session_id"],
            "model_ids": [m["model_id"] for m in demos["models"]],
        }
        plain = client.post("/api/preview", json={**req, "size": 64})
        assert json.loads(plain.headers["X-Preview-Meta"])["residuals"] is None
        res = client.post("/api/preview", json={**req, "size": 64, "residuals": True})
        assert res.status_code == 200
        meta = json.loads(res.headers["X-Preview-Meta"])["residuals"]
        assert meta["limited_by"] in ("niter", "threshold", "auto-threshold")
        assert meta["threshold_jy"] > 0 and meta["outside_count"] > 0
        assert meta["layer_rms_jy"] > 0
        # Default continuum WSClean pass inherits SKASim's -multiscale and -auto-mask 3.0.
        assert meta["multiscale"] is True and 0 < meta["uncleaned_fraction"] < 1
        assert meta["auto_mask"] == pytest.approx(3.0) and meta["auto_mask_unmodelled"] is True
        assert meta["layer_rms_display_jy"] > 0
        assert meta["layer_rms_jy"] >= meta["layer_rms_display_jy"]
        # The dirty view ignores the switch: same pixels and header, no CLEAN layer rms.
        dirty = [
            client.post("/api/preview", json={**req, "size": 64, "view": "dirty", "residuals": r})
            for r in (False, True)
        ]
        assert dirty[0].content == dirty[1].content
        assert dirty[0].headers["X-Preview-Meta"] == dirty[1].headers["X-Preview-Meta"]
        dmeta = json.loads(dirty[0].headers["X-Preview-Meta"])["residuals"]
        assert dmeta["limited_by"] == "dirty view" and dmeta["uncleaned_fraction"] == 1.0
        assert dmeta["layer_rms_jy"] is None and dmeta["layer_rms_display_jy"] is None
        assert dmeta["outside_count"] == meta["outside_count"]
        disabled_cfg = {
            **req["config"],
            "imaging": [
                {**blk, "multiscale": False} if blk["tag"] == "cont" else blk
                for blk in req["config"]["imaging"]
            ],
        }
        no_ms = client.post(
            "/api/preview", json={**req, "config": disabled_cfg, "size": 64, "residuals": True}
        )
        assert json.loads(no_ms.headers["X-Preview-Meta"])["residuals"]["multiscale"] is False
        flagged = {
            **req,
            "config": disabled_cfg,
            "extra_flags": {**req["extra_flags"], "cont": "-multiscale"},
        }
        ms = client.post("/api/preview", json={**flagged, "size": 64, "residuals": True})
        assert json.loads(ms.headers["X-Preview-Meta"])["residuals"]["multiscale"] is True
        checks = client.post("/api/estimate", json=req).json()["checks"]
        assert any(c["code"] == "outside_sources" for c in checks)


@pytest.mark.parametrize("channel,n", [(None, 256), (1393.0, 256), (1393.0, 2560)])
def test_exact_sidelobe_sampling_respects_the_sample_cap(small_field, monkeypatch, channel, n):
    run, tag, psf, weights = small_field
    seen = {}

    def fake_grid(*args, n_dumps=None, frequencies_mhz=None, **kwargs):
        seen["n_dumps"], seen["nf"] = n_dumps, len(frequencies_mhz)
        raise RuntimeError("stop")

    monkeypatch.setattr(residuals_module, "grid_visibilities", fake_grid)
    # At n = 2560 a single channel's anti-grating minimum (42 dumps) exceeds the budget.
    monkeypatch.setattr(residuals_module, "MAX_SAMPLES", 20_000)
    beam = (psf.maj_arcsec, psf.min_arcsec, psf.pa_deg)
    ctx = SplitContext(
        run, tag, weights, (1393.0,), (1.0,), "I", beam, beam, exact=True, channel_freq_mhz=channel
    )
    with pytest.raises(RuntimeError):
        residuals_module._sidelobe_transfer(ctx, n, 1e-4)
    nb = 40 * 39 // 2
    assert seen["n_dumps"] < run.n_timesteps
    assert seen["n_dumps"] * seen["nf"] * nb <= residuals_module.MAX_SAMPLES


def test_channel_sidelobe_sampling_respects_the_sample_cap_on_a_long_low_track():
    run = reference(low=True, duration=8 * 3600)
    nb = len(run.array.e) * (len(run.array.e) - 1) // 2
    for n in (1280, 2560):
        nt, freqs = residuals_module.sidelobe_sampling(run, n, 200.0)
        assert len(freqs) == 1 and 1 <= nt * nb <= residuals_module.MAX_SAMPLES


# ---------------------------------------------------------------------------------------------
# The cleaned / uncleaned split
# ---------------------------------------------------------------------------------------------


def split_context(run, tag, psf, weights):
    freqs, shares = spec_freqs(run, weights)
    beam = (float(psf.maj_arcsec), float(psf.min_arcsec), float(psf.pa_deg))
    return SplitContext(run, tag, weights, tuple(freqs), tuple(shares), "I", beam, beam)


def test_nothing_cleaned_reports_no_uncleaned_flux_on_an_empty_sky(small_field):
    """Without deconvolution all inside flux stays uncleaned, but an empty sky has none."""
    run, tag, psf, weights = small_field
    ctx = split_context(run, tag, psf, weights)
    assert prepare_split(ctx, (), 0.0, dirty=True).uncleaned_fraction == 0.0
    inside = catalogue((1.0, 0.0, 0.0))
    assert prepare_split(ctx, (inside,), 0.0, dirty=True).uncleaned_fraction == 1.0
    outside = catalogue((1.0, 0.61 * 3600, 0.17 * 3600))
    assert prepare_split(ctx, (outside,), 0.0, dirty=True).uncleaned_fraction == 0.0


def test_image_model_split_is_zoom_invariant_and_conserves_flux(mid_field):
    run, tag, psf, weights = mid_field
    frii = demo_frii(150.0, -30.0)  # inside the image, 5' E and 3' N of the centre
    ctx = split_context(run, tag, psf, weights)
    split = prepare_split(ctx, (frii,), 4.66e-6)
    assert math.isfinite(split.depth.threshold_jy)
    assert 0 < split.uncleaned_fraction < 0.2
    ef = run.geometries[tag].effective_fov_deg
    shares = []
    for zoom in (1, 4, 16):
        cs = ef / (128 * zoom)
        cl, cm = (0.0, 0.0) if zoom == 1 else (5 / 60, 3 / 60)
        args = (ctx.freqs, ctx.shares, 256, cs, cl, cm, True)
        whole = model_plane(run, (frii,), *args)
        cleaned = model_plane(run, split.cleaned_images, *args)
        left = model_plane(run, split.uncleaned_images, *args)
        np.testing.assert_allclose(cleaned + left, whole, atol=1e-6 * whole.max())
        shares.append(left.sum() / whole.sum())
        p = render_sky_preview(
            run, tag, psf, weights, 4.66e-6, models=[frii], zoom=zoom, center_l_deg=cl,
            center_m_deg=cm, size=64, noise=False, residuals=True,
        )  # fmt: skip
        assert p.residuals.uncleaned_fraction == pytest.approx(split.uncleaned_fraction)
    assert 0 < shares[0] < 0.2
    np.testing.assert_allclose(shares, shares[0], rtol=0.02)


def gaussian_catalogue(flux, major, minor, pa):
    return build_inline_catalogue(
        [
            dict(
                flux_jy=flux, spectral_index=0, east_offset_arcsec=0, north_offset_arcsec=0,
                major_axis_arcsec=major, minor_axis_arcsec=minor, pa_deg=pa,
            )
        ],
        150,
        -30,
        "gaussian",
    )  # fmt: skip


@pytest.mark.parametrize(
    "sky,centre",
    [
        ("point", (0.0, 0.0)),
        ("gaussian", (0.0, 0.0)),
        ("frii", (5 / 60, 3 / 60)),
    ],
)
def test_inside_residual_stays_at_the_clean_depth(mid_field, sky, centre):
    """CLEAN stops on the dirty image, so what it leaves inside the image peaks near T."""
    run, tag, psf, weights = mid_field
    model = {
        "point": lambda: catalogue((0.05, 0.0, 0.0)),
        "gaussian": lambda: gaussian_catalogue(0.05, 10.0, 8.0, 30.0),
        "frii": lambda: demo_frii(150.0, -30.0),
    }[sky]()
    for zoom in (16, 32):
        p = render_sky_preview(
            run, tag, psf, weights, 4.66e-6, models=[model], zoom=zoom, center_l_deg=centre[0],
            center_m_deg=centre[1], size=128, noise=False, residuals=True,
        )  # fmt: skip
        depth = p.residuals.depth.threshold_jy
        assert p.residuals.outside_count == 0 and math.isfinite(depth)
        assert 0.8 * depth < p.residuals.image.max() <= 1.15 * depth


def test_level0_cache_keys_on_content(mid_field):
    run, tag, psf, weights = mid_field
    _LEVEL0_CACHE.clear()

    def render(r):
        sky = (catalogue((0.01, 600.0, 300.0)),)  # freshly built, equal descriptors each time
        return render_sky_preview(
            r, tag, psf, weights, 4.66e-6, models=sky, zoom=4, size=64, noise=False,
            residuals=True,
        )  # fmt: skip

    first = render(run)
    assert first.residuals.levels == 2
    assert (_LEVEL0_CACHE.hits, _LEVEL0_CACHE.misses) == (0, 1)
    again = render(run)
    assert (_LEVEL0_CACHE.hits, _LEVEL0_CACHE.misses) == (1, 1)
    np.testing.assert_array_equal(again.image, first.image)
    ra, dec = run.center.ra.deg, run.center.dec.deg
    render(replace(run, center=SkyCoord(ra + 0.05, dec, unit="deg")))
    assert (_LEVEL0_CACHE.hits, _LEVEL0_CACHE.misses) == (1, 2)


def test_empty_sky_and_generated_singleton_get_a_residual_layer(mid_field):
    run, tag, psf, weights = mid_field
    opts = dict(size=64, noise=False, residuals=True)
    empty = render_sky_preview(run, tag, psf, weights, 4.66e-6, models=[], **opts)
    assert empty.residuals is not None and not empty.residuals.image.any()
    # The reference run has no models: its legacy generated 10 Jy source is in the split.
    assert not run.models and run.config.source_flux_jy == [10.0]
    opts.update(zoom=32, size=128)
    single = render_sky_preview(run, tag, psf, weights, 4.66e-6, **opts)
    depth = single.residuals.depth.threshold_jy
    assert 0.8 * depth < single.residuals.image.max() <= 1.15 * depth
    plain = render_sky_preview(run, tag, psf, weights, 4.66e-6, zoom=32, size=128, noise=False)
    assert single.image.max() == pytest.approx(plain.image.max(), rel=1e-3)


def test_residual_layer_full_resolution_rms_and_sigma_ref(mid_field):
    run, tag, psf, weights = mid_field
    # Uniformly distributed faint uncleaned sources (below the CLEAN depth).
    rng = np.random.default_rng(11)
    offs = rng.uniform(-1100.0, 1100.0, (120, 2))
    sky = [catalogue(*[(10e-6, float(e), float(n)) for e, n in offs])]
    opts = dict(models=sky, size=256, noise=True, seed=1, residuals=True)
    z1 = render_sky_preview(run, tag, psf, weights, 4.66e-6, zoom=1, **opts)
    z8 = render_sky_preview(run, tag, psf, weights, 4.66e-6, zoom=8, **opts)
    # Zoom 1 display pixels strongly average the dirty beam; zooming in reduces the factor.
    assert z1.residuals.rms_scale > 1.5
    assert z8.residuals.rms_scale < z1.residuals.rms_scale
    disp1 = float(z1.residuals.image.std(dtype=np.float64))
    disp8 = float(z8.residuals.image.std(dtype=np.float64))
    full1 = disp1 * z1.residuals.rms_scale
    full8 = disp8 * z8.residuals.rms_scale
    # Full-resolution correction keeps zoom-1 and zoom-8 rms consistent (display rms drops ~2x).
    assert disp1 < 0.65 * disp8
    assert abs(full1 - full8) / full8 < 0.25
    # When sources lie inside level 1 at zoom 16, the correction approaches 1.
    central = [catalogue((10e-6, 15.0, -10.0), (10e-6, -20.0, 12.0))]
    z16 = render_sky_preview(
        run,
        tag,
        psf,
        weights,
        4.66e-6,
        models=central,
        size=256,
        zoom=16,
        noise=False,
        residuals=True,
    )
    assert 1.0 <= z16.residuals.rms_scale < 1.1
    # Display thermal sigma still drops sharply when zoomed out.
    assert z1.sigma_jy < 0.3 * z8.sigma_jy


def test_sidelobe_ladder_levels_nesting_and_wrap_margin():
    ef, size = 0.7, 256
    cs0 = ef / size
    # Zoom < 8 keeps the exact 1- or 2-level structure for both step=4 and step=2.
    for step in (4, 2):
        assert len(residuals_module.sidelobe_ladder(ef, size, cs0, 0.0, 0.0, step=step)) == 1
        assert len(residuals_module.sidelobe_ladder(ef, size, cs0, 0.05, 0.0, step=step)) == 2
        assert len(residuals_module.sidelobe_ladder(ef, size, cs0 / 4, 0.0, 0.0, step=step)) == 2
    # Zoom >= 8 inserts intermediate levels cleanly from zoom without special cases.
    assert [
        round(cs0 / lv.cs)
        for lv in residuals_module.sidelobe_ladder(ef, size, cs0 / 8, 0.0, 0.0, step=4)
    ] == [8, 4, 1]
    assert [
        round(cs0 / lv.cs)
        for lv in residuals_module.sidelobe_ladder(ef, size, cs0 / 16, 0.0, 0.0, step=4)
    ] == [16, 4, 1]
    assert [
        round(cs0 / lv.cs)
        for lv in residuals_module.sidelobe_ladder(ef, size, cs0 / 32, 0.0, 0.0, step=4)
    ] == [32, 16, 4, 1]
    assert [
        round(cs0 / lv.cs)
        for lv in residuals_module.sidelobe_ladder(ef, size, cs0 / 16, 0.0, 0.0, step=2)
    ] == [16, 8, 4, 1]
    # Strict zone nesting and 3-width wrap-free margin hold even on heavily panned views.
    for step in (4, 2):
        for zoom in (8, 16, 32):
            for cl, cm in ((0.0, 0.0), (0.19, -0.14), (-0.31, 0.27)):
                ladder = residuals_module.sidelobe_ladder(ef, size, cs0 / zoom, cl, cm, step=step)
                view_half = 0.5 * size * ladder[0].cs
                for prev, cur in zip(ladder[:-2], ladder[1:-1], strict=True):
                    # Inner zone strictly contained in outer intermediate zone.
                    assert abs(prev.cl - cur.cl) + prev.zone.half <= cur.zone.half + 1e-12
                    assert abs(prev.cm - cur.cm) + prev.zone.half <= cur.zone.half + 1e-12
                    # View edge within 0.5 level widths of snapped centre -> >= 3w wrap margin.
                    w_cur = size * cur.cs
                    assert abs(cl - cur.cl) + view_half <= 0.5 * w_cur + 1e-12
                    assert abs(cm - cur.cm) + view_half <= 0.5 * w_cur + 1e-12


def test_high_zoom_midfield_dirty_and_residual_use_intermediate_level(small_field):
    run, tag, psf, weights = small_field
    # 7' offset at zoom 16 sits outside Level 1 (~3.9') and inside the z4 zone (~15.8').
    e_arcsec = 7.0 * 60.0 * math.cos(math.radians(30.0))
    n_arcsec = 7.0 * 60.0 * math.sin(math.radians(30.0))
    sky = [catalogue((0.05, e_arcsec, n_arcsec))]
    res_p = render_sky_preview(
        run, tag, psf, weights, 4.66e-6, models=sky, size=128, zoom=16, noise=False, residuals=True
    )
    dirty_p = render_sky_preview(
        run, tag, psf, weights, 4.66e-6, models=sky, size=128, zoom=16, noise=False, view="dirty"
    )
    assert res_p.residuals.levels == 3
    assert dirty_p.residuals.levels == 3
    cs = dirty_p.cell_arcsec / 3600.0
    rows, cols = np.random.default_rng(23).integers(0, 128, (2, 64))
    pixels = (
        dirty_p.center_l_deg - (cols - 64) * cs,
        dirty_p.center_m_deg - (rows - 64) * cs,
    )
    ctx = split_context(run, tag, psf, weights)
    src = component_table(run, sky, ctx.freqs, ctx.shares, "I")
    truth = src.flux[0] * direct_sum(run, weights, (src.east[0], src.north[0]), pixels, cs)
    got = dirty_p.image[rows, cols]
    ratio = np.linalg.norm(got) / np.linalg.norm(truth)
    corr = float(np.corrcoef(got, truth)[0, 1])
    assert 0.90 <= ratio <= 1.10
    assert corr >= 0.90


def test_k_sinc2_avg_asymptotic_and_wideband():
    th = (np.arange(16384, dtype=np.float64) + 0.5) * (0.5 * np.pi / 16384)
    ct = np.cos(th)
    for a in (0.0, 0.5, 5.0, 25.0, 50.0):
        ref = float(np.mean(np.sinc(a * ct) ** 2))
        got = float(residuals_module._k_sinc2_avg(np.array([a]))[0])
        assert got == pytest.approx(ref, rel=2e-3)
    for a in (60.0, 500.0, 3000.0, 50000.0):
        ref = 1.0 / (math.pi * a)
        got = float(residuals_module._k_sinc2_avg(np.array([a]))[0])
        assert got == pytest.approx(ref, rel=5e-4)


def test_sidelobe_ladder_zoom_lt_1_omits_covered_full_level():
    ef, size = 0.7, 256
    cs0 = ef / size
    # Zoom 0.5 unpanned: view.zone already covers the full-field level, so only 1 level is emitted.
    lad_unpanned = residuals_module.sidelobe_ladder(ef, size, cs0 / 0.5, 0.0, 0.0)
    assert len(lad_unpanned) == 1
    assert not lad_unpanned[0].coarse
    # Zoom 0.5 heavily panned: view.zone does not cover full-field, so full-field level is kept.
    lad_panned = residuals_module.sidelobe_ladder(ef, size, cs0 / 0.5, 2.0 * ef, 0.0)
    assert len(lad_panned) == 2
    assert lad_panned[1].coarse and lad_panned[1].cs == pytest.approx(cs0)
