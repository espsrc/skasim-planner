"""Scalar calibration gains in the Fourier preview."""

import hashlib
import io
import itertools
import json
from dataclasses import replace

import numpy as np
import pytest
from astropy.io import fits
from fastapi.testclient import TestClient
from test_estimate_physics import reference
from test_residuals import catalogue, direct_sum, field, split_context

from skasim_planner.api import create_app
from skasim_planner.estimate import calerrors
from skasim_planner.estimate.calerrors import CalibrationErrors
from skasim_planner.estimate.preview import render_sky_preview, render_sky_preview_fits
from skasim_planner.estimate.primary_beam import pb_correct, resolve_primary_beam
from skasim_planner.estimate.residuals import PAD, component_table
from skasim_planner.models import demo_frii
from skasim_planner.registry import filter_array


@pytest.fixture(scope="module")
def compact_array():
    run = reference(duration=600)
    keep = np.sort(np.random.default_rng(3).choice(run.array.n_stations, 32, replace=False))
    flagged = tuple(np.setdiff1d(np.arange(run.array.n_stations), keep))
    array = filter_array(run.array, flagged)
    sefd = run.sefd.model_copy(update={"value": np.asarray(run.sefd.value)[keep]})
    return field(replace(run, array=array, sefd=sefd))


def draw(args, **opts):
    return render_sky_preview(*args, 4.66e-6, **opts)


def scattered(args, params, **opts):
    plain = draw(args, **opts)
    result = draw(args, calibration=params, **opts)
    return result.image - np.float32(params.coherence) * plain.image, result


@pytest.mark.parametrize(
    "view,smearing,residuals",
    itertools.product(("dirty", "restored"), (False, True), (False, True)),
)
def test_off_and_zero_are_bit_identical(compact_array, view, smearing, residuals):
    sky = [catalogue((1, 180, 90), (0.25, 1900, 100))]
    opts = dict(size=64, zoom=4, models=sky, view=view, noise=True, seed=4)
    baseline = draw(compact_array, **opts, smearing=smearing, residuals=residuals)
    off = draw(compact_array, **opts, smearing=smearing, residuals=residuals, calibration=None)
    zero = draw(
        compact_array,
        **opts,
        smearing=smearing,
        residuals=residuals,
        calibration=CalibrationErrors(0, 0),
    )
    assert off.calibration is None
    assert zero.calibration.layer_rms_jy == 0
    assert zero.calibration.layer_rms_display_jy == 0
    assert zero.calibration.layer_peak_jy == 0
    for actual in (off, zero):
        assert actual.image.tobytes() == baseline.image.tobytes()
        assert actual.sigma_jy == baseline.sigma_jy
        assert actual.expected_sigma_jy == baseline.expected_sigma_jy


@pytest.mark.parametrize(
    "offset,zoom,center,far",
    [
        ((0.09, 0.02), 1, (0.0, 0.0), False),
        ((0.61, 0.17), 1, (0.0, 0.0), False),
        ((0.61, 0.17), 4, (0.0, 0.0), True),
        ((0.395, 0.02), 4, (0.3, 0.05), False),
    ],
)
def test_scatter_matches_direct_visibility_sum(compact_array, offset, zoom, center, far):
    run, tag, psf, weights = compact_array
    ctx = split_context(run, tag, psf, weights)
    sky = catalogue((1.0, offset[0] * 3600, offset[1] * 3600))
    src = component_table(run, [sky], ctx.freqs, ctx.shares, "I")
    # Use one physical interval per dump, even when the UV track is thinned.
    params = CalibrationErrors(2, 5, run.dump_time_s, 7)
    size = 128
    error, p = scattered(
        compact_array,
        params,
        models=[sky],
        size=size,
        zoom=zoom,
        center_l_deg=center[0],
        center_m_deg=center[1],
        noise=False,
        view="dirty",
    )
    cs = p.cell_arcsec / 3600
    n = PAD * size
    nt, freqs = calerrors._sample_rule(ctx, n)
    counts = np.bincount(
        (
            np.arange(run.n_timesteps)[:, None]
            >= ((np.arange(1, nt) * run.n_timesteps + nt // 2) // nt)[None, :]
        ).sum(axis=1),
        minlength=nt,
    )
    g = calerrors._gains(params, run.n_timesteps, run.array.n_stations).astype(np.complex128)
    i, j = np.triu_indices(run.array.n_stations, 1)
    products = g[:, i] * g[:, j].conj()
    eta = np.stack([part.mean(axis=0) for part in np.split(products, counts.cumsum()[:-1])])
    eta -= params.coherence
    rows, cols = np.random.default_rng(5).integers(0, size, (2, 64))
    pixels = (p.center_l_deg - (cols - size // 2) * cs, p.center_m_deg - (rows - size // 2) * cs)
    truth = src.flux[0] * direct_sum(
        run,
        weights,
        (src.east[0], src.north[0]),
        pixels,
        cs,
        run.geometries[tag].effective_fov_deg / size if far else None,
        nt=nt,
        freqs=freqs,
        gain_factor=eta,
    )
    got = error[rows, cols]
    relative = np.linalg.norm(got - truth) / np.linalg.norm(truth)
    print(f"{offset=} {zoom=} {relative=:.4%}")
    assert relative < 0.075
    assert np.corrcoef(got, truth)[0, 1] > 0.997
    assert p.calibration.layer_rms_display_jy == pytest.approx(error.std(), rel=2e-5)
    assert p.calibration.layer_rms_jy >= p.calibration.layer_rms_display_jy


def test_symmetry_and_phase_decorrelation(compact_array):
    run, tag, psf, weights = compact_array
    ctx = split_context(run, tag, psf, weights)
    n = 160
    cs = 0.0004
    a = CalibrationErrors(1, 0, None)
    p = CalibrationErrors(0, 0.03, None)
    for params in (a, p):
        transfer, *_ = calerrors._transfers(ctx, params, n, (cs,))[cs]
        # Real-valued self-conjugate columns, symmetric about the origin in frequency.
        rev = -np.arange(n) % n
        np.testing.assert_allclose(
            transfer[:, [0, -1]], transfer[rev][:, [0, -1]].conj(), atol=1e-8
        )
        image = np.fft.irfft2(transfer, s=(n, n))
        reverse = image[np.ix_(rev, rev)]
        even = np.linalg.norm(image + reverse)
        odd = np.linalg.norm(image - reverse)
        if params is a:
            assert odd < 1e-5 * even
        else:
            assert even < 0.003 * odd

    # An ensemble of phase-only full-track gains has a nonzero coherent loss.
    p = CalibrationErrors(0, 15, None)
    g = calerrors._gains(p, 40_000, 2).astype(np.complex128)
    mean = np.mean(g[:, 0] * g[:, 1].conj())
    assert mean.real == pytest.approx(np.exp(-(np.deg2rad(15) ** 2)), abs=0.0015)
    assert abs(mean.imag) < 0.005
    assert 1 - mean.real == pytest.approx(0.06624, abs=0.0015)


class _IntervalPower:
    """Reference helper: accumulate squared weight per physical interval and baseline."""

    def __init__(self, baselines):
        self.pending = np.zeros(baselines)
        self.last = -1
        self.power = 0.0

    def add(self, first, fractions, wt):
        if first != self.last:
            self.power += self._square(self.pending)
            self.pending = fractions[0] * wt
        else:
            self.pending += fractions[0] * wt
        if len(fractions) > 1:
            interior = fractions[1:-1]
            self.power += self._square(self.pending) + self._square(interior) * self._square(wt)
            self.pending = fractions[-1] * wt
        self.last = first + len(fractions) - 1

    def total(self):
        return self.power + self._square(self.pending)

    @staticmethod
    def _square(vector):
        return np.einsum("i,i->", vector, vector)


def test_averaging_uses_physical_dumps_and_fractional_solutions():
    # 17 dumps thinned to 4 UV steps. A solution boundary can cut a UV step.
    dump, interval = 3.0, 7.5
    edges = [0, 4, 9, 13, 17]
    rng = np.random.default_rng(4)
    weight = rng.random((len(edges) - 1, 5))
    summed = np.zeros((7, 5))
    power = _IntervalPower(len(weight[0]))
    for (lo, hi), wt in zip(zip(edges[:-1], edges[1:], strict=True), weight, strict=True):
        first, fractions = calerrors._interval_overlaps(lo, hi, dump, interval)
        ids = np.floor((np.arange(lo, hi) + 0.5) * dump / interval).astype(int)
        individual = np.bincount(ids)[first:] / len(ids)
        np.testing.assert_array_equal(fractions, individual)
        np.add.at(summed, ids, wt / len(ids))
        power.add(first, fractions, wt)
    assert power.total() == pytest.approx(np.sum(summed**2), rel=1e-12)


def test_pan_and_zoom_reuse_calibration_grids(compact_array, monkeypatch):
    builds = []
    original = calerrors._build_transfers

    def track(ctx, params, n, cells, nt, freqs):
        builds.append(cells)
        return original(ctx, params, n, cells, nt, freqs)

    monkeypatch.setattr(calerrors, "_build_transfers", track)
    calerrors._TRANSFER_CACHE.clear()
    opts = dict(
        calibration=CalibrationErrors(seed=190),
        models=[catalogue((1.0, 1900, 100))],
        size=64,
        noise=False,
        zoom=4,
    )
    first = draw(compact_array, **opts)
    again = draw(compact_array, **opts, center_l_deg=0.01)
    assert not np.array_equal(first.image, again.image)
    assert len(builds) == 1 and len(builds[0]) == 2  # one UV stream, both levels
    draw(compact_array, **{**opts, "zoom": 1})
    assert len(builds) == 1
    draw(compact_array, **opts)
    assert len(builds) == 1
    draw(compact_array, **{**opts, "calibration": CalibrationErrors(seed=191)})
    assert len(builds) == 2


def test_zoom_preserves_scatter_at_the_same_sky_position(compact_array):
    run = compact_array[0]
    # Shorten baselines so both views cover all UV samples. Three fine pixels
    # then tile each coarse pixel in both axes.
    array = replace(run.array, e=run.array.e / 16, n=run.array.n / 16, u=run.array.u / 16)
    args = field(replace(run, array=array))
    opts = dict(models=[catalogue((1, 120, -30))], noise=False, size=128, view="dirty")
    params = CalibrationErrors(2, 5, run.dump_time_s)
    coarse, _ = scattered(args, params, **opts, zoom=4)
    fine, _ = scattered(args, params, **opts, zoom=12)
    fine_averaged = fine[64 - 28 : 64 + 29, 64 - 28 : 64 + 29].reshape(19, 3, 19, 3)
    coarse_overlap = coarse[64 - 9 : 64 + 10, 64 - 9 : 64 + 10]
    err = np.linalg.norm(fine_averaged.mean(axis=(1, 3)) - coarse_overlap)
    relative = err / np.linalg.norm(coarse_overlap)
    print(f"zoom 4 vs zoom 12 with common pixel averaging {relative:.3%}")
    assert relative < 0.045


def test_restored_scatter_independent_of_clean_and_noise(compact_array):
    sky = [catalogue((1, 180, 90), (0.25, 1900, 100))]
    params = CalibrationErrors(2, 15, None)
    opts = dict(size=64, zoom=4, models=sky, smearing=True)
    truth, p = scattered(compact_array, params, **opts, noise=False)
    got, r = scattered(compact_array, params, **opts, noise=False, residuals=True)
    np.testing.assert_allclose(got, truth, atol=2e-8)
    assert r.calibration == p.calibration
    noisy = draw(compact_array, **opts, noise=True, calibration=params)
    plain_noise = draw(compact_array, **opts, noise=True).sigma_jy
    assert noisy.sigma_jy == plain_noise > 0


@pytest.mark.parametrize("beam_model", ["physical", "skasim"])
def test_calibrated_fits_matches_preview(compact_array, beam_model):
    run, tag, psf, weights = compact_array
    args = (replace(run, beam_model=beam_model), tag, psf, weights, 4.66e-6)
    opts = dict(models=[catalogue((1.0, 80, 20))], size=64, zoom=8, noise=False, view="dirty")
    params = CalibrationErrors(2, 5, None, 127)
    data, cube, _ = render_sky_preview_fits(*args, calibration=params, **opts)
    assert not cube
    preview = render_sky_preview(*args, calibration=params, **opts)
    with fits.open(io.BytesIO(data)) as hdus:
        np.testing.assert_array_equal(hdus[0].data, np.flipud(preview.image))
        assert hdus[0].header["CALSEED"] == params.seed
        assert hdus[0].header["CALINT"] == preview.calibration.interval_s
        assert hdus[0].header["PBMODEL"] == beam_model
        assert not hdus[0].header["PBCOR"]


def test_fits_cube_labels_calibration_omission(compact_array):
    run, tag, psf, weights = compact_array
    run = replace(
        run,
        spectral_modes={tag: "cube"},
        channel_frequencies_mhz=run.channel_frequencies_mhz[:2],
        grid=run.grid._replace(n_channels=2),
    )
    opts = dict(models=[catalogue((1, 0, 0))], size=64, noise=False, pb_corrected=True)
    off, _, _ = render_sky_preview_fits(run, tag, psf, weights, 4.66e-6, **opts)
    on, is_cube, _ = render_sky_preview_fits(
        run, tag, psf, weights, 4.66e-6, calibration=CalibrationErrors(), **opts
    )
    assert is_cube
    with fits.open(io.BytesIO(off)) as off_hdu, fits.open(io.BytesIO(on)) as on_hdu:
        np.testing.assert_array_equal(on_hdu[0].data, off_hdu[0].data)
        assert (
            "Cube export omits the experimental calibration errors." in on_hdu[0].header["HISTORY"]
        )
        assert on_hdu[0].header["PBMODEL"] == "physical"
        assert on_hdu[0].header["PBCOR"]
        assert "CALAMP" not in on_hdu[0].header


@pytest.mark.parametrize("view", ["restored", "dirty"])
@pytest.mark.parametrize("beam_model", ["physical", "skasim"])
def test_pb_correction_includes_calibration_and_residuals(compact_array, view, beam_model):
    run, tag, psf, weights = compact_array
    beam = resolve_primary_beam(run, beam_model=beam_model, weights=weights)
    opts = dict(
        models=[catalogue((1, 800, 360), (0.25, 1800, 100))],
        size=64,
        center_l_deg=0.25,
        noise=True,
        view=view,
        residuals=True,
        smearing=True,
        calibration=CalibrationErrors(),
        effective_beam=beam,
    )
    args = run, tag, psf, weights, 4.66e-6
    apparent = render_sky_preview(*args, **opts)
    corrected = render_sky_preview(*args, **opts, pb_corrected=True)
    offset = (np.arange(opts["size"]) - opts["size"] // 2) * corrected.cell_arcsec / 3600
    east = corrected.center_l_deg - offset[None, :]
    north = corrected.center_m_deg - offset[:, None]
    gain = sum(
        share * beam.power_2d(east, north, freq * 1e6)
        for freq, share in zip(corrected.frequencies_mhz, corrected.frequency_shares, strict=True)
    )
    expected = pb_correct(apparent.image, gain, cutoff=0.2)
    np.testing.assert_allclose(corrected.image, expected, rtol=2e-6)
    assert np.isfinite(corrected.image).any() and np.isnan(corrected.image).any()
    assert corrected.calibration.layer_rms_jy > 0
    assert corrected.calibration == apparent.calibration
    np.testing.assert_array_equal(corrected.residuals.image, apparent.residuals.image)
    assert corrected.residuals.rms_scale == apparent.residuals.rms_scale
    assert corrected.sigma_jy == apparent.sigma_jy > 0
    assert corrected.expected_sigma_jy == apparent.expected_sigma_jy

    data, cube, _ = render_sky_preview_fits(*args, **opts, pb_corrected=True)
    assert not cube
    with fits.open(io.BytesIO(data)) as hdus:
        np.testing.assert_array_equal(hdus[0].data, np.flipud(corrected.image))
        hdr = hdus[0].header
        assert hdr["PBMODEL"] == beam_model
        assert hdr["PBCOR"]
        assert hdr["PBCUTOFF"] == 0.2
        assert hdr["CALAMP"] == opts["calibration"].amp_rms_pct
        assert hdr["CALPHASE"] == opts["calibration"].phase_rms_deg
        assert hdr["CALINT"] == corrected.calibration.interval_s
        assert hdr["CALSEED"] == opts["calibration"].seed


def test_calibration_image_peak_uses_selected_pass_beam(compact_array):
    run, tag, psf, weights = compact_array
    # Override the run's physical model on a shared pass and exercise the caches
    # in both directions. The resolved beam must also reach the peak of image models.
    parity = resolve_primary_beam(run, beam_model="skasim", weights=weights)
    opts = dict(
        models=[demo_frii()],
        size=64,
        zoom=4,
        noise=False,
        calibration=CalibrationErrors(),
    )
    physical = draw(compact_array, **opts)
    selected = draw(compact_array, **opts, effective_beam=parity)
    legacy = draw((replace(run, beam_model="skasim"), tag, psf, weights), **opts)
    np.testing.assert_array_equal(selected.image, legacy.image)
    assert selected.calibration == legacy.calibration
    assert (
        physical.calibration.brightest_apparent_peak_jy
        > selected.calibration.brightest_apparent_peak_jy
    )
    assert physical.calibration.layer_rms_jy != selected.calibration.layer_rms_jy
    assert physical.calibration.predicted_dr == selected.calibration.predicted_dr
    for cal in (physical.calibration, selected.calibration):
        assert cal.measured_dr == pytest.approx(cal.brightest_apparent_peak_jy / cal.layer_rms_jy)
    np.testing.assert_array_equal(draw(compact_array, **opts).image, physical.image)


def test_api_accepts_calibration_only_for_observed_views():
    with TestClient(create_app(allow_local_paths=False)) as client:
        default = client.get("/api/presets").json()["default_state"]
        default["config"]["observation"]["observation_time_s"] = 60
        req = {
            "config": default["config"],
            "extra_flags": default["extra_flags"],
            "active_tag": "cont",
            "size": 64,
        }
        off = client.post("/api/preview", json=req)
        assert off.is_success, off.text
        assert json.loads(off.headers["X-Preview-Meta"])["calibration"] is None
        on = {**req, "calibration": {"interval_s": None, "seed": 13}}
        res = client.post("/api/preview", json=on)
        assert res.is_success, res.text
        c = json.loads(res.headers["X-Preview-Meta"])["calibration"]
        assert c["seed"] == 13 and c["solution_intervals"] == 1 and c["predicted_dr"] > 0
        assert c["provenance"] == "estimate"
        assert "layer_rms_display_jy" in c and c["layer_rms_jy"] >= c["layer_rms_display_jy"]
        model = client.post("/api/preview", json={**on, "view": "model"})
        assert json.loads(model.headers["X-Preview-Meta"])["calibration"] is None


def test_measured_dr_consistent_across_zooms(compact_array):
    # Off-centre sources span the inner 6'-13' ring; at zoom 1 display pixels strongly average
    # the beam while wider-field pixels see genuine bandwidth/time decorrelation.
    sky = [
        catalogue(
            (0.04, 90, 480),
            (0.03, -340, 120),
            (0.02, -320, -330),
            (0.015, 600, 470),
        )
    ]
    params = CalibrationErrors(2.0, 5.0, 60.0, 7)
    opts = dict(models=sky, size=256, noise=False, view="restored", calibration=params)
    z1 = draw(compact_array, zoom=1, **opts).calibration
    z4 = draw(compact_array, zoom=4, **opts).calibration
    z8 = draw(compact_array, zoom=8, **opts).calibration
    z16 = draw(compact_array, zoom=16, **opts).calibration
    # With K_orth bandwidth x time decorrelation, the zoom-1 correction is smaller than the
    # old coherent factor (>2x) while still restoring the attenuated full-resolution rms.
    assert z1.layer_rms_jy > 1.3 * z1.layer_rms_display_jy
    for c in (z1, z4, z8, z16):
        assert c.measured_dr == pytest.approx(c.brightest_apparent_peak_jy / c.layer_rms_jy)
        assert c.layer_rms_jy >= c.layer_rms_display_jy > 0
    # Zooms viewing the same central region (4, 8, 16) agree tightly once intermediate levels
    # and K_orth decorrelation are in place.
    for c in (z4, z8):
        assert abs(c.measured_dr - z16.measured_dr) / z16.measured_dr < 0.10
    # Full-field zoom 1 has slightly higher true DR (lower rms) because the 4 sources sit near
    # the centre and decorrelate toward the field edges, but stays well within 40% (vs ~2x raw).
    assert abs(z1.measured_dr - z16.measured_dr) / z16.measured_dr < 0.40
    # When sources sit in a ring around the field edge (nearly uniform distance across zoom 1..16),
    # measured DR is consistent across zoom 1, 4, 8 and 16 to within 20%.
    ring = [
        catalogue(
            (0.03, 900.0, 0.0),
            (0.03, -900.0, 0.0),
            (0.03, 0.0, 900.0),
            (0.03, 0.0, -900.0),
        )
    ]
    ring_opts = {**opts, "models": ring}
    drs = [draw(compact_array, zoom=z, **ring_opts).calibration.measured_dr for z in (1, 4, 8, 16)]
    mean_dr = sum(drs) / len(drs)
    assert all(abs(d - mean_dr) / mean_dr < 0.20 for d in drs)


# Byte-for-byte reference digests and noise summaries captured from commit 29245ea.
_PARITY_29245EA = {
    "z1-apparent-sm0-res0": (
        "b74debea27cc657d72862ecbb0cc83748823dd003af537613b9c9fe5e7dd6087",
        0.0,
        0.0,
    ),
    "z1-apparent-sm0-res1": (
        "b74debea27cc657d72862ecbb0cc83748823dd003af537613b9c9fe5e7dd6087",
        0.0,
        0.0,
    ),
    "z1-apparent-sm1-res0": (
        "b74debea27cc657d72862ecbb0cc83748823dd003af537613b9c9fe5e7dd6087",
        0.0,
        0.0,
    ),
    "z1-apparent-sm1-res1": (
        "b74debea27cc657d72862ecbb0cc83748823dd003af537613b9c9fe5e7dd6087",
        0.0,
        0.0,
    ),
    "z1-dirty-sm0-res0": (
        "2e80cf70eadebcfd17aa37225f3761fa8b2141b746cf4f3814e010ee00a225b9",
        6.523805566335269e-07,
        6.58581474051529e-07,
    ),
    "z1-dirty-sm0-res1": (
        "2e80cf70eadebcfd17aa37225f3761fa8b2141b746cf4f3814e010ee00a225b9",
        6.523805566335269e-07,
        6.58581474051529e-07,
    ),
    "z1-dirty-sm1-res0": (
        "8d109d2898baa351bbfb75d485873b031619a1eaf90036ebc765d1ee477d6c79",
        6.523805566335269e-07,
        6.58581474051529e-07,
    ),
    "z1-dirty-sm1-res1": (
        "8d109d2898baa351bbfb75d485873b031619a1eaf90036ebc765d1ee477d6c79",
        6.523805566335269e-07,
        6.58581474051529e-07,
    ),
    "z1-model-sm0-res0": (
        "0b2e89009cd8b8addc4a59207af77f8beb9713b7554c72fd7b1d9b8d34a7f741",
        0.0,
        0.0,
    ),
    "z1-model-sm0-res1": (
        "0b2e89009cd8b8addc4a59207af77f8beb9713b7554c72fd7b1d9b8d34a7f741",
        0.0,
        0.0,
    ),
    "z1-model-sm1-res0": (
        "0b2e89009cd8b8addc4a59207af77f8beb9713b7554c72fd7b1d9b8d34a7f741",
        0.0,
        0.0,
    ),
    "z1-model-sm1-res1": (
        "0b2e89009cd8b8addc4a59207af77f8beb9713b7554c72fd7b1d9b8d34a7f741",
        0.0,
        0.0,
    ),
    "z1-restored-sm0-res0": (
        "b340e56e7dc5807b1c6fcfacad61dff6dc376a9035468a16fe7e07470723a0e7",
        6.523805566335269e-07,
        6.58581474051529e-07,
    ),
    "z1-restored-sm0-res1": (
        "86c4594964eac525fe91098f11a53e1bf09fe467df00eb804af318807992098e",
        6.523805566335269e-07,
        6.58581474051529e-07,
    ),
    "z1-restored-sm1-res0": (
        "b340e56e7dc5807b1c6fcfacad61dff6dc376a9035468a16fe7e07470723a0e7",
        6.523805566335269e-07,
        6.58581474051529e-07,
    ),
    "z1-restored-sm1-res1": (
        "94d4fd4931dfa65f3a388478ce5bcd41d254725c2259171cb55d91c7557f66e4",
        6.523805566335269e-07,
        6.58581474051529e-07,
    ),
    "z4-apparent-sm0-res0": (
        "b2f673621f6a7e3c9371676020f70ccf680b9f94718a62b7d21165f79683a91c",
        0.0,
        0.0,
    ),
    "z4-apparent-sm0-res1": (
        "b2f673621f6a7e3c9371676020f70ccf680b9f94718a62b7d21165f79683a91c",
        0.0,
        0.0,
    ),
    "z4-apparent-sm1-res0": (
        "b2f673621f6a7e3c9371676020f70ccf680b9f94718a62b7d21165f79683a91c",
        0.0,
        0.0,
    ),
    "z4-apparent-sm1-res1": (
        "b2f673621f6a7e3c9371676020f70ccf680b9f94718a62b7d21165f79683a91c",
        0.0,
        0.0,
    ),
    "z4-dirty-sm0-res0": (
        "e0605f7d2750f785dcd27dad492119e18fb955df8658518e11858c6fbc285690",
        1.953678589722251e-06,
        1.7952694327474901e-06,
    ),
    "z4-dirty-sm0-res1": (
        "e0605f7d2750f785dcd27dad492119e18fb955df8658518e11858c6fbc285690",
        1.953678589722251e-06,
        1.7952694327474901e-06,
    ),
    "z4-dirty-sm1-res0": (
        "f8a2df40d7f2eeeda1b3987d525d75e6cb02c60dde93ce217c528afadfee30a0",
        1.953678589722251e-06,
        1.7952694327474901e-06,
    ),
    "z4-dirty-sm1-res1": (
        "f8a2df40d7f2eeeda1b3987d525d75e6cb02c60dde93ce217c528afadfee30a0",
        1.953678589722251e-06,
        1.7952694327474901e-06,
    ),
    "z4-model-sm0-res0": (
        "2d3f329c254607d7529fd9e38b5abbd7f8d3a8b129a3afa72acecfc12abcce06",
        0.0,
        0.0,
    ),
    "z4-model-sm0-res1": (
        "2d3f329c254607d7529fd9e38b5abbd7f8d3a8b129a3afa72acecfc12abcce06",
        0.0,
        0.0,
    ),
    "z4-model-sm1-res0": (
        "2d3f329c254607d7529fd9e38b5abbd7f8d3a8b129a3afa72acecfc12abcce06",
        0.0,
        0.0,
    ),
    "z4-model-sm1-res1": (
        "2d3f329c254607d7529fd9e38b5abbd7f8d3a8b129a3afa72acecfc12abcce06",
        0.0,
        0.0,
    ),
    "z4-restored-sm0-res0": (
        "20a4e504f9e46cc4eea847e148bf6dd8df70a88b4da4aee7e97cc5d3f3b97910",
        1.953678589722251e-06,
        1.7952694327474901e-06,
    ),
    "z4-restored-sm0-res1": (
        "4aa831bd9f05727b536d20f3a780fb3015d47e6df5386becd99454ea5108a074",
        1.953678589722251e-06,
        1.7952694327474901e-06,
    ),
    "z4-restored-sm1-res0": (
        "20a4e504f9e46cc4eea847e148bf6dd8df70a88b4da4aee7e97cc5d3f3b97910",
        1.953678589722251e-06,
        1.7952694327474901e-06,
    ),
    "z4-restored-sm1-res1": (
        "ba413f89127293794cc7b771a1f7de8e302e479e8443c00df6f2977a21d66b91",
        1.953678589722251e-06,
        1.7952694327474901e-06,
    ),
}


@pytest.mark.parametrize(
    "zoom,view,smearing,residuals",
    itertools.product(
        (1, 4), ("model", "apparent", "restored", "dirty"), (False, True), (False, True)
    ),
)
def test_calibration_off_zoom_lt_8_byte_parity_29245ea(
    compact_array, zoom, view, smearing, residuals
):
    sky = [catalogue((1.0, 180.0, 90.0), (0.25, 1900.0, 100.0))]
    run, tag, psf, weights = compact_array
    p = draw(
        (replace(run, beam_model="skasim"), tag, psf, weights),
        size=64,
        zoom=zoom,
        models=sky,
        view=view,
        noise=True,
        seed=4,
        smearing=smearing,
        residuals=residuals,
        calibration=None,
    )
    key = f"z{zoom}-{view}-sm{int(smearing)}-res{int(residuals)}"
    expected_sha, expected_sig, expected_exp_sig = _PARITY_29245EA[key]
    assert hashlib.sha256(p.image.tobytes()).hexdigest() == expected_sha
    assert p.sigma_jy == expected_sig
    assert p.expected_sigma_jy == expected_exp_sig


def test_radial_interval_hist_matches_interval_power_and_direct_bins():
    dump, interval = 3.0, 7.5
    edges = [0, 4, 9, 13, 17]
    rng = np.random.default_rng(17)
    nb = 8
    weight = rng.random((len(edges) - 1, nb))
    disp_w = weight * rng.uniform(0.2, 0.9, weight.shape)
    u_rad = rng.uniform(50.0, 50_000.0, weight.shape)
    du_rad = u_rad * rng.uniform(0.5, 1.0, weight.shape)
    power = _IntervalPower(nb)
    rhist = calerrors._RadialIntervalHist(nb, 1, 10.0, 100_000.0, 64)
    summed = np.zeros((7, nb))
    summed_d = np.zeros((7, nb))
    for step, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        first, fractions = calerrors._interval_overlaps(lo, hi, dump, interval)
        ids = np.floor((np.arange(lo, hi) + 0.5) * dump / interval).astype(int)
        np.add.at(summed, ids, weight[step] / len(ids))
        np.add.at(summed_d, ids, disp_w[step] / len(ids))
        power.add(first, fractions, weight[step])
        rhist.add(first, fractions, weight[step], [disp_w[step]], u_rad[step], du_rad[step])
    total_p, u_c, rate, h_full, h_disp = rhist.finish()
    assert total_p == pytest.approx(power.total(), rel=1e-12)
    assert h_full.sum() == pytest.approx(np.sum(summed**2), rel=1e-12)
    assert h_disp[0].sum() == pytest.approx(np.sum(summed_d**2), rel=1e-12)
    assert len(u_c) == 64 and np.all(rate > 0)


def test_k_orth_limit_and_monotonic_decorrelation():
    u_c = np.geomspace(100.0, 200_000.0, 64)
    rate = np.full(64, 0.8)
    h_full = np.ones(64)
    h_disp = np.where(u_c < 15_000.0, 1.0, 0.0)
    hist = calerrors._CalRadialHist(u_c, rate, h_full, {round(0.01, 12): h_disp})
    near = (np.array([0.02]), np.array([0.0]), np.array([1.0]))
    far = (np.array([0.30]), np.array([0.0]), np.array([1.0]))
    f_coh = calerrors._cal_level_factor(
        hist, 0.01, near, size=64, cs=0.001, cl=0.0, cm=0.0, bw_frac=0.0, dh_sol=0.0
    )
    assert f_coh == pytest.approx(np.sqrt(h_full.sum() / h_disp.sum()), rel=1e-12)
    f_near = calerrors._cal_level_factor(
        hist, 0.01, near, size=64, cs=0.001, cl=0.0, cm=0.0, bw_frac=0.02, dh_sol=0.005
    )
    f_far = calerrors._cal_level_factor(
        hist, 0.01, far, size=64, cs=0.001, cl=0.0, cm=0.0, bw_frac=0.02, dh_sol=0.005
    )
    assert 1.0 <= f_far < f_near < f_coh


def test_high_zoom_midfield_calibration_uses_intermediate_level(compact_array):
    run, tag, psf, weights = compact_array
    ctx = split_context(run, tag, psf, weights)
    # 7' offset at zoom 16 lies outside Level 1 (~3.9') and inside the z8 intermediate zone (~7.9').
    offset = (7.0 / 60.0 * np.cos(np.deg2rad(30)), 7.0 / 60.0 * np.sin(np.deg2rad(30)))
    sky = catalogue((1.0, offset[0] * 3600, offset[1] * 3600))
    src = component_table(run, [sky], ctx.freqs, ctx.shares, "I")
    params = CalibrationErrors(2, 5, run.dump_time_s, 11)
    size = 128
    error, p = scattered(
        compact_array, params, models=[sky], size=size, zoom=16, noise=False, view="dirty"
    )
    cs = p.cell_arcsec / 3600
    n = PAD * size
    nt, freqs = calerrors._sample_rule(ctx, n)
    counts = np.bincount(
        (
            np.arange(run.n_timesteps)[:, None]
            >= ((np.arange(1, nt) * run.n_timesteps + nt // 2) // nt)[None, :]
        ).sum(axis=1),
        minlength=nt,
    )
    g = calerrors._gains(params, run.n_timesteps, run.array.n_stations).astype(np.complex128)
    i, j = np.triu_indices(run.array.n_stations, 1)
    products = g[:, i] * g[:, j].conj()
    eta = np.stack([part.mean(axis=0) for part in np.split(products, counts.cumsum()[:-1])])
    eta -= params.coherence
    rows, cols = np.random.default_rng(19).integers(0, size, (2, 64))
    pixels = (p.center_l_deg - (cols - size // 2) * cs, p.center_m_deg - (rows - size // 2) * cs)
    truth = src.flux[0] * direct_sum(
        run,
        weights,
        (src.east[0], src.north[0]),
        pixels,
        cs,
        None,
        nt=nt,
        freqs=freqs,
        gain_factor=eta,
    )
    got = error[rows, cols]
    ratio = np.linalg.norm(got) / np.linalg.norm(truth)
    corr = float(np.corrcoef(got, truth)[0, 1])
    assert 0.90 <= ratio <= 1.10
    assert corr >= 0.90


def test_k_orth_wideband_matches_exact_quadrature():
    # High-resolution endpoint-clustered reference integral on [0, pi/2].
    n_ref = 131072
    u = (np.arange(n_ref, dtype=np.float64) + 0.5) / n_ref
    th = 0.5 * np.pi * np.sin(0.5 * np.pi * u) ** 2
    w = 0.5 * np.pi * np.sin(np.pi * u) / n_ref
    for a_bw, a_t in (
        (0.0, 0.0),
        (1.5, 0.4),
        (15.0, 3.0),
        (35.0, 5.0),
        (800.0, 1.5),
        (3000.0, 0.0),
        (5000.0, 1.5),
        (1.5, 800.0),
    ):
        ref = float(np.sum(w * (np.sinc(a_bw * np.cos(th)) * np.sinc(a_t * np.sin(th))) ** 2))
        got = float(calerrors._k_orth(np.array([a_bw]), np.array([a_t]))[0])
        assert got == pytest.approx(ref, rel=0.02)
        sym = float(calerrors._k_orth(np.array([a_t]), np.array([a_bw]))[0])
        assert got == pytest.approx(sym, rel=1e-12)


def test_apparent_peak_ignores_dropped_sources():
    # Narrow-FoV pass (fov=0.07 deg, outer zone +-6.3') where PB FWHM (~43.6') is much wider.
    from skasim_planner.estimate.psf import compute_psf
    from skasim_planner.estimate.uv import compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights
    from skasim_planner.skasim_adapter import resolve_run

    cfg = dict(
        telescope="SKA-MID-AAstar",
        center="10h -30d",
        observation=dict(
            frequency_mhz=1393.24, bandwidth_mhz=25.0, n_channels=32, observation_time_s=600
        ),
        noise_injection=dict(enabled=True, sefd_file="injected.json"),
        imaging=[
            dict(
                tag="hi",
                imager="wsclean",
                robust=0.0,
                pixels=512,
                fov_deg=0.07,
                wsclean_command="wsclean -taper-gaussian 6asec",
            )
        ],
    )
    run = resolve_run(cfg)
    keep = np.sort(np.random.default_rng(11).choice(run.array.n_stations, 24, replace=False))
    array = filter_array(run.array, tuple(np.setdiff1d(np.arange(run.array.n_stations), keep)))
    sefd = run.sefd.model_copy(update={"value": np.asarray(run.sefd.value)[keep]})
    run_hi = replace(run, array=array, sefd=sefd)
    uv = compute_uv_samples(run_hi)
    weights = compute_weights(run_hi, uv, "hi")
    psf = compute_psf(run_hi, uv, weights)
    # 1 mJy at centre (rendered), 2 Jy at 12' (inside PB, outside 6.3' zone -> dropped).
    sky = [catalogue((0.001, 0.0, 0.0), (2.0, 720.0, 0.0))]
    cal = CalibrationErrors(2.0, 5.0, 60.0, 3)
    p = render_sky_preview(
        run_hi,
        "hi",
        psf,
        weights,
        98.7e-6,
        models=sky,
        size=64,
        zoom=1.0,
        view="restored",
        residuals=True,
        noise=False,
        calibration=cal,
    )
    assert p.residuals.dropped_count == 1
    assert p.calibration.brightest_apparent_peak_jy == pytest.approx(0.001, rel=0.05)
    assert (
        0.5 * p.calibration.predicted_dr
        <= p.calibration.measured_dr
        <= 2.0 * p.calibration.predicted_dr
    )


def test_zoom_lt_1_calibration_and_peak_cache_bounds(compact_array):
    sky = [catalogue((1.0, 180.0, 90.0), (0.25, 1900.0, 100.0))]
    cal = CalibrationErrors(2.0, 5.0, 60.0, 9)
    for cl in (0.0, 1.5):
        p = draw(
            compact_array,
            size=64,
            zoom=0.5,
            center_l_deg=cl,
            models=sky,
            view="restored",
            residuals=True,
            noise=False,
            calibration=cal,
        )
        assert np.all(np.isfinite(p.image))
        assert p.calibration.layer_rms_jy >= p.calibration.layer_rms_display_jy >= 0
    assert calerrors._PEAK_CACHE.max_bytes == 8 * 1024
    assert all(entry[0] is None for entry in calerrors._PEAK_CACHE.data.values())


def test_apparent_peak_cache_tracks_channel_width():
    # A spectral cube's apparent peak depends on the channel width it is integrated over;
    # changing only the bandwidth must not return the cached peak of the previous plan.
    from skasim_planner.estimate.psf import compute_psf
    from skasim_planner.estimate.uv import compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights
    from skasim_planner.models import demo_hi
    from skasim_planner.skasim_adapter import resolve_run

    cal = CalibrationErrors(2.0, 5.0, 60.0, 3)
    peaks = {}
    for bw in (20.0, 0.2):
        cfg = dict(
            telescope="SKA-MID-AAstar",
            center="10h -30d",
            observation=dict(
                frequency_mhz=1393.24, bandwidth_mhz=bw, n_channels=1, observation_time_s=600
            ),
            noise_injection=dict(enabled=True, sefd_file="injected.json"),
            imaging=[
                dict(
                    tag="cont",
                    imager="wsclean",
                    robust=0.0,
                    pixels=2048,
                    fov_deg=0.3,
                    wsclean_command="wsclean",
                )
            ],
        )
        run = resolve_run(cfg)
        keep = np.sort(np.random.default_rng(11).choice(run.array.n_stations, 24, replace=False))
        flagged = tuple(np.setdiff1d(np.arange(run.array.n_stations), keep))
        array = filter_array(run.array, flagged)
        sefd = run.sefd.model_copy(update={"value": np.asarray(run.sefd.value)[keep]})
        run = replace(run, array=array, sefd=sefd)
        uv = compute_uv_samples(run)
        weights = compute_weights(run, uv, "cont")
        psf = compute_psf(run, uv, weights)
        hi = demo_hi(run.center.ra.deg, run.center.dec.deg)
        opts = dict(models=[hi], size=64, zoom=1.0, view="restored", noise=False, calibration=cal)
        cached = render_sky_preview(run, "cont", psf, weights, 5e-6, **opts)
        calerrors._PEAK_CACHE.clear()
        fresh = render_sky_preview(run, "cont", psf, weights, 5e-6, **opts)
        assert cached.calibration.brightest_apparent_peak_jy == pytest.approx(
            fresh.calibration.brightest_apparent_peak_jy, rel=1e-9
        )
        peaks[bw] = fresh.calibration.brightest_apparent_peak_jy
    assert peaks[0.2] > 10 * peaks[20.0]
