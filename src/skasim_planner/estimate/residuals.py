"""Uncleaned emission in the sky preview: CLEAN depth and sources outside the imaged field.

WSClean deconvolves only inside its image, and only down to a threshold. Flux outside the image
and the part of the inside flux CLEAN leaves behind stay in the residual, where they appear
convolved with the dirty beam. This module splits the sky into a cleaned part (restored with the
clean beam by the preview) and an uncleaned part, and renders the uncleaned part through the
dirty beam on padded grids whose uv sampling resolves the sidelobes over the whole padded area.

"Outside" always means outside the pass's imaged field (pixels x cell, centred on the phase
centre), never outside the zoomed preview. The split never depends on the zoom or pan: catalogue
components are split per component and image models per native pixel, from their brightness in
the dirty image (what CLEAN thresholds) on a fixed grid that resolves the dirty beam.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from ..cancel import check_cancelled
from ..flags import pass_imaging_flags
from ..models.schemas import CatalogSource, SkyModelDescriptor
from ..projection import off_deg, wcs_pixel_to_icrs_deg
from ..provenance import DiagnosticCheck, Provenance
from ..skasim_adapter import SKASIM_WSCLEAN_AUTO_MASK, SKASIM_WSCLEAN_AUTO_THRESHOLD
from .fft import irfft2, irfft2_crop, rfft2
from .preview import (
    FWHM_TO_SIGMA,
    _cached_dirty_transfer_r32,
    _dirty_channel_grid_freq,
    _subgrid_offsets,
    model_plane,
)
from .primary_beam import EffectivePrimaryBeam, resolve_primary_beam
from .psf import grid_visibilities
from .smearing import (
    _next_smooth_even,
    build_smearing_model,
    compact_spectrum_anisotropic,
    effective_dump_time_s,
    smear_plane_batched,
    smearing,
    stokes_flux_columns,
)

PAD = 5  # padded grid width in view widths
ZONE = 1.5  # sources within ZONE view widths of the view centre are rendered on the padded grid
EXACT_SOURCES = 4000  # compact sources placed exactly in Fourier space per level
MAX_SAMPLES = 60_000_000  # uv samples gridded for one sidelobe grid
SPLIT_GRID = 1024  # pixels of the fixed grid on which the CLEAN split is measured
_UNIT = re.compile(r"^\s*([0-9.eE+-]+)\s*(ujy|µjy|mjy|jy)?\s*$", re.IGNORECASE)
_UNIT_SCALE = {None: 1.0, "jy": 1.0, "mjy": 1e-3, "ujy": 1e-6, "µjy": 1e-6}


# --------------------------------------------------------------------------------------------
# CLEAN depth
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CleanSettings:
    cleans: bool  # False for imagers without deconvolution (oskar-dirty)
    niter: int
    gain: float
    threshold_jy: float  # WSClean -threshold (0: none)
    auto_threshold: float  # WSClean -auto-threshold in sigma (0: none)
    multiscale: bool = False  # WSClean -multiscale: the Högbom-like split is an upper bound
    auto_mask: float = 0.0  # WSClean -auto-mask in sigma (0: none; unmodelled in CLEAN depth)
    defaults_provenance: Provenance = Provenance.SKASIM_RULE


def _flag_value(tokens: list[str], flag: str) -> str | None:
    """The value of the last occurrence of `flag`.

    `pass_imaging_flags` appends the pass's extra flags after its `wsclean_command`, and
    `parse_extra` lets later flags override earlier ones, so the last occurrence wins here too.
    """
    for i in range(len(tokens) - 2, -1, -1):
        if tokens[i] == flag:
            return tokens[i + 1]
    return None


def clean_settings(run, tag) -> CleanSettings:
    blk = next(b for b in run.config.imaging if b.tag == tag)
    if blk.imager != "wsclean":
        return CleanSettings(False, 0, 0.1, 0.0, 0.0)
    flags = pass_imaging_flags(run, tag)
    is_cube = run.spectral_modes.get(tag) == "cube"
    # SKASim's build_wsclean_argv passes -multiscale unless multiscale is False, and
    # _resolve_spectral_cube_wsclean_config forces multiscale=False in cube mode.
    default_multiscale = False if is_cube else (blk.multiscale is not False)
    multiscale = default_multiscale or "-multiscale" in flags.passthrough
    gain, threshold = 0.1, 0.0
    if (raw := _flag_value(flags.passthrough, "-gain")) is not None:
        try:
            gain = min(1.0, max(1e-3, float(raw)))
        except ValueError:
            pass
    if (raw := _flag_value(flags.passthrough, "-threshold")) is not None and (
        m := _UNIT.match(raw)
    ):
        try:
            threshold = max(
                0.0, float(m.group(1)) * _UNIT_SCALE[(m.group(2) or "").lower() or None]
            )
        except (ValueError, KeyError):
            pass
    raw_auto = flags.fields.get("auto_threshold")
    if raw_auto is None:
        raw_auto = blk.auto_threshold
    auto = SKASIM_WSCLEAN_AUTO_THRESHOLD if raw_auto is None else max(0.0, float(raw_auto))
    raw_mask = flags.fields.get("auto_mask")
    if raw_mask is None:
        raw_mask = blk.auto_mask
    auto_mask = SKASIM_WSCLEAN_AUTO_MASK if raw_mask is None else max(0.0, float(raw_mask))
    niter = int(flags.managed_fields.get("clean_iterations", blk.clean_iterations))
    return CleanSettings(
        True,
        max(0, niter),
        gain,
        threshold,
        auto,
        multiscale,
        auto_mask,
        Provenance.SKASIM_RULE,
    )


@dataclass(frozen=True)
class CleanDepth:
    """Residual level (Jy/beam) where CLEAN stops; `inf` means nothing is deconvolved."""

    threshold_jy: float
    limited_by: str  # "imager", "niter", "threshold", "auto-threshold"
    niter: int
    sigma_jy: float
    # Multiscale CLEAN removes extended emission faster than the Högbom-like model assumed
    # here, so the extended-emission residual is a conservative upper bound.
    multiscale: bool = False
    # WSClean -auto-mask (in sigma; SKASim defaults to 3.0) is not modelled by the unmasked
    # Högbom depth estimate; recorded here so callers know it was active.
    auto_mask: float = 0.0
    auto_mask_unmodelled: bool = False
    defaults_provenance: Provenance = Provenance.SKASIM_RULE


@lru_cache(maxsize=1)
def _noise_tail_table():
    # E[max(0, ln(|n|/T))] for n ~ N(0, 1) equals 2 * integral_t^inf Q(x)/x dx.
    x = np.linspace(1e-3, 12.0, 6000)
    q = 0.5 * np.vectorize(math.erfc)(x / math.sqrt(2.0))
    integrand = q / x
    tail = np.concatenate(
        [np.cumsum((integrand[:-1] + integrand[1:])[::-1] * 0.5 * (x[1] - x[0]))[::-1], [0.0]]
    )
    return x, 2.0 * tail


def _noise_iterations(t_over_sigma: float) -> float:
    x, tail = _noise_tail_table()
    if t_over_sigma <= x[0]:
        # Below the table the integral grows like -ln(t); extend it continuously.
        return float(tail[0] + 2 * 0.5 * math.log(x[0] / max(t_over_sigma, 1e-12)))
    return float(np.interp(t_over_sigma, x, tail, right=0.0))


def clean_depth(
    settings: CleanSettings,
    peaks: np.ndarray,
    multiplicity: np.ndarray,
    sigma_jy: float,
    n_beams: float,
) -> CleanDepth:
    """Where CLEAN stops, from its flags and an iteration count.

    A component with residual peak P needs ln(P/T)/(-ln(1-gain)) minor iterations to reach T.
    Extended emission counts once per beam area. With noise in the image, CLEAN without a
    threshold also spends iterations on noise peaks: one candidate per beam area, with the
    expected count from the Gaussian tail. The threshold reached is the deeper of the flag
    threshold and the level the iteration budget allows, whichever stops CLEAN first.
    """
    mask_val = settings.auto_mask if settings.cleans else 0.0
    mask_unmodelled = bool(settings.cleans and settings.auto_mask > 0)
    prov = settings.defaults_provenance
    if not settings.cleans:
        return CleanDepth(math.inf, "imager", 0, sigma_jy, settings.multiscale, 0.0, False, prov)
    if settings.niter == 0:
        return CleanDepth(
            math.inf, "niter", 0, sigma_jy, settings.multiscale, mask_val, mask_unmodelled, prov
        )
    loss = -math.log(max(1.0 - settings.gain, 1e-12))
    peaks = np.abs(np.asarray(peaks, dtype=np.float64))
    mult = np.asarray(multiplicity, dtype=np.float64)

    def iterations(t: float) -> float:
        n = float(np.sum(mult * np.log(np.maximum(peaks / t, 1.0)))) / loss
        if sigma_jy > 0:
            n += n_beams * _noise_iterations(t / sigma_jy) / loss
        return n

    auto = settings.auto_threshold * sigma_jy if sigma_jy > 0 else 0.0
    flag_t = max(settings.threshold_jy, auto)
    flag_name = "auto-threshold" if auto >= settings.threshold_jy and auto > 0 else "threshold"
    if flag_t > 0 and iterations(flag_t) <= settings.niter:
        return CleanDepth(
            flag_t,
            flag_name,
            settings.niter,
            sigma_jy,
            settings.multiscale,
            mask_val,
            mask_unmodelled,
            prov,
        )
    hi = max(float(peaks.max(initial=0.0)), 10 * sigma_jy, flag_t, 1e-12) * 2
    if iterations(hi) > settings.niter:
        return CleanDepth(
            hi,
            "niter",
            settings.niter,
            sigma_jy,
            settings.multiscale,
            mask_val,
            mask_unmodelled,
            prov,
        )
    lo = max(flag_t, hi * 1e-12)
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if iterations(mid) > settings.niter:
            lo = mid
        else:
            hi = mid
    return CleanDepth(
        hi, "niter", settings.niter, sigma_jy, settings.multiscale, mask_val, mask_unmodelled, prov
    )


# --------------------------------------------------------------------------------------------
# Catalogue components
# --------------------------------------------------------------------------------------------


@dataclass
class Components:
    """All catalogue components, with apparent (beam-attenuated, band-weighted) fluxes."""

    east: np.ndarray  # deg (SIN offsets from the phase centre)
    north: np.ndarray
    flux: np.ndarray  # Jy, apparent, signed (Stokes Q/U/V can be negative)
    major: np.ndarray  # arcsec FWHM
    minor: np.ndarray
    pa: np.ndarray  # deg
    model: np.ndarray  # index into the model tuple
    row: np.ndarray  # source index within its model

    @property
    def size(self) -> int:
        return len(self.flux)


def component_table(run, models, freqs, shares, stokes: str, *, effective_beam=None) -> Components:
    beam = effective_beam or resolve_primary_beam(run)
    ra0, dec0 = float(run.center.ra.deg), float(run.center.dec.deg)
    f_hz = np.asarray(freqs, dtype=np.float64) * 1e6
    sh = np.asarray(shares, dtype=np.float64)
    parts: list[tuple[np.ndarray, ...]] = []
    for mi, m in enumerate(models):
        cols = m.source_columns if m.kind == "component_sky_model" else None
        if cols is None:
            continue
        east, north = off_deg(cols.ra, cols.dec, ra0, dec0)
        ok = np.isfinite(east) & np.isfinite(north)
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        ref = cols.ref_freq[idx]
        ratio = np.where(ref > 0, f_hz[:, None] / np.where(ref > 0, ref, 1.0), 1.0)
        spec = stokes_flux_columns(cols, idx, f_hz, stokes) * ratio ** cols.spec_index[idx]
        spec = spec * beam.power_2d(east[idx], north[idx], f_hz[:, None])
        parts.append(
            (
                east[idx],
                north[idx],
                sh @ spec,
                cols.major_axis[idx],
                cols.minor_axis[idx],
                cols.pa[idx],
                np.full(len(idx), mi),
                idx,
            )
        )
    if not parts:
        empty = np.zeros(0)
        return Components(*(empty,) * 6, np.zeros(0, int), np.zeros(0, int))
    return Components(*(np.concatenate(c) for c in zip(*parts, strict=True)))


# --------------------------------------------------------------------------------------------
# Content keys (stable across requests that rebuild their descriptor tuples)
# --------------------------------------------------------------------------------------------

_KEY_LOCK = threading.Lock()
_MODEL_KEYS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_FULL_HASH_BYTES = 256 * 2**20


def _hash_array(h, arr) -> None:
    if arr is None:
        h.update(b"none")
        return
    a = np.asarray(arr)
    h.update(f"{a.shape}{a.dtype}".encode())
    if a.nbytes <= _FULL_HASH_BYTES:
        h.update(np.ascontiguousarray(a).tobytes())
    else:  # very large cubes: a dense sample and per-plane sums
        flat = a.reshape(-1)
        h.update(np.ascontiguousarray(flat[:: max(1, flat.size // 4_000_000)]).tobytes())
        h.update(np.asarray(a.reshape(a.shape[0], -1).sum(axis=1, dtype=np.float64)).tobytes())


def model_key(m) -> str:
    """A content hash of a sky-model descriptor, memoized per descriptor object."""
    with _KEY_LOCK:
        hit = _MODEL_KEYS.get(m)
    if hit is not None:
        return hit
    h = hashlib.blake2b(digest_size=16)
    h.update(str(m.kind).encode())
    if m.kind == "component_sky_model":
        cols = m.source_columns
        if cols is not None:
            for name in (
                "ra", "dec", "flux_i", "flux_q", "flux_u", "flux_v", "rot_meas", "ref_freq",
                "spec_index", "major_axis", "minor_axis", "pa",
            ):  # fmt: skip
                _hash_array(h, getattr(cols, name))
    else:
        _hash_array(h, m.data)
        _hash_array(h, m.tt1_data)
        h.update(b"" if m.wcs is None else m.wcs.to_header_string().encode())
        h.update(repr((m.reference_frequency_hz, m.bunit)).encode())
        _hash_array(h, m.frequency_edges_hz)
        _hash_array(h, m.frequencies_hz)
        h.update(b"" if m.alpha is None else model_key(m.alpha).encode())
    key = h.hexdigest()
    with _KEY_LOCK:
        _MODEL_KEYS[m] = key
    return key


def _run_key(run) -> tuple:
    """Pointing, beam, and the time/frequency sampling behind smearing and sidelobe grids."""
    return (
        round(float(run.center.ra.deg), 10),
        round(float(run.center.dec.deg), 10),
        repr(run.beam),
        _q(effective_dump_time_s(run), 12),
        _q(run.grid.channel_width_mhz, 12),
        int(run.n_timesteps),
        _q(run.hour_angle_start_rad, 12),
        _q(run.hour_angle_end_rad, 12),
        tuple(_q(ha, 12) for segment in run.up_segments_rad for ha in segment),
    )


def _q(x, digits=9):
    return float(f"{float(x):.{digits}g}")


@dataclass(frozen=True, eq=False)
class SplitContext:
    """Everything the split and the residual layer depend on, besides the sky."""

    run: object
    tag: str
    weights: object
    freqs: tuple
    shares: tuple
    stokes: str
    beam: tuple  # restoring beam (arcsec, arcsec, deg)
    psf_beam: tuple  # fitted dirty-beam main lobe at these frequencies (arcsec, arcsec, deg)
    gridding: str = "kaiser_bessel"
    exact: bool = False
    channel_freq_mhz: float | None = None
    grid_cache: object = None
    smearing: bool = False
    effective_beam: EffectivePrimaryBeam | None = None
    chan_width_mhz: float | None = None

    @property
    def primary_beam(self) -> EffectivePrimaryBeam:
        return self.effective_beam or resolve_primary_beam(self.run, weights=self.weights)

    @property
    def half_fov_deg(self) -> float:
        return self.run.geometries[self.tag].effective_fov_deg / 2

    def key(self) -> tuple:
        """Content key (weights by identity: callers hold them in a geometry-keyed cache)."""
        return (
            _run_key(self.run),
            self.primary_beam.cache_key,
            id(self.weights),
            tuple(_q(f, 12) for f in self.freqs),
            tuple(_q(s, 12) for s in self.shares),
            self.stokes,
            tuple(_q(b) for b in self.beam),
            tuple(_q(b) for b in self.psf_beam),
            self.gridding,
            bool(self.exact),
            None if self.channel_freq_mhz is None else _q(self.channel_freq_mhz, 12),
            _q(self.half_fov_deg, 12),
            bool(self.smearing),
            None if self.chan_width_mhz is None else _q(self.chan_width_mhz, 12),
        )


class _BoundedCache:
    """A thread-safe LRU bounded by bytes. Entries keep `weights` alive so `id` keys hold."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self.lock = threading.Lock()
        self.data: OrderedDict[tuple, tuple] = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key, weights):
        with self.lock:
            hit = self.data.get(key)
            if hit is not None and hit[0] is weights:
                self.data.move_to_end(key)
                self.hits += 1
                return hit[1]
            self.misses += 1
            return None

    def put(self, key, weights, value, nbytes: int):
        with self.lock:
            old = self.data.pop(key, None)
            if old is not None:
                self.bytes -= old[2]
            self.data[key] = (weights, value, nbytes)
            self.bytes += nbytes
            while self.bytes > self.max_bytes and len(self.data) > 1:
                _, (_, _, b) = self.data.popitem(last=False)
                self.bytes -= b

    def clear(self):
        with self.lock:
            self.data.clear()
            self.bytes = self.hits = self.misses = 0

    def __len__(self):
        return len(self.data)


# --------------------------------------------------------------------------------------------
# Dirty-image brightness: what CLEAN thresholds
# --------------------------------------------------------------------------------------------


def _split_cell(ctx: SplitContext) -> float:
    """Cell (deg) with six pixels across the dirty beam's minor axis.

    Fine enough that the grid's uv limit keeps the long baselines that sharpen the dirty peak.
    """
    return _q(min(ctx.psf_beam[0], ctx.psf_beam[1]) / 6 / 3600, 4)


def _psf_base(ctx: SplitContext, n: int, cs: float) -> np.ndarray:
    """Centred dirty PSF (unit peak, float32) on an n-grid at cell `cs` (deg)."""
    run = ctx.run
    freqs = None
    if ctx.channel_freq_mhz is not None:
        mean_f = float(run.channel_frequencies_mhz.mean())
        freqs = (_dirty_channel_grid_freq(ctx.channel_freq_mhz, mean_f),)

    def build():
        g, sw = grid_visibilities(
            run, ctx.weights, n, np.deg2rad(cs), ctx.gridding, ctx.exact, clip=True,
            frequencies_mhz=freqs, rescale_gain=True,
        )[:2]  # fmt: skip
        transfer = _cached_dirty_transfer_r32(g, float(sw), ctx.gridding, cache=False)
        return np.fft.fftshift(irfft2(transfer, s=(n, n))).astype(np.float32)

    key = ("clean-split-psf", n, round(float(cs), 12), freqs)
    return build() if ctx.grid_cache is None else ctx.grid_cache(key, build)


def _split_psf(ctx: SplitContext, level: int):
    """Dirty PSF image and transfer on the split grid at cell `_split_cell * 2**level`.

    One gridding serves two levels: a grid twice as wide at the finer cell is cropped (level
    0) or decimated after a [1/4, 1/2, 1/4] smoothing that keeps the peak centred (level 1).
    """
    n = SPLIT_GRID
    base_cs = _split_cell(ctx) * 2 ** max(0, level - 1)
    freqs = None
    if ctx.channel_freq_mhz is not None:
        mean_f = float(ctx.run.channel_frequencies_mhz.mean())
        freqs = (_dirty_channel_grid_freq(ctx.channel_freq_mhz, mean_f),)

    def build_level():
        big = _psf_base(ctx, 2 * n, base_cs)
        if level == 0:
            img_l = big[n // 2 : n // 2 + n, n // 2 : n // 2 + n]
        else:
            for axis in (0, 1):
                big = 0.5 * big + 0.25 * (np.roll(big, 1, axis) + np.roll(big, -1, axis))
            img_l = big[::2, ::2]
        img_l = np.ascontiguousarray(img_l, dtype=np.float32)
        tr_l = rfft2(np.fft.ifftshift(img_l)).astype(np.complex64, copy=False)
        return img_l, tr_l

    key = ("clean-split-psf-level", level, n, round(float(base_cs), 12), freqs)
    return build_level() if ctx.grid_cache is None else ctx.grid_cache(key, build_level)


def component_peaks(comps: Components, beam: tuple[float, float, float]) -> np.ndarray:
    """Peak brightness (Jy/beam) of each component convolved with the restoring beam."""
    bmaj, bmin, bpa = beam
    area = bmaj * bmin
    angle = np.deg2rad(comps.pa - bpa)
    major2, minor2 = comps.major**2, comps.minor**2
    c2, s2 = np.cos(angle) ** 2, np.sin(angle) ** 2
    det = (
        area**2
        + major2 * minor2
        + bmaj**2 * (major2 * s2 + minor2 * c2)
        + bmin**2 * (major2 * c2 + minor2 * s2)
    )
    return np.abs(comps.flux) * area / np.sqrt(det)


def dirty_peak_ratio(psf, cs_arcsec, major, minor, pa) -> np.ndarray:
    """Peak of each unit-flux Gaussian convolved with the dirty beam (1 for a point source).

    `psf` is the centred dirty PSF on a grid with cell `cs_arcsec`. The peak of a symmetric
    source through a symmetric beam is its value at the centre, the beam-weighted mean of the
    source profile. Shapes are quantized (3% in size, 2 deg in PA) before evaluation.
    """
    n = psf.shape[0]
    c = n // 2
    p0 = float(psf[c, c])
    out = np.ones(len(major))
    ext = major > 0.05 * cs_arcsec
    if not ext.any() or p0 <= 0:
        return out
    qa = np.round(np.log(np.maximum(major[ext], 1e-6)) / 0.03)
    qb = np.round(np.log(np.maximum(minor[ext], 1e-6)) / 0.03)
    qp = np.round(np.mod(pa[ext], 180.0) / 2.0)
    shapes, inverse = np.unique(np.stack([qa, qb, qp], axis=1), axis=0, return_inverse=True)
    ratios = np.empty(len(shapes))
    for i, (la, lb, lp) in enumerate(shapes):
        a = math.exp(la * 0.03) / cs_arcsec * FWHM_TO_SIGMA
        b = max(math.exp(lb * 0.03) / cs_arcsec * FWHM_TO_SIGMA, 0.05)
        r = min(c - 1, int(math.ceil(5 * a)) + 1)
        offs = np.arange(-r, r + 1, dtype=np.float64)
        theta = math.radians(lp * 2.0)
        p = offs[None, :] * math.sin(theta) + offs[:, None] * math.cos(theta)
        q = offs[None, :] * math.cos(theta) - offs[:, None] * math.sin(theta)
        g = np.exp(-0.5 * ((p / a) ** 2 + (q / b) ** 2))
        patch = psf[c - r : c + r + 1, c - r : c + r + 1]
        ratios[i] = abs(float((g * patch).sum() / g.sum())) / p0
    out[ext] = ratios[inverse.ravel()]
    return out


@dataclass
class _ImageBrightness:
    """Dirty-image brightness of one image model on its fixed split grid."""

    model: object
    n: int
    cs: float
    cl: float
    cm: float
    plane: np.ndarray  # apparent model (Jy/pixel), float32
    psf_img: np.ndarray  # centred dirty PSF (unit peak), float32
    transfer: np.ndarray  # dirty transfer function of the grid (rfft layout)
    dirty: np.ndarray  # |model ⊛ dirty PSF| (Jy/dirty beam), float32
    inside: np.ndarray  # grid pixels inside the imaged field
    gx: np.ndarray  # native pixel centres in split-grid pixels (float32)
    gy: np.ndarray
    native_outside: np.ndarray  # native pixels outside the imaged field (bool)
    splits: dict = field(default_factory=dict)  # threshold -> (cleaned, uncleaned) descriptors

    @property
    def nbytes(self) -> int:
        arrays = (
            self.plane,
            self.psf_img,
            self.transfer,
            self.dirty,
            self.inside,
            self.gx,
            self.gy,
            self.native_outside,
        )
        return sum(a.nbytes for a in arrays)


def _footprint(m, ra0, dec0):
    ny, nx = m.spatial_shape
    xs = np.array([-0.5, nx / 2 - 0.5, nx - 0.5])
    ys = np.array([-0.5, ny / 2 - 0.5, ny - 0.5])
    ra, dec = wcs_pixel_to_icrs_deg(m.wcs, xs[None, :], ys[:, None])
    east, north = off_deg(ra, dec, ra0, dec0)
    return np.nanmin(east), np.nanmax(east), np.nanmin(north), np.nanmax(north)


def _image_brightness(ctx: SplitContext, m) -> _ImageBrightness | None:
    run = ctx.run
    ra0, dec0 = float(run.center.ra.deg), float(run.center.dec.deg)
    e0, e1, n0_, n1 = _footprint(m, ra0, dec0)
    if not all(np.isfinite([e0, e1, n0_, n1])):
        return None
    n = SPLIT_GRID
    extent = max(e1 - e0, n1 - n0_)
    cs, level = _split_cell(ctx), 0
    while extent > n * cs / 2:  # keep the dirty sidelobes of the model from wrapping onto it
        cs, level = cs * 2, level + 1
    cl = round((e0 + e1) / 2 / cs) * cs
    cm = round((n0_ + n1) / 2 / cs) * cs
    plane = model_plane(
        run,
        (m,),
        ctx.freqs,
        ctx.shares,
        n,
        cs,
        cl,
        cm,
        True,
        stokes="I",
        effective_beam=ctx.primary_beam,
        chan_width_mhz=ctx.chan_width_mhz,
    )
    psf_img, transfer = _split_psf(ctx, level)
    plane = plane.astype(np.float32)
    if ctx.smearing:
        f_mid = float(np.dot(ctx.freqs, ctx.shares))
        smear_mod = build_smearing_model(run, ctx.weights, eff_freq_mhz=f_mid)
        plane = smear_plane_batched(plane, smear_mod, cs, cl, cm)
    dirty = np.abs(irfft2(rfft2(plane) * transfer, s=(n, n)))
    offs = (np.arange(n) - n // 2) * cs
    east, north = cl - offs[None, :], cm - offs[:, None]
    inside = np.maximum(np.abs(east), np.abs(north)) <= ctx.half_fov_deg
    ny, nx = m.spatial_shape
    pe, pn = _subgrid_offsets(m.wcs, 0, nx, 0, ny, 1, 0.0, 0.0, ra0, dec0)
    pe_arr = np.asarray(pe)
    pn_arr = np.asarray(pn)
    native_outside = (
        ~np.isfinite(pe_arr)
        | ~np.isfinite(pn_arr)
        | (np.maximum(np.abs(pe_arr), np.abs(pn_arr)) > ctx.half_fov_deg)
    )
    gx = (n // 2 - (pe_arr - cl) / cs).astype(np.float32)
    gy = (n // 2 - (pn_arr - cm) / cs).astype(np.float32)
    return _ImageBrightness(
        m,
        n,
        cs,
        cl,
        cm,
        plane,
        psf_img,
        transfer,
        dirty.astype(np.float32),
        inside,
        gx,
        gy,
        native_outside,
    )


def _bilinear(grid, gx, gy, fill):
    """Bilinear samples of `grid` at fractional (column, row) positions; `fill` outside."""
    n_y, n_x = grid.shape
    x0 = np.floor(gx).astype(np.int64)
    y0 = np.floor(gy).astype(np.int64)
    fx, fy = gx - x0, gy - y0
    ok = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < n_x) & (y0 + 1 < n_y)
    x0c, y0c = np.clip(x0, 0, n_x - 2), np.clip(y0, 0, n_y - 2)
    val = (
        grid[y0c, x0c] * (1 - fx) * (1 - fy)
        + grid[y0c, x0c + 1] * fx * (1 - fy)
        + grid[y0c + 1, x0c] * (1 - fx) * fy
        + grid[y0c + 1, x0c + 1] * fx * fy
    )
    return np.where(ok, val, fill).astype(np.float32)


class _ScaledArray:
    """A model array multiplied lazily by a spatial factor (no copy of a large cube)."""

    def __init__(self, base, factor):
        self.base = base
        self.factor = factor  # float32, the model's spatial shape
        self.shape = base.shape
        self.ndim = base.ndim
        self.dtype = base.dtype

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        if len(key) == self.ndim and all(isinstance(k, slice) for k in key[-2:]):
            return self.base[key] * self.factor[key[-2:]]
        return np.asarray(self)[key]

    def __array__(self, dtype=None, copy=None):
        out = np.asarray(self.base) * self.factor
        return out if dtype is None else out.astype(dtype)


def _scaled_image(m, factor) -> SkyModelDescriptor:
    tt1 = None if m.tt1_data is None else _ScaledArray(m.tt1_data, factor)
    return replace(m, data=_ScaledArray(m.data, factor), tt1_data=tt1)


SPLIT_REFINE = 8  # passes that pull the uncleaned image-model residual down to the depth


def _image_split(entry: _ImageBrightness, depth: float):
    """(cleaned, uncleaned) copies of the model, split per native pixel.

    The uncleaned fraction starts at min(1, T/|dirty|) per pixel. Neighbouring emission with a
    larger fraction still adds dirty-beam wings, so the residual of that first guess exceeds T
    near compact structure inside extended emission. CLEAN would keep finding those peaks, so
    the fraction is lowered where the residual is above T, a few times, until the residual of
    the uncleaned model is at most about T inside the image (as CLEAN guarantees).
    """
    t_key = _q(depth, 12)
    hit = entry.splits.get(t_key)
    if hit is not None:
        return hit
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(entry.dirty > depth, depth / entry.dirty, 1.0).astype(np.float32)
    frac[~entry.inside] = 1.0
    n = entry.n
    peak_pl = float(np.max(np.abs(entry.plane)))
    occ = np.abs(entry.plane) > (1e-9 * peak_pl if peak_pl > 0 else 0.0)
    used_sub = False
    if occ.any():
        oy, ox = np.nonzero(occ)
        ok_g = (entry.gx >= 0) & (entry.gy >= 0) & (entry.gx + 1 < n) & (entry.gy + 1 < n)
        if ok_g.any():
            y0 = min(int(oy.min()), max(0, int(np.floor(entry.gy[ok_g].min()))))
            y1 = max(int(oy.max()) + 1, min(n, int(np.floor(entry.gy[ok_g].max())) + 2))
            x0 = min(int(ox.min()), max(0, int(np.floor(entry.gx[ok_g].min()))))
            x1 = max(int(ox.max()) + 1, min(n, int(np.floor(entry.gx[ok_g].max())) + 2))
        else:
            y0, y1, x0, x1 = int(oy.min()), int(oy.max()) + 1, int(ox.min()), int(ox.max()) + 1
        hr, wr = y1 - y0, x1 - x0
        if hr <= n // 2 and wr <= n // 2:
            used_sub = True
            fy = _next_smooth_even(2 * hr)
            fx = _next_smooth_even(2 * wr)
            c = n // 2
            lag_y = np.arange(-(hr - 1), hr, dtype=np.intp)
            lag_x = np.arange(-(wr - 1), wr, dtype=np.intp)
            psf_sub = np.zeros((fy, fx), dtype=np.float32)
            psf_sub[np.ix_(lag_y % fy, lag_x % fx)] = entry.psf_img[
                c - (hr - 1) : c + hr, c - (wr - 1) : c + wr
            ]
            tr_sub = rfft2(psf_sub)
            pl_sub = entry.plane[y0:y1, x0:x1]
            in_sub = entry.inside[y0:y1, x0:x1]
            fr_sub = frac[y0:y1, x0:x1]
            for _ in range(SPLIT_REFINE):
                resid = np.abs(
                    irfft2(rfft2(pl_sub * fr_sub, s=(fy, fx)) * tr_sub, s=(fy, fx))[:hr, :wr]
                )
                over = in_sub & (resid > 1.02 * depth)
                if not over.any():
                    break
                fr_sub[over] *= (depth / resid[over]).astype(np.float32)
    if not used_sub:
        for _ in range(SPLIT_REFINE):
            resid = np.abs(irfft2(rfft2(entry.plane * frac) * entry.transfer, s=(n, n)))
            over = entry.inside & (resid > 1.02 * depth)
            if not over.any():
                break
            frac[over] *= (depth / resid[over]).astype(np.float32)
    unclean = _bilinear(frac, entry.gx, entry.gy, 1.0)
    unclean[entry.native_outside] = 1.0
    m = entry.model
    inside_flux = float(np.abs(entry.plane[entry.inside]).sum())
    uncleaned_flux = float(np.abs(entry.plane * frac)[entry.inside].sum())
    hit = (
        _scaled_image(m, (1.0 - unclean).astype(np.float32)),
        _scaled_image(m, unclean),
        inside_flux,
        uncleaned_flux,
    )
    entry.splits = {t_key: hit}  # one threshold at a time per context
    return hit


_SPLIT_CACHE = _BoundedCache(512 * 2**20)


def _cached_split_inputs(ctx: SplitContext, catalogues, images):
    """Dirty peaks of the catalogue components and dirty brightness of the image models."""
    key = (
        "split",
        ctx.key(),
        tuple(model_key(m) for m in catalogues),
        tuple(model_key(m) for m in images),
    )
    hit = _SPLIT_CACHE.get(key, ctx.weights)
    if hit is not None:
        return hit
    comps = component_table(
        ctx.run, catalogues, ctx.freqs, ctx.shares, ctx.stokes, effective_beam=ctx.primary_beam
    )
    cs = _split_cell(ctx)
    ratio = np.ones(comps.size)
    if comps.size and np.any(comps.major > 0):
        psf, _ = _split_psf(ctx, 0)
        ratio = dirty_peak_ratio(psf, cs * 3600, comps.major, comps.minor, comps.pa)
    if comps.size and ctx.smearing:
        f_mid = float(np.dot(ctx.freqs, ctx.shares))
        smear_mod = build_smearing_model(ctx.run, ctx.weights, eff_freq_mhz=f_mid)
        eff_beam = np.hypot(
            math.sqrt(ctx.psf_beam[0] * ctx.psf_beam[1]),
            np.sqrt(comps.major * comps.minor),
        )
        ratio = ratio * smear_mod.retention_at(comps.east, comps.north, eff_beam)
    bright = []
    if ctx.stokes == "I":  # image and cube models carry Stokes I only
        bright = [b for m in images if (b := _image_brightness(ctx, m)) is not None]
    value = (comps, np.abs(comps.flux) * ratio, bright)
    nbytes = sum(b.nbytes for b in bright) + 10 * 8 * comps.size + 1024
    _SPLIT_CACHE.put(key, ctx.weights, value, nbytes)
    return value


# --------------------------------------------------------------------------------------------
# The cleaned / uncleaned split
# --------------------------------------------------------------------------------------------


def _with_scaled_components(model, rows: np.ndarray, factor: np.ndarray):
    """A copy of a catalogue model whose listed sources have their fluxes scaled."""
    cols = model.source_columns
    scale = np.ones(len(cols.flux_i))
    scale[rows] = factor
    new_cols = replace(
        cols,
        flux_i=cols.flux_i * scale,
        flux_q=cols.flux_q * scale,
        flux_u=cols.flux_u * scale,
        flux_v=cols.flux_v * scale,
    )
    copy = replace(model)
    object.__setattr__(copy, "_source_columns", new_cols)
    return copy


@dataclass
class Split:
    """The sky divided by what CLEAN removes.

    `fraction` is the uncleaned fraction of each catalogue component (1 outside the image,
    min(1, T/P_dirty) inside). Image models are split per native pixel into a cleaned and an
    uncleaned copy (`cleaned_images` + `uncleaned_images` == the original models).
    """

    catalogues: tuple
    comps: Components
    fraction: np.ndarray
    depth: CleanDepth
    beam: tuple[float, float, float]  # restoring beam (arcsec, arcsec, deg)
    half_fov_deg: float
    everything: bool  # dirty view: nothing is cleaned
    cleaned_images: tuple
    uncleaned_images: tuple
    key: tuple = ()  # content key of the split (for the level-0 cache)
    uncleaned_fraction: float = 1.0  # share of the inside apparent flux CLEAN leaves behind

    def inside(self, east, north):
        return np.maximum(np.abs(east), np.abs(north)) <= self.half_fov_deg

    def component_models(self, weight: np.ndarray, keep: np.ndarray | None = None) -> tuple:
        """Catalogue copies with source fluxes multiplied by `weight` (0 where not `keep`)."""
        w = weight if keep is None else np.where(keep, weight, 0.0)
        out = []
        for mi, m in enumerate(self.catalogues):
            if m.source_columns is None:
                continue
            sel = self.comps.model == mi
            out.append(_with_scaled_components(m, self.comps.row[sel], w[sel]))
        return tuple(out)


def _log_histogram(values: np.ndarray, weights: np.ndarray, bins: int = 4000):
    """Brightnesses compressed to log bins (8 decades below the peak), summing their weights."""
    ok = (values > 0) & (weights > 0)
    v, w = values[ok], weights[ok]
    if not len(v):
        return np.zeros(0), np.zeros(0)
    top = math.log(float(v.max()))
    lo = top - 8 * math.log(10)
    sel = v > math.exp(lo)
    counts, edges = np.histogram(np.log(v[sel]), bins=bins, range=(lo, top + 1e-9), weights=w[sel])
    keep = counts > 0
    centres = np.exp(0.5 * (edges[:-1] + edges[1:]))
    return centres[keep], counts[keep]


def prepare_split(ctx: SplitContext, models, sigma_jy: float, *, dirty: bool = False) -> Split:
    """Estimate the CLEAN depth for this pass and split the sky at it.

    `sigma_jy` is the image noise of the simulation (0 without injected noise). The dirty view
    deconvolves nothing: every source is uncleaned.
    """
    run, tag = ctx.run, ctx.tag
    settings = clean_settings(run, tag)
    catalogues = tuple(m for m in models if m.kind == "component_sky_model")
    images = tuple(m for m in models if m.kind != "component_sky_model")
    half = ctx.half_fov_deg
    base_key = (ctx.key(), tuple(model_key(m) for m in models))
    if dirty or not settings.cleans or settings.niter == 0:
        comps = component_table(
            run, catalogues, ctx.freqs, ctx.shares, ctx.stokes, effective_beam=ctx.primary_beam
        )
        if dirty:
            depth = CleanDepth(
                math.inf,
                "dirty view",
                0,
                sigma_jy,
                settings.multiscale,
                0.0,
                False,
                settings.defaults_provenance,
            )
        else:
            depth = clean_depth(settings, np.zeros(0), np.zeros(0), sigma_jy, 0.0)
        # Nothing is cleaned: all the flux inside the image stays, if there is any.
        inside = np.maximum(np.abs(comps.east), np.abs(comps.north)) <= half
        has_flux = bool(images) or bool(np.any(comps.flux[inside] != 0))
        return Split(
            catalogues, comps, np.ones(comps.size), depth, ctx.beam, half, dirty, (), images,
            (*base_key, math.inf, dirty), 1.0 if has_flux else 0.0,
        )  # fmt: skip
    comps, p_dirty, bright = _cached_split_inputs(ctx, catalogues, images)
    inside = np.maximum(np.abs(comps.east), np.abs(comps.north)) <= half
    # Noise peaks in the dirty image span dirty-beam areas, independent of -beam-size.
    bmaj, bmin, _ = ctx.psf_beam
    beam_area = 1.1331 * bmaj * bmin  # arcsec^2
    # CLEAN needs about flux / dirty peak components per e-folding: one for a point source,
    # about one per dirty-beam volume for extended emission (per pixel: S / |S ⊛ PSF|).
    with np.errstate(divide="ignore", invalid="ignore"):
        mult = np.maximum(1.0, np.abs(comps.flux) / p_dirty)
    mult = np.where(np.isfinite(mult), mult, 1.0)
    peaks, counts = [p_dirty[inside]], [mult[inside]]
    for b in bright:
        sel = b.inside & (b.plane != 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            per_px = np.abs(b.plane[sel]) / b.dirty[sel]
        v, c = _log_histogram(b.dirty[sel], np.where(np.isfinite(per_px), per_px, 0.0))
        peaks.append(v)
        counts.append(c)
    n_beams = (2 * half * 3600) ** 2 / beam_area
    depth = clean_depth(settings, np.concatenate(peaks), np.concatenate(counts), sigma_jy, n_beams)
    t = depth.threshold_jy
    if math.isfinite(t):
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(p_dirty > t, t / p_dirty, 1.0)
        frac = np.where(inside, frac, 1.0)
    else:
        frac = np.ones(comps.size)
    total = float(np.abs(comps.flux[inside]).sum())
    left = float((np.abs(comps.flux) * frac)[inside].sum())
    cleaned, uncleaned = [], []
    by_model = {model_key(b.model): b for b in bright}  # cached entries match by content
    for m in images:
        b = by_model.get(model_key(m))
        if b is None or not math.isfinite(t):
            uncleaned.append(m)
            continue
        c, u, inside_flux, uncleaned_flux = _image_split(b, t)
        cleaned.append(c)
        uncleaned.append(u)
        total += inside_flux
        left += uncleaned_flux
    return Split(
        catalogues, comps, frac, depth, ctx.beam, half, False, tuple(cleaned), tuple(uncleaned),
        (*base_key, _q(t, 12), False), left / total if total > 0 else 0.0,
    )  # fmt: skip


def generated_singleton(run, stokes: str):
    """The legacy generated `source_flux_jy` singleton as a one-component catalogue (or None)."""
    cfg = run.config
    if len(cfg.source_flux_jy or ()) != 1:
        return None

    def one(values):
        return float(values[0]) if values and len(values) == 1 else 0.0

    src = CatalogSource(
        ra=float(run.center.ra.deg),
        dec=float(run.center.dec.deg),
        I=one(cfg.source_flux_jy),
        Q=one(cfg.stokes_q_jy),
        U=one(cfg.stokes_u_jy),
        V=one(cfg.stokes_v_jy),
        ref_freq=0.0,
        spec_index=0.0,
        rot_meas=0.0,
        major_axis=0.0,
        minor_axis=0.0,
        pa=0.0,
        true_redshift=0.0,
        obs_redshift=0.0,
    )
    return SkyModelDescriptor(kind="component_sky_model", name="generated source", sources=(src,))


def cleaned_plane(
    run,
    split,
    freqs,
    shares,
    n,
    cs,
    cl,
    cm,
    stokes,
    *,
    effective_beam=None,
    chan_width_mhz: float | None = None,
) -> np.ndarray:
    """Jy/pixel plane of what CLEAN removes (the restored view's component model)."""
    models = split.component_models(1.0 - split.fraction) + split.cleaned_images
    if not models:
        return np.zeros((n, n))
    return model_plane(
        run,
        models,
        freqs,
        shares,
        n,
        cs,
        cl,
        cm,
        True,
        stokes=stokes,
        effective_beam=effective_beam,
        chan_width_mhz=chan_width_mhz,
    ).copy()


# --------------------------------------------------------------------------------------------
# Dirty-beam rendering of the uncleaned sky
# --------------------------------------------------------------------------------------------


TIME_OVERSAMPLE = 2  # dumps per anti-grating step, for accurate far sidelobes (when affordable)


def _rfft2(a) -> np.ndarray:
    """`np.fft.rfft2` of a float32 plane (complex64), via the shared threaded FFT helper."""
    return rfft2(np.asarray(a, dtype=np.float32))


def _irfft2_crop(spec, n: int, crop: slice) -> np.ndarray:
    """`np.fft.irfft2(spec, s=(n, n))[crop, crop]`, via the shared threaded FFT helper."""
    return irfft2_crop(np.asarray(spec, dtype=np.complex64), n, crop)


def sidelobe_sampling(run, n, channel_freq_mhz=None):
    """Dumps and frequencies whose uv sampling leaves no grating response inside the grid.

    Consecutive samples along a track must be closer than one uv cell of the padded grid, at
    the grid's uv limit: dH <= 4/n (hour angle) and df/f <= 4/n, with a 1.5 safety factor.
    Within the sample budget, time is sampled TIME_OVERSAMPLE times finer than that: far
    sidelobes average over the track, and too few dumps leave errors of several percent.
    """
    run.check_track()
    sweep_rad = run.up_sweep_rad  # only the time above the elevation limit is sampled
    n_up = run.n_timesteps_up
    nt_min = max(1, min(n_up, int(np.ceil(1.5 * sweep_rad * n / 4))))
    nt = max(1, min(n_up, int(np.ceil(TIME_OVERSAMPLE * 1.5 * sweep_rad * n / 4))))
    nb = len(run.array.e) * (len(run.array.e) - 1) // 2
    if channel_freq_mhz is not None:
        # The budget is a hard cap: on very large arrays it wins over the anti-grating minimum.
        cap = max(1, MAX_SAMPLES // max(1, nb))
        nt = min(max(nt_min, min(nt, cap)), cap)
        return nt, (float(channel_freq_mhz),)
    f0 = float(run.channel_frequencies_mhz.mean())
    bw = float(run.grid.bandwidth_mhz)
    nf = max(1, min(64, run.grid.n_channels, int(np.ceil(1.5 * bw / f0 * n / 4))))
    if nt * nf * nb > MAX_SAMPLES:
        nt = max(nt_min, MAX_SAMPLES // (nf * nb))
    if nt * nf * nb > MAX_SAMPLES:
        if nf == 1:
            nt = max(1, MAX_SAMPLES // max(1, nb))
        else:
            scale = math.sqrt(MAX_SAMPLES / (nt * nf * nb))
            nf = max(1, int(nf * scale))
            nt = max(1, min(int(nt * scale), MAX_SAMPLES // max(1, nf * nb)))
    freqs = f0 + ((np.arange(nf) + 0.5) / nf - 0.5) * bw
    return nt, tuple(round(float(f), 9) for f in freqs)


# One channel's sidelobe grids use the channel frequency quantised to 0.1% logarithmic slabs,
# so scrubbing through a cube reuses them (a dirty beam at most 0.05% too wide or narrow).
SIDELOBE_FREQ_STEP = 0.001


def _sidelobe_transfer(ctx: SplitContext, n, cs):
    run = ctx.run
    chan = ctx.channel_freq_mhz
    if chan is not None:
        chan = _dirty_channel_grid_freq(
            chan, float(run.channel_frequencies_mhz.mean()), SIDELOBE_FREQ_STEP
        )
    nt, freqs = sidelobe_sampling(run, n, chan)
    if ctx.exact:
        # Exact mode grids every dump, within the same sample budget as the adaptive sampling.
        nb = len(run.array.e) * (len(run.array.e) - 1) // 2
        cap = max(1, MAX_SAMPLES // max(1, len(freqs) * nb))
        nt = min(run.n_timesteps_up, cap)

    def build():
        g, sw, _, _, _ = grid_visibilities(
            run,
            ctx.weights,
            n,
            np.deg2rad(cs),
            ctx.gridding,
            ctx.exact,
            clip=True,
            frequencies_mhz=freqs,
            n_dumps=nt,
            rescale_gain=True,
        )
        return g, np.array(sw)

    key = ("sidelobes", n, round(float(cs), 12), nt, freqs)
    g, sw = build() if ctx.grid_cache is None else ctx.grid_cache(key, build)
    return _cached_dirty_transfer_r32(g, float(sw), ctx.gridding, cache=ctx.grid_cache is not None)


@dataclass(frozen=True)
class Box:
    """A square region of the sky (SIN offsets, deg) by centre and half-width."""

    cl: float
    cm: float
    half: float

    def contains(self, east, north):
        return np.maximum(np.abs(east - self.cl), np.abs(north - self.cm)) <= self.half

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(east min, east max, north min, north max), deg."""
        return (self.cl - self.half, self.cl + self.half, self.cm - self.half, self.cm + self.half)


@dataclass(frozen=True)
class _Intersect:
    a: Box
    b: Box

    def contains(self, east, north):
        return self.a.contains(east, north) & self.b.contains(east, north)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        a, b = self.a.bounds, self.b.bounds
        return max(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), min(a[3], b[3])


def _compact_spectrum(n, x, y, flux, sigma_px):
    """rfft2 of point/Gaussian sources at fractional pixel positions, evaluated exactly."""
    ky = np.fft.fftfreq(n).astype(np.float32)
    kx = np.fft.rfftfreq(n).astype(np.float32)
    out = np.zeros((n, n // 2 + 1), dtype=np.complex64)
    for s0 in range(0, len(flux), 512):
        sl = slice(s0, s0 + 512)
        c = (2 * np.pi**2 * sigma_px[sl] ** 2).astype(np.float32)
        ay = np.exp(
            (-2j * np.pi) * np.outer(ky, y[sl].astype(np.float32)) - np.outer(ky**2, c)
        ).astype(np.complex64)
        ax = np.exp(
            (-2j * np.pi) * np.outer(kx, x[sl].astype(np.float32)) - np.outer(kx**2, c)
        ).astype(np.complex64)
        out += (ay * flux[sl].astype(np.float32)) @ ax.T
    return out


def _smearing_sigma_arcsec(run, r_arcsec, freq_mhz, psf_beam_arcsec):
    """Gaussian blur with the Bridle & Schwab peak loss of time and bandwidth smearing."""
    bw, tm = smearing(
        r_arcsec,
        psf_beam_arcsec,
        run.grid.channel_width_mhz,
        freq_mhz,
        dump_s=effective_dump_time_s(run),
    )
    peak = np.clip(bw * tm, 1e-3, 1.0)
    return psf_beam_arcsec * np.sqrt(1.0 / peak - 1.0) * FWHM_TO_SIGMA


def _grid_lm(n, cs, cl, cm):
    offs = (np.arange(n) - n // 2) * cs
    east = cl - offs  # columns run west
    north = cm - offs  # rows run south
    return east[None, :], north[:, None]


def _image_plane(
    run,
    models,
    freqs,
    shares,
    n,
    cs,
    cl,
    cm,
    zone,
    *,
    effective_beam=None,
    chan_width_mhz: float | None = None,
) -> np.ndarray:
    """Jy/pixel plane of the image models inside `zone` on an n-grid (Stokes I).

    Each model is rendered only on the sub-grid covering its footprint within the zone (same
    pixel lattice), not on the whole padded grid: the padded grids are 5 views wide, and image
    models are usually much smaller, so pans and zooms stay cheap.
    """
    out = np.zeros((n, n))
    ra0, dec0 = float(run.center.ra.deg), float(run.center.dec.deg)
    z0, z1, z2, z3 = zone.bounds
    for m in models:
        fp = np.asarray(_footprint(m, ra0, dec0), dtype=np.float64)
        e0, e1, n0, n1 = z0, z1, z2, z3
        if np.all(np.isfinite(fp)):
            pad = 0.05 * max(fp[1] - fp[0], fp[3] - fp[2])
            e0, e1 = max(e0, fp[0] - pad), min(e1, fp[1] + pad)
            n0, n1 = max(n0, fp[2] - pad), min(n1, fp[3] + pad)
        if e1 < e0 or n1 < n0:
            continue
        # Columns run west (east falls with the column index), rows run south.
        c0 = max(0, math.floor(n // 2 - (e1 - cl) / cs) - 3)
        c1 = min(n, math.ceil(n // 2 - (e0 - cl) / cs) + 4)
        r0 = max(0, math.floor(n // 2 - (n1 - cm) / cs) - 3)
        r1 = min(n, math.ceil(n // 2 - (n0 - cm) / cs) + 4)
        if c1 <= c0 or r1 <= r0:
            continue
        ns = max(c1 - c0, r1 - r0)
        ns += ns % 2
        if ns >= n:
            east, north = _grid_lm(n, cs, cl, cm)
            out += model_plane(
                run,
                (m,),
                freqs,
                shares,
                n,
                cs,
                cl,
                cm,
                True,
                effective_beam=effective_beam,
                chan_width_mhz=chan_width_mhz,
            ) * zone.contains(east, north)
            continue
        # Sub-grid pixel (i, j) is main-grid pixel (r0 + i, c0 + j).
        scl = cl - (c0 + ns // 2 - n // 2) * cs
        scm = cm - (r0 + ns // 2 - n // 2) * cs
        sub = model_plane(
            run,
            (m,),
            freqs,
            shares,
            ns,
            cs,
            scl,
            scm,
            True,
            effective_beam=effective_beam,
            chan_width_mhz=chan_width_mhz,
        )
        east, north = _grid_lm(ns, cs, scl, scm)
        sub = sub * zone.contains(east, north)
        h, w = min(ns, n - r0), min(ns, n - c0)
        out[r0 : r0 + h, c0 : c0 + w] += sub[:h, :w]
    return out


def _cached_compact_spectrum(n, *arrays_and_segments) -> np.ndarray:
    """`compact_spectrum_anisotropic`, kept for the next image of the same field.

    The spectrum depends only on these numbers: a new noise seed or beam reuses it.
    """
    *arrays, segments = arrays_and_segments
    digest = hashlib.blake2b(str(n).encode(), digest_size=16)
    for a in (*arrays, *(part for segment in segments for part in segment)):
        digest.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    key = (digest.digest(),)
    spec = _COMPACT_CACHE.get(key, None)
    if spec is None:
        spec = compact_spectrum_anisotropic(n, *arrays, time_segments=segments)
        spec.flags.writeable = False
        _COMPACT_CACHE.put(key, None, spec, spec.nbytes)
    return spec


def _level_spectrum(
    ctx: SplitContext,
    split: Split,
    n,
    cs,
    cl,
    cm,
    zone,
    *,
    exact_mask_override: np.ndarray | None = None,
    return_exact_mask: bool = False,
):
    """Spectrum (rfft2) of the uncleaned sky in `zone` on one grid."""
    check_cancelled()
    run, freqs, shares, stokes = ctx.run, ctx.freqs, ctx.shares, ctx.stokes
    comps = split.comps
    keep = zone.contains(comps.east, comps.north) & (split.fraction != 0)
    weight = split.fraction * keep
    size_px = np.sqrt(comps.major * comps.minor) / (cs * 3600)
    if exact_mask_override is not None:
        exact_mask = exact_mask_override & keep
        exact_idx = np.flatnonzero(exact_mask)
    else:
        compact = keep & (comps.major < 3 * cs * 3600)
        order = np.flatnonzero(compact)
        order = order[np.argsort(-np.abs(comps.flux[order] * weight[order]))]
        exact_idx = order[:EXACT_SOURCES]
        exact_mask = np.zeros(comps.size, bool)
        exact_mask[exact_idx] = True

    # Extended components and compact ones beyond the exact budget: the preview's splat.
    splat_models = split.component_models(weight, keep & ~exact_mask)
    plane = (
        model_plane(
            run,
            splat_models,
            freqs,
            shares,
            n,
            cs,
            cl,
            cm,
            True,
            stokes=stokes,
            effective_beam=ctx.primary_beam,
        ).copy()
        if splat_models
        else np.zeros((n, n))
    )
    if split.uncleaned_images and stokes == "I":
        plane += _image_plane(
            run,
            split.uncleaned_images,
            freqs,
            shares,
            n,
            cs,
            cl,
            cm,
            zone,
            effective_beam=ctx.primary_beam,
            chan_width_mhz=ctx.chan_width_mhz,
        )
    smear_mod = None
    if ctx.smearing:
        f_mid = float(np.dot(freqs, shares))
        smear_mod = build_smearing_model(run, ctx.weights, eff_freq_mhz=f_mid)
        if plane.any():
            plane = smear_plane_batched(plane, smear_mod, cs, cl, cm)
    spec = _rfft2(plane)
    if len(exact_idx):
        e, nn = comps.east[exact_idx], comps.north[exact_idx]
        x = n // 2 - (e - cl) / cs
        y = n // 2 - (nn - cm) / cs
        fl = comps.flux[exact_idx] * weight[exact_idx]
        if smear_mod is not None:
            (xbw, ybw), (xt, yt) = smear_mod.vectors_px(e, nn, cs)
            t_segs = smear_mod.time_segments_px(e, nn, cs)
            spec += _cached_compact_spectrum(
                n,
                x,
                y,
                fl,
                comps.major[exact_idx] / (cs * 3600),
                comps.minor[exact_idx] / (cs * 3600),
                comps.pa[exact_idx],
                xbw,
                ybw,
                xt,
                yt,
                t_segs,
            )
        else:
            r = np.hypot(e, nn) * 3600
            f_mid = float(np.dot(freqs, shares))
            psf_beam = math.sqrt(ctx.psf_beam[0] * ctx.psf_beam[1])
            sig_smear = _smearing_sigma_arcsec(run, r, f_mid, psf_beam) / (cs * 3600)
            sig = np.hypot(size_px[exact_idx] * FWHM_TO_SIGMA, sig_smear)
            spec += _compact_spectrum(n, x, y, fl, sig)
    dropped = ~zone.contains(comps.east, comps.north) & (split.fraction != 0)
    if return_exact_mask:
        return spec, dropped, exact_mask
    return spec, dropped


@dataclass
class ResidualLayer:
    image: np.ndarray  # Jy/beam on the preview grid
    depth: CleanDepth
    outside_count: int  # components outside the imaged field with apparent flux
    outside_flux_jy: float
    brightest_outside_jy: float
    dropped_count: int  # components too far out to render (beyond the computed zone)
    dropped_flux_jy: float
    levels: int
    # WSClean -multiscale: extended emission is cleaned deeper than this Högbom-like model
    # assumes, so the extended-emission part of the layer is a conservative upper bound.
    multiscale: bool = False
    uncleaned_fraction: float = 1.0  # share of the apparent flux inside the image left uncleaned
    # Ratio of estimated full-resolution rms to displayed pixel-averaged rms (>= 1).
    rms_scale: float = 1.0


_LEVEL0_CACHE = _BoundedCache(256 * 2**20)
_WEIGHT_POWER_CACHE = _BoundedCache(64 * 2**20)
_COMPACT_CACHE = _BoundedCache(128 * 2**20)
_N_UV_BINS = 64
_N_RADIUS_QUANTILES = 16


@dataclass(frozen=True)
class SidelobeLevel:
    """One level of the multi-scale sidelobe pyramid."""

    cs: float  # cell size in deg
    cl: float  # grid centre east offset in deg
    cm: float  # grid centre north offset in deg
    zone: Box  # sky region rendered on this level
    coarse: bool  # True for cached coarse levels evaluated via _eval_rfft


@dataclass(frozen=True)
class LevelContribution:
    """Variance and source region contributed by one sidelobe level."""

    level: SidelobeLevel
    excluded: Box | None
    variance: float


def sidelobe_ladder(
    ef: float, size: int, cs: float, cl: float, cm: float, *, step: int = 4
) -> tuple[SidelobeLevel, ...]:
    """Ordered (finest to coarsest) sidelobe levels covering the view out to ZONE image widths.

    The finest level is always view-centred at cell `cs`. When the view is zoomed or panned,
    coarse levels cover wider zones at coarser UV cutoffs, ending with the phase-centred
    full-field level at `cs0 = ef / size`. Intermediate levels begin at `z = 4` (active when
    `zoom >= 8`) and grow by `step` (4 for dirty/residuals, 2 for calibration), keeping
    `zoom < 8` on the exact two-level path.
    """
    cs0 = ef / size
    view = SidelobeLevel(cs, cl, cm, Box(cl, cm, ZONE * size * cs), coarse=False)
    same = abs(cs0 - cs) <= 1e-9 * cs0 and abs(cl) < 1e-12 and abs(cm) < 1e-12
    if same:
        return (view,)
    zoom = cs0 / cs
    mid_zooms: list[int] = []
    z = 4
    while zoom >= 2 * z - 1e-9:
        mid_zooms.append(z)
        z *= step
    levels: list[SidelobeLevel] = [view]
    for z in reversed(mid_zooms):
        cs_k = cs0 / z
        w_k = size * cs_k
        snap = 0.5 * w_k
        cl_k = round(cl / snap) * snap + 0.0
        cm_k = round(cm / snap) * snap + 0.0
        levels.append(SidelobeLevel(cs_k, cl_k, cm_k, Box(cl_k, cm_k, ZONE * w_k), coarse=True))
    full_zone = Box(0.0, 0.0, ZONE * size * cs0)
    vb = view.zone.bounds
    fb = full_zone.bounds
    if not (
        vb[0] <= fb[0] + 1e-12
        and fb[1] <= vb[1] + 1e-12
        and vb[2] <= fb[2] + 1e-12
        and fb[3] <= vb[3] + 1e-12
    ):
        levels.append(SidelobeLevel(cs0, 0.0, 0.0, full_zone, coarse=True))
    return tuple(levels)


@lru_cache(maxsize=1)
def _sinc2_avg_table() -> tuple[np.ndarray, np.ndarray]:
    """Tabulate K(a) = (1/2pi) int_0^{2pi} sinc^2(a cos theta) dtheta on a log grid."""
    theta = (np.arange(1024, dtype=np.float64) + 0.5) * (0.5 * np.pi / 1024)
    ct = np.cos(theta)
    a_grid = np.concatenate([[0.0], np.geomspace(1e-3, 50.0, 512)])
    k_grid = np.empty_like(a_grid)
    k_grid[0] = 1.0
    k_grid[1:] = np.mean(np.sinc(a_grid[1:, None] * ct[None, :]) ** 2, axis=1)
    return a_grid, k_grid


def _k_sinc2_avg(a: np.ndarray) -> np.ndarray:
    """Azimuthal average <sinc^2(a cos theta)>_theta; asymptotic 1/(pi a) for a > 50."""
    a_grid, k_grid = _sinc2_avg_table()
    arr = np.asarray(a, dtype=np.float64)
    return np.where(
        arr > 50.0, 1.0 / (np.pi * np.maximum(arr, 1e-30)), np.interp(arr, a_grid, k_grid)
    )


def weighted_quantiles(
    values: np.ndarray, weights: np.ndarray, n: int = _N_RADIUS_QUANTILES
) -> np.ndarray:
    """Compress `(values, weights)` into `n` equal-weight midpoint quantiles."""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    total = float(cdf[-1])
    if total <= 0:
        return np.linspace(float(v[0]), float(v[-1]), n)
    cdf = (cdf - 0.5 * w) / total
    probs = (np.arange(n, dtype=np.float64) + 0.5) / n
    return np.interp(probs, cdf, v)


def level_source_weights(
    ctx: SplitContext,
    split: Split,
    zone: Box,
    excluded: Box | None,
    *,
    max_sources: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(east_deg, north_deg, norm_s2)` for the brightest sources in `zone \\ excluded`."""
    comps = split.comps
    keep = zone.contains(comps.east, comps.north) & (split.fraction != 0) & (comps.flux != 0)
    if excluded is not None:
        keep &= ~excluded.contains(comps.east, comps.north)
    idx = np.flatnonzero(keep)
    if len(idx):
        w2 = (comps.flux[idx] * split.fraction[idx]) ** 2
        if len(idx) > max_sources:
            top = np.argpartition(-w2, max_sources)[:max_sources]
            idx = idx[top]
            w2 = w2[top]
        total = float(w2.sum())
        if total > 0:
            return comps.east[idx], comps.north[idx], w2 / total
    if split.uncleaned_images and ctx.stokes == "I":
        ra0, dec0 = float(ctx.run.center.ra.deg), float(ctx.run.center.dec.deg)
        zb = zone.bounds
        es: list[float] = []
        ns: list[float] = []
        for m in split.uncleaned_images:
            fp = np.asarray(_footprint(m, ra0, dec0), dtype=np.float64)
            if not np.all(np.isfinite(fp)):
                continue
            e0, e1 = max(zb[0], fp[0]), min(zb[1], fp[1])
            n0, n1 = max(zb[2], fp[2]), min(zb[3], fp[3])
            if e1 < e0 or n1 < n0:
                continue
            ec, nc = 0.5 * (e0 + e1), 0.5 * (n0 + n1)
            if excluded is not None and bool(excluded.contains(ec, nc)):
                for ce, cn in ((e0, n0), (e0, n1), (e1, n0), (e1, n1)):
                    if not bool(excluded.contains(ce, cn)):
                        es.append(ce)
                        ns.append(cn)
            else:
                es.append(ec)
                ns.append(nc)
        if es:
            w = np.full(len(es), 1.0 / len(es), dtype=np.float64)
            return np.asarray(es, dtype=np.float64), np.asarray(ns, dtype=np.float64), w
    empty = np.zeros(0, dtype=np.float64)
    return empty, empty, empty


def _has_in_view_uncleaned(ctx: SplitContext, split: Split, view: Box) -> bool:
    """True if any uncleaned catalogue component or image footprint lies inside `view`."""
    comps = split.comps
    if np.any(view.contains(comps.east, comps.north) & (split.fraction != 0) & (comps.flux != 0)):
        return True
    if split.uncleaned_images and ctx.stokes == "I":
        ra0, dec0 = float(ctx.run.center.ra.deg), float(ctx.run.center.dec.deg)
        vb = view.bounds
        for m in split.uncleaned_images:
            fp = np.asarray(_footprint(m, ra0, dec0), dtype=np.float64)
            if not np.all(np.isfinite(fp)):
                return True
            if fp[1] >= vb[0] and fp[0] <= vb[1] and fp[3] >= vb[2] and fp[2] <= vb[3]:
                return True
    return False


def _dirty_rms_factor(ctx: SplitContext, clip_cs_deg: float, box_cs_deg: float) -> float:
    """Full-resolution / display rms factor from the dirty-PSF UV imaging-weight transfer."""
    d = ctx.weights.density
    cached = _WEIGHT_POWER_CACHE.get(("dirty-power", id(ctx.weights)), ctx.weights)
    if cached is None:
        w = np.asarray(d.grid, dtype=np.float64) * np.asarray(ctx.weights.gain, dtype=np.float64)
        w2 = w * w
        total = float(w2.sum())
        cached = (w2, total)
        _WEIGHT_POWER_CACHE.put(("dirty-power", id(ctx.weights)), ctx.weights, cached, w2.nbytes)
    w2, total = cached
    if total <= 0:
        return 1.0
    n = len(d.grid)
    freq_scale = (
        float(ctx.channel_freq_mhz) / float(ctx.run.channel_frequencies_mhz.mean())
        if ctx.channel_freq_mhz is not None
        else 1.0
    )
    kx = (np.arange(n, dtype=np.float64) - n // 2) * (d.du * freq_scale)
    lim = 0.5 / math.radians(clip_cs_deg)
    b = np.sinc(kx * math.radians(box_cs_deg)) * (np.abs(kx) < lim)
    b2 = b * b
    kept = float(b2 @ (w2 @ b2))
    if kept <= 0:
        return 1.0
    return max(1.0, math.sqrt(total / kept))


def _dirty_radial_hists(
    ctx: SplitContext, clip_cs_deg: float, box_cs_deg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached 64-bin radial `|u|` histograms of `W_img^2` (full and display-filtered)."""
    d = ctx.weights.density
    base = _WEIGHT_POWER_CACHE.get(("dirty-radial", id(ctx.weights)), ctx.weights)
    if base is None:
        cached = _WEIGHT_POWER_CACHE.get(("dirty-power", id(ctx.weights)), ctx.weights)
        if cached is None:
            w = np.asarray(d.grid, dtype=np.float64) * np.asarray(
                ctx.weights.gain, dtype=np.float64
            )
            w2 = w * w
            cached = (w2, float(w2.sum()))
            _WEIGHT_POWER_CACHE.put(
                ("dirty-power", id(ctx.weights)), ctx.weights, cached, w2.nbytes
            )
        w2, _ = cached
        n = len(d.grid)
        kx0 = (np.arange(n, dtype=np.float64) - n // 2) * d.du
        u_rad = np.hypot(kx0[None, :], kx0[:, None]).ravel()
        u_max = max(float(u_rad.max()), d.du, 1.0)
        u_lo = max(1.0, min(d.du * 0.5, u_max * 1e-4))
        u_edges = np.geomspace(u_lo, u_max * 1.01, _N_UV_BINS + 1)
        u_c0 = np.sqrt(u_edges[:-1] * u_edges[1:])
        bins = np.clip(np.searchsorted(u_edges, u_rad) - 1, 0, _N_UV_BINS - 1).astype(np.int16)
        h_full = np.bincount(bins, weights=w2.ravel(), minlength=_N_UV_BINS)
        base = (w2, kx0, u_c0, bins, h_full)
        _WEIGHT_POWER_CACHE.put(
            ("dirty-radial", id(ctx.weights)),
            ctx.weights,
            base,
            bins.nbytes + kx0.nbytes + u_c0.nbytes + h_full.nbytes,
        )
    w2, kx0, u_c0, bins, h_full = base
    freq_scale = (
        float(ctx.channel_freq_mhz) / float(ctx.run.channel_frequencies_mhz.mean())
        if ctx.channel_freq_mhz is not None
        else 1.0
    )
    disp_key = (
        "dirty-radial-disp",
        id(ctx.weights),
        round(float(clip_cs_deg), 12),
        round(float(box_cs_deg), 12),
        round(freq_scale, 9),
    )
    h_disp = _WEIGHT_POWER_CACHE.get(disp_key, ctx.weights)
    if h_disp is None:
        kx = kx0 * freq_scale
        lim = 0.5 / math.radians(clip_cs_deg)
        b = np.sinc(kx * math.radians(box_cs_deg)) * (np.abs(kx) < lim)
        b2 = b * b
        h_disp = np.bincount(bins, weights=(w2 * np.outer(b2, b2)).ravel(), minlength=_N_UV_BINS)
        _WEIGHT_POWER_CACHE.put(disp_key, ctx.weights, h_disp, h_disp.nbytes)
    return u_c0 * freq_scale, h_full, h_disp


def _dirty_rms_factor_bw(
    ctx: SplitContext,
    split: Split,
    contrib: LevelContribution,
    *,
    size: int,
    cs: float,
    cl: float,
    cm: float,
) -> float:
    """Bandwidth-decorrelation-weighted full-res / display rms factor for off-view sidelobes."""
    lv = contrib.level
    chan_w = (
        float(ctx.chan_width_mhz)
        if ctx.chan_width_mhz is not None
        else float(ctx.run.grid.channel_width_mhz)
    )
    bw_frac = (
        chan_w / float(ctx.channel_freq_mhz)
        if ctx.channel_freq_mhz is not None
        else float(ctx.run.grid.bandwidth_mhz) / float(ctx.run.channel_frequencies_mhz.mean())
    )
    if bw_frac <= 0:
        return _dirty_rms_factor(ctx, lv.cs, cs)
    ee, nn, w2 = level_source_weights(ctx, split, lv.zone, contrib.excluded)
    if len(ee) == 0:
        return _dirty_rms_factor(ctx, lv.cs, cs)
    u_c, h_full, h_disp = _dirty_radial_hists(ctx, lv.cs, cs)
    offs = (np.arange(8, dtype=np.float64) + 0.5) / 8.0 - 0.5
    gx, gy = np.meshgrid(cl + offs * (size * cs), cm + offs * (size * cs))
    vx, vy = gx.ravel(), gy.ravel()
    r_rad = np.deg2rad(np.hypot(vx[None, :] - ee[:, None], vy[None, :] - nn[:, None]))
    r_floor = math.radians(max(cs, 1e-6))
    # Dirty-PSF sidelobe variance decays ~1/r^2, so weight radii by S^2 / r^2 across the view.
    joint_w = w2[:, None] / (np.maximum(r_rad, r_floor) ** 2)
    r_q = weighted_quantiles(r_rad.ravel(), joint_w.ravel(), _N_RADIUS_QUANTILES)
    k_bw = np.mean(_k_sinc2_avg(bw_frac * np.outer(u_c, r_q)), axis=1)
    p_full = float(np.dot(h_full, k_bw))
    p_disp = float(np.dot(h_disp, k_bw))
    if p_disp <= 0:
        return 1.0
    return max(1.0, math.sqrt(p_full / p_disp))


def _eval_rfft(spec, n, x, y, wx=1.0, wy=1.0):
    """Band-limited (exact Fourier) evaluation of an rfft2 spectrum at grid coordinates.

    `x` are fractional column and `y` fractional row positions (pixels of the n-grid) of an
    axis-aligned output grid, so the sum separates into two matrix products. `wx` (rfft
    columns) and `wy` (rows) are optional separable weights applied to the spectrum.
    """
    ky = np.fft.fftfreq(n)
    kx = np.fft.rfftfreq(n)
    twice = np.full(len(kx), 2.0)
    twice[0] = 1.0
    if n % 2 == 0:
        twice[-1] = 1.0
    ey = (np.exp(2j * np.pi * np.outer(y, ky)) * wy).astype(np.complex64)
    ex = (np.exp(2j * np.pi * np.outer(kx, x)) * (twice * wx)[:, None]).astype(np.complex64)
    return (ey @ spec.astype(np.complex64) @ ex).real / (n * n)


def render_sidelobe_image(
    ctx: SplitContext,
    split: Split,
    *,
    size,
    cs,
    cl,
    cm,
    transfer=None,
    transfer_key=None,
    ladder_step: int = 4,
    return_level_vars: bool = False,
):
    """Render a sky split through a sidelobe transfer on a multi-level zoom ladder.

    The finest level renders sources within ZONE view widths of the view centre on a grid PAD
    views wide, wrap-free. Coarser levels cover successively wider zones (starting at zoom 4
    when zoom >= 8, up to the phase-centred full-field grid at `effective_fov / size`); each
    coarse level subtracts the already-rendered finer zone and evaluates onto the view pixels
    by an exact separable Fourier sum. Sources beyond all zones are counted as dropped.
    """
    run, tag = ctx.run, ctx.tag
    ef = run.geometries[tag].effective_fov_deg
    ladder = sidelobe_ladder(ef, size, cs, cl, cm, step=ladder_step)
    n1 = PAD * size
    view_lv = ladder[0]
    crop = slice(n1 // 2 - size // 2, n1 // 2 - size // 2 + size)
    t1 = _sidelobe_transfer(ctx, n1, cs) if transfer is None else transfer(cs)
    spec1, dropped = _level_spectrum(ctx, split, n1, cs, cl, cm, view_lv.zone)
    image = _irfft2_crop(spec1 * t1, n1, crop)
    contribs: list[LevelContribution] = []
    if return_level_vars:
        contribs.append(LevelContribution(view_lv, None, float(image.var(dtype=np.float64))))
    has_images = bool(split.uncleaned_images and ctx.stokes == "I")
    offs = (np.arange(size) - size // 2) * cs if len(ladder) > 1 else None
    prev_zone = view_lv.zone
    for lv in ladder[1:]:
        n0 = PAD * size
        cs_k, cl_k, cm_k, zone_k = lv.cs, lv.cl, lv.cm, lv.zone
        t0 = _sidelobe_transfer(ctx, n0, cs_k) if transfer is None else transfer(cs_k)
        if cl_k == 0.0 and cm_k == 0.0:
            key = ("level0", ctx.key(), split.key, n0, round(cs_k, 12))
        else:
            key = (
                "level0",
                ctx.key(),
                split.key,
                n0,
                round(cs_k, 12),
                round(cl_k, 12),
                round(cm_k, 12),
            )
        if transfer_key is not None:
            key = (*key, transfer_key)
        hit = _LEVEL0_CACHE.get(key, ctx.weights)
        if hit is None:
            spec0, dropped0, exact_mask0 = _level_spectrum(
                ctx, split, n0, cs_k, cl_k, cm_k, zone_k, return_exact_mask=True
            )
            hit = ((spec0 * t0).astype(np.complex64), dropped0, exact_mask0)
            _LEVEL0_CACHE.put(key, ctx.weights, hit, hit[0].nbytes + hit[1].nbytes + hit[2].nbytes)
        full0, dropped0, exact_mask0 = hit
        # Remove the coarse rendering of sources already drawn by finer levels.
        inter = _Intersect(zone_k, prev_zone)
        ib = inter.bounds
        in0 = zone_k.contains(split.comps.east, split.comps.north) & (split.fraction != 0)
        in_both = in0 & prev_zone.contains(split.comps.east, split.comps.north)
        if ib[1] < ib[0] or ib[3] < ib[2] or (not has_images and not np.any(in_both)):
            far = full0
        elif not has_images and np.array_equal(in0, in_both):
            far = None
        else:
            spec_in, _ = _level_spectrum(
                ctx, split, n0, cs_k, cl_k, cm_k, inter, exact_mask_override=exact_mask0
            )
            far = full0 - spec_in * t0
        var_k = 0.0
        if far is not None:
            # Each coarse transfer averages over its own larger pixels: re-box to the view's.
            ky = np.fft.fftfreq(n0)
            kx = np.fft.rfftfreq(n0)
            r = cs / cs_k
            wy, wx = (np.sinc(k * r) / np.sinc(k) for k in (ky, kx))
            x0 = n0 // 2 - (cl - cl_k - offs) / cs_k
            y0 = n0 // 2 - (cm - cm_k - offs) / cs_k
            far_image = _eval_rfft(far, n0, x0, y0, wx, wy)
            if return_level_vars:
                var_k = float(far_image.var(dtype=np.float64))
            image = image + far_image
        if return_level_vars:
            contribs.append(LevelContribution(lv, prev_zone, var_k))
        dropped = dropped & dropped0
        prev_zone = zone_k
    levels = len(ladder)
    if return_level_vars:
        return image, dropped, levels, tuple(contribs)
    return image, dropped, levels


def residual_layer(ctx: SplitContext, split: Split, *, size, cs, cl, cm) -> ResidualLayer:
    """The uncleaned sky convolved with the dirty beam, cropped to the preview."""
    image, dropped, levels, contribs = render_sidelobe_image(
        ctx, split, size=size, cs=cs, cl=cl, cm=cm, return_level_vars=True
    )
    var_disp = float(image.var(dtype=np.float64))
    if var_disp > 0:
        view_box = Box(cl, cm, 0.5 * size * cs)
        in_view_l1 = _has_in_view_uncleaned(ctx, split, view_box)
        var_full = var_disp
        for contrib in contribs:
            if contrib.variance <= 0:
                continue
            if not contrib.level.coarse and in_view_l1:
                fk = _dirty_rms_factor(ctx, contrib.level.cs, cs)
            else:
                fk = _dirty_rms_factor_bw(ctx, split, contrib, size=size, cs=cs, cl=cl, cm=cm)
            var_full += (fk * fk - 1.0) * contrib.variance
        rms_scale = max(1.0, math.sqrt(max(var_full, 0.0) / var_disp))
    else:
        rms_scale = 1.0
    comps = split.comps
    outside = ~split.inside(comps.east, comps.north) & (comps.flux != 0)
    return ResidualLayer(
        image=image,
        depth=split.depth,
        outside_count=int(outside.sum()),
        outside_flux_jy=float(np.abs(comps.flux[outside]).sum()),
        brightest_outside_jy=float(np.abs(comps.flux[outside]).max(initial=0.0)),
        dropped_count=int((dropped & (comps.flux != 0)).sum()),
        dropped_flux_jy=float(np.abs(comps.flux[dropped]).sum()),
        levels=levels,
        multiscale=split.depth.multiscale,
        uncleaned_fraction=split.uncleaned_fraction,
        rms_scale=rms_scale,
    )


def outside_source_check(run, tag, rms_jy, *, effective_beam=None) -> list[DiagnosticCheck]:
    """Note catalogue sources outside the imaged field: CLEAN cannot remove their sidelobes."""
    f = float(run.channel_frequencies_mhz.mean())
    stokes = pass_imaging_flags(run, tag).pol
    comps = component_table(run, run.models, (f,), (1.0,), stokes, effective_beam=effective_beam)
    half = run.geometries[tag].effective_fov_deg / 2
    outside = (np.maximum(np.abs(comps.east), np.abs(comps.north)) > half) & (comps.flux != 0)
    if not outside.any():
        return []
    flux = np.abs(comps.flux[outside])
    k = int(np.argmax(flux))
    r_arcmin = float(np.hypot(comps.east[outside][k], comps.north[outside][k]) * 60)
    s_max = float(flux[k])
    snr = s_max / rms_jy if rms_jy else None
    strong = snr is not None and snr >= 1000
    count = int(outside.sum())
    return [
        DiagnosticCheck(
            severity="warning" if strong else "info",
            code="outside_sources",
            source="Planner",
            message=f"{count} catalogue {'source lies' if count == 1 else 'sources lie'} outside "
            f'the "{tag}" image; the brightest has {s_max * 1e3:.3g} mJy after the primary beam'
            + (f" ({snr:,.0f}σ)" if snr else "")
            + f", {r_arcmin:.1f}′ from the centre. CLEAN does not remove them, so their "
            "sidelobes stay in the image. Turn on CLEAN residuals under Imaging effects in "
            "the Setup panel to see them.",
        )
    ]
