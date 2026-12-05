/* Perceptual inferno-like LUT and radio-astronomy display transfer functions
 * for client-side float32 rendering.
 *
 * The default "asinh" stretch is noise-anchored: the softening parameter β is
 * tied to the image rms σ, so the transfer is linear for |v − vmin| ≲ β (thermal
 * noise texture and faint 3–30σ emission stay visible) and logarithmic above it
 * (1000σ+ cores do not saturate).
 *
 *   t(v) = asinh((v − vmin) / β) / asinh((vmax − vmin) / β)
 */

export type StretchMode = "asinh" | "sqrt" | "linear";
export type ColormapId = "inferno" | "viridis" | "cubehelix" | "gray" | "rdbu";

export const COLORMAP_OPTIONS: Array<{ id: ColormapId; label: string }> = [
  { id: "inferno", label: "Inferno" },
  { id: "viridis", label: "Viridis" },
  { id: "cubehelix", label: "Cubehelix" },
  { id: "gray", label: "Grayscale" },
  { id: "rdbu", label: "Blue–Red" },
];

export interface DisplayScale {
  vmin: number;
  vmax: number;
  /** asinh softening in the same physical unit as vmin/vmax (Jy/beam). */
  beta: number;
  stretch: StretchMode;
}

type RgbStop = [number, number, number, number];

const IS_LITTLE_ENDIAN = (() => {
  const u16 = new Uint16Array([0x00ff]);
  return new Uint8Array(u16.buffer)[0] === 0xff;
})();

function packRgba(r: number, g: number, b: number, a = 255): number {
  return IS_LITTLE_ENDIAN
    ? (((a & 0xff) << 24) | ((b & 0xff) << 16) | ((g & 0xff) << 8) | (r & 0xff)) >>> 0
    : (((r & 0xff) << 24) | ((g & 0xff) << 16) | ((b & 0xff) << 8) | (a & 0xff)) >>> 0;
}

/** Dark matte RGBA word (R=0x12, G=0x14, B=0x18, A=0xff) used for NaN/±Inf pixels. */
const MASK_BACKGROUND = packRgba(0x12, 0x14, 0x18, 0xff);
const MASK_STRIPE = packRgba(0x27, 0x2b, 0x32, 0xff);

function maskedPixel(index: number, size: number): number {
  const diagonal = (index % size) + Math.floor(index / size);
  return diagonal % 8 < 2 ? MASK_STRIPE : MASK_BACKGROUND;
}

function buildStopLut(stops: RgbStop[]): Uint8Array {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s = 0;
    while (s < stops.length - 2 && t > stops[s + 1][0]) s++;
    const a = stops[s];
    const b = stops[s + 1];
    const f = (t - a[0]) / Math.max(b[0] - a[0], 1e-9);
    lut[i * 3] = Math.round(a[1] + (b[1] - a[1]) * f);
    lut[i * 3 + 1] = Math.round(a[2] + (b[2] - a[2]) * f);
    lut[i * 3 + 2] = Math.round(a[3] + (b[3] - a[3]) * f);
  }
  return lut;
}

/** Dave Green (2011) Cubehelix LUT — monotonic intensity for radio astronomy. */
function buildCubehelixLut(): Uint8Array {
  const lut = new Uint8Array(256 * 3);
  const start = 0.5;
  const rots = -1.5;
  const hue = 1.0;
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    const angle = 2 * Math.PI * (start / 3 + rots * t);
    const amp = (hue * t * (1 - t)) / 2;
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    const r = t + amp * (-0.14861 * cos + 1.78277 * sin);
    const g = t + amp * (-0.29227 * cos - 0.90649 * sin);
    const b = t + amp * (1.97294 * cos);
    lut[i * 3] = Math.round(255 * Math.min(1, Math.max(0, r)));
    lut[i * 3 + 1] = Math.round(255 * Math.min(1, Math.max(0, g)));
    lut[i * 3 + 2] = Math.round(255 * Math.min(1, Math.max(0, b)));
  }
  return lut;
}

function buildLut32(rgb: Uint8Array): Uint32Array {
  const out = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    out[i] = packRgba(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2], 255);
  }
  return out;
}

export const INFERNO_LUT: Uint8Array = buildStopLut([
  [0.0, 0, 0, 4],
  [0.14, 27, 12, 66],
  [0.28, 74, 12, 107],
  [0.42, 120, 28, 109],
  [0.56, 165, 44, 96],
  [0.7, 207, 68, 70],
  [0.82, 237, 105, 37],
  [0.92, 251, 155, 6],
  [1.0, 252, 255, 164],
]);

const VIRIDIS_LUT: Uint8Array = buildStopLut([
  [0.0, 68, 1, 84],
  [0.14, 72, 36, 117],
  [0.28, 65, 68, 135],
  [0.42, 53, 95, 141],
  [0.56, 42, 120, 142],
  [0.7, 34, 144, 140],
  [0.82, 68, 170, 114],
  [0.92, 144, 215, 67],
  [1.0, 253, 231, 37],
]);

const GRAY_LUT: Uint8Array = buildStopLut([
  [0.0, 0, 0, 0],
  [1.0, 255, 255, 255],
]);

const RDBU_LUT: Uint8Array = buildStopLut([
  [0.0, 17, 45, 108],
  [0.18, 33, 102, 172],
  [0.36, 103, 169, 207],
  [0.5, 240, 242, 246],
  [0.64, 239, 138, 98],
  [0.82, 178, 24, 43],
  [1.0, 103, 0, 31],
]);

const CUBEHELIX_LUT: Uint8Array = buildCubehelixLut();

export const COLORMAP_LUTS: Record<ColormapId, Uint8Array> = {
  inferno: INFERNO_LUT,
  viridis: VIRIDIS_LUT,
  cubehelix: CUBEHELIX_LUT,
  gray: GRAY_LUT,
  rdbu: RDBU_LUT,
};

export const COLORMAP_LUT32: Record<ColormapId, Uint32Array> = {
  inferno: buildLut32(INFERNO_LUT),
  viridis: buildLut32(VIRIDIS_LUT),
  cubehelix: buildLut32(CUBEHELIX_LUT),
  gray: buildLut32(GRAY_LUT),
  rdbu: buildLut32(RDBU_LUT),
};

const CMAP_ORDER: ColormapId[] = COLORMAP_OPTIONS.map((o) => o.id);

export function getColormapLut(cmap: ColormapId = "inferno"): Uint8Array {
  return COLORMAP_LUTS[cmap] ?? INFERNO_LUT;
}

export function getColormapLut32(cmap: ColormapId = "inferno"): Uint32Array {
  return COLORMAP_LUT32[cmap] ?? COLORMAP_LUT32.inferno;
}

/** Build a 256 × N_CMAPS RGBA8 texture payload for WebGL2 LUT sampling. */
export function buildColormapTextureRgba(): {
  rgba: Uint8Array;
  width: number;
  height: number;
  rowOf: (id: ColormapId) => number;
} {
  const width = 256;
  const height = CMAP_ORDER.length;
  const rgba = new Uint8Array(width * height * 4);
  for (let row = 0; row < height; row++) {
    const lut = getColormapLut(CMAP_ORDER[row]);
    const rowOff = row * width * 4;
    for (let x = 0; x < width; x++) {
      const p = rowOff + x * 4;
      rgba[p] = lut[x * 3];
      rgba[p + 1] = lut[x * 3 + 1];
      rgba[p + 2] = lut[x * 3 + 2];
      rgba[p + 3] = 255;
    }
  }
  return {
    rgba,
    width,
    height,
    rowOf: (id: ColormapId) => {
      const idx = CMAP_ORDER.indexOf(id);
      return idx >= 0 ? idx : 0;
    },
  };
}

/** Which noise level anchors the colour scale and the σ contours. */
export type SigmaRefMode = "image" | "display";

/** The preview-header numbers the reference σ is built from. */
export interface SigmaRefInputs {
  /** Measured rms of the displayed, possibly pixel-averaged preview. */
  sigma_jy: number;
  /** Full-resolution thermal noise of the image (zoom-independent); 0 or absent if unknown. */
  image_sigma_jy?: number;
  residuals?: { layer_rms_jy: number | null; layer_rms_display_jy?: number | null } | null;
  calibration?: { layer_rms_jy: number; layer_rms_display_jy?: number } | null;
}

/**
 * Reference σ (Jy/beam) for the Auto stretch, β and σ contours.
 *
 * "image" (CARTA-like, default): the full-resolution image noise, so the scale does not change
 * when zooming even though zoomed-out display pixels average the noise down. The full-resolution
 * (pixel-averaging corrected) rms of each displayed artefact layer (CLEAN residuals and
 * calibration scatter) is added in quadrature, including on noiseless plans (`image_sigma_jy = 0`,
 * `sigma_jy = 0`). Falls back to the displayed σ (with displayed layer rms) only when an older
 * server omits `image_sigma_jy` while reporting a positive `sigma_jy`.
 * "display": the measured rms of the displayed pixels (drops as √N when pixel-averaged).
 */
export function referenceSigma(meta: SigmaRefInputs | null | undefined, mode: SigmaRefMode): number {
  if (!meta) return 0;
  const shown = Number.isFinite(meta.sigma_jy) && meta.sigma_jy > 0 ? meta.sigma_jy : 0;
  if (mode === "display") return shown;
  const img = meta.image_sigma_jy;
  const hasImg = img != null && Number.isFinite(img) && img > 0;
  const base = hasImg ? img : shown;
  const useFull = hasImg || !(shown > 0);
  const resRaw = useFull
    ? meta.residuals?.layer_rms_jy
    : (meta.residuals?.layer_rms_display_jy ?? meta.residuals?.layer_rms_jy);
  const calRaw = useFull
    ? meta.calibration?.layer_rms_jy
    : (meta.calibration?.layer_rms_display_jy ?? meta.calibration?.layer_rms_jy);
  const resRms = resRaw != null && Number.isFinite(resRaw) && resRaw > 0 ? resRaw : 0;
  const calRms = calRaw != null && Number.isFinite(calRaw) && calRaw > 0 ? calRaw : 0;
  return Math.hypot(base, resRms, calRms);
}

/** Fraction of the display span below which a bright field starts to dominate β.
 * At ≳ 1000:1 dynamic range per 3σ, β grows with the span so extremely bright
 * fields keep some contrast in the cores; below that β = 3σ exactly. */
const BETA_SPAN_FLOOR = 1 / 3000;
/** Fallback softening (fraction of span) for noiseless images (σ = 0). */
export const BETA_NOISELESS = 1 / 300;

/** Noise-anchored asinh softening β (physical units). */
export function noiseAnchoredBeta(vmin: number, vmax: number, sigma: number): number {
  const span = Math.max(vmax - vmin, 1e-30);
  if (!(sigma > 0) || !Number.isFinite(sigma)) return span * BETA_NOISELESS;
  return Math.max(3 * sigma, span * BETA_SPAN_FLOOR);
}

export type ScaleMode = "auto" | "faint" | "p99.5" | "p99" | "p95" | "minmax";

export interface PreviewScaleStats {
  peak: number;
  robustPeak: number;
  min: number;
  p9997: number;
  q0025: number;
  q9975: number;
  q005: number;
  q995: number;
  q025: number;
  q975: number;
}

/** Lower noise anchor (in units of reference σ) for Stokes I Auto/Faint scales. */
export const AUTO_MIN_SIGMA = -2.5;
/**
 * Minimum upper anchor (in units of reference σ) for Stokes I Auto scales when noise is present.
 * Matches the ~4σ positive peak of a 256² full-resolution Gaussian noise field and places v = 0
 * at the midpoint of the default β = 3σ asinh ramp, preventing pixel-averaged empty/faint views
 * (where displayed peak ≪ σ_img) from collapsing into a negative-heavy colour bar.
 */
export const AUTO_NOISE_TOP_SIGMA = 4;
/** Robust 99.97th-percentile floor (in units of σ) for sqrt/linear/PB-corrected Auto scales. */
export const AUTO_ROBUST_FLOOR_SIGMA = 10;
/** Upper anchor (in units of σ) for the Faint preset. */
export const FAINT_MAX_SIGMA = 25;

export interface PresetScaleInputs {
  stats: PreviewScaleStats | null;
  mode: ScaleMode;
  gain: number;
  sigma: number;
  stretch: StretchMode;
  isSignedStokes: boolean;
  pbCorrected: boolean;
}

/** Compute unlocked colour-scale bounds (vmin, vmax, beta) for a preset mode and gain. */
export function computePresetScale({
  stats,
  mode,
  gain: g,
  sigma,
  stretch,
  isSignedStokes,
  pbCorrected,
}: PresetScaleInputs): { vmin: number; vmax: number; beta: number } {
  if (!stats) return { vmin: 0, vmax: 1, beta: BETA_NOISELESS };
  if (mode === "p99.5" || mode === "p99" || mode === "p95") {
    const [loRaw, hiRaw] =
      mode === "p99.5"
        ? [stats.q0025, stats.q9975]
        : mode === "p99"
          ? [stats.q005, stats.q995]
          : [stats.q025, stats.q975];
    if (isSignedStokes) {
      const half = Math.max(Math.abs(loRaw), Math.abs(hiRaw), 3 * sigma, 1e-9) * g;
      return { vmin: -half, vmax: half, beta: noiseAnchoredBeta(-half, half, sigma) };
    }
    const vmin = loRaw;
    const base = hiRaw > vmin ? hiRaw : vmin + Math.max(Math.abs(vmin), 5 * sigma, 1e-9);
    const vmax = vmin + (base - vmin) * g;
    return { vmin, vmax, beta: noiseAnchoredBeta(vmin, vmax, sigma) };
  }
  if (mode === "minmax") {
    const vmin = stats.min;
    const base = stats.peak > vmin ? stats.peak : vmin + Math.max(Math.abs(vmin), 5 * sigma, 1e-9);
    const vmax = vmin + (base - vmin) * g;
    return { vmin, vmax, beta: noiseAnchoredBeta(vmin, vmax, sigma) };
  }
  if (isSignedStokes) {
    const absPeak = pbCorrected
      ? Math.max(Math.abs(stats.q0025), Math.abs(stats.p9997), 5 * sigma, 1e-9)
      : Math.max(Math.abs(stats.peak), Math.abs(stats.min), 5 * sigma, 1e-9);
    const half = (mode === "faint" && sigma > 0 ? FAINT_MAX_SIGMA * sigma : absPeak) * g;
    return { vmin: -half, vmax: half, beta: noiseAnchoredBeta(-half, half, sigma) };
  }
  const vmin =
    sigma > 0 ? AUTO_MIN_SIGMA * sigma : Math.min(0, pbCorrected ? stats.q0025 : stats.min);
  let base: number;
  const robust =
    sigma > 0
      ? Math.min(stats.robustPeak, Math.max(AUTO_ROBUST_FLOOR_SIGMA * sigma, stats.p9997))
      : stats.p9997 > vmin
        ? stats.p9997
        : stats.robustPeak;
  if (mode === "faint" && sigma > 0) {
    base = FAINT_MAX_SIGMA * sigma;
  } else {
    // Auto: the noise-anchored asinh already compresses bright cores, so it can
    // span to the peak; sqrt/linear/PB-corrected need a robust (99.97th percentile)
    // clip. Floor vmax at +4σ when noise is present so zoomed-out (pixel-averaged)
    // empty or faint fields keep a balanced scale around zero.
    const raw = stretch === "asinh" && !pbCorrected ? stats.peak : robust;
    base = sigma > 0 ? Math.max(raw, AUTO_NOISE_TOP_SIGMA * sigma) : raw;
  }
  if (!(base > vmin) || !Number.isFinite(base)) {
    base = vmin + Math.max(Math.abs(vmin), 5 * sigma, 1e-9);
  }
  const vmax = vmin + (base - vmin) * g;
  return { vmin, vmax, beta: noiseAnchoredBeta(vmin, vmax, sigma) };
}

/** Forward transfer v → t ∈ [0, 1]. */
export function valueToUnit(value: number, s: DisplayScale): number {
  if (!Number.isFinite(value)) return 0;
  const span = Math.max(s.vmax - s.vmin, 1e-30);
  const x = value - s.vmin;
  if (x <= 0) return 0;
  if (x >= span) return 1;
  if (s.stretch === "linear") return x / span;
  if (s.stretch === "sqrt") return Math.sqrt(x / span);
  const beta = s.beta > 0 ? s.beta : span * BETA_NOISELESS;
  return Math.asinh(x / beta) / Math.asinh(span / beta);
}

/** Exact inverse transfer t → v (used to place colour-bar ticks). */
export function unitToValue(t: number, s: DisplayScale): number {
  const span = Math.max(s.vmax - s.vmin, 1e-30);
  const u = Math.max(0, Math.min(1, t));
  if (s.stretch === "linear") return s.vmin + u * span;
  if (s.stretch === "sqrt") return s.vmin + u * u * span;
  const beta = s.beta > 0 ? s.beta : span * BETA_NOISELESS;
  return s.vmin + beta * Math.sinh(u * Math.asinh(span / beta));
}

export function lutIndex(t: number): number {
  return Math.min(255, Math.max(0, Math.round(t * 255)));
}

/** Reusable 65536-entry value-to-RGBA32 table (~256 KiB) for zero-GC CPU fallback rendering. */
const VALUE_LUT_64K = new Uint32Array(65536);

export function renderFloat32ToImageData(
  data: Float32Array,
  size: number,
  scale: DisplayScale,
  cmap: ColormapId = "inferno",
  sigma = 0,
  target?: ImageData,
): ImageData {
  const nPx = size * size;
  const img =
    target && target.width === size && target.height === size
      ? target
      : new ImageData(new Uint8ClampedArray(nPx * 4), size, size);
  const words = new Uint32Array(img.data.buffer, img.data.byteOffset, nPx);
  const lut32 = getColormapLut32(cmap);
  const lut0 = lut32[0];
  const lut255 = lut32[255];
  const { vmin, vmax } = scale;

  if (!(vmax > vmin)) {
    for (let i = 0; i < nPx; i++) {
      const v = data[i];
      words[i] =
        v !== v || v === Infinity || v === -Infinity
          ? maskedPixel(i, size)
          : v <= vmin
            ? lut0
            : lut255;
    }
    return img;
  }

  const span = vmax - vmin;
  // Use a 65536-entry value LUT whenever 16-bit quantization resolves well below σ (≤ 0.06σ/step).
  if (scale.stretch === "linear" || (sigma > 0 && span <= 4096 * sigma)) {
    if (scale.stretch === "linear") {
      for (let k = 0; k < 65536; k++) {
        VALUE_LUT_64K[k] = lut32[((k * 255 + 32767) / 65535) | 0];
      }
    } else if (scale.stretch === "sqrt") {
      for (let k = 0; k < 65536; k++) {
        VALUE_LUT_64K[k] = lut32[(Math.sqrt(k / 65535) * 255 + 0.5) | 0];
      }
    } else {
      const beta = scale.beta > 0 ? scale.beta : span * BETA_NOISELESS;
      const stepOverBeta = span / (65535 * beta);
      const invAsinhMax = 255 / Math.asinh(span / beta);
      for (let k = 0; k < 65536; k++) {
        const idx = (Math.asinh(k * stepOverBeta) * invAsinhMax + 0.5) | 0;
        VALUE_LUT_64K[k] = lut32[idx > 255 ? 255 : idx];
      }
    }
    const scale64k = 65535 / span;
    for (let i = 0; i < nPx; i++) {
      const v = data[i];
      if (v !== v || v === Infinity || v === -Infinity) {
        words[i] = maskedPixel(i, size);
      } else if (v <= vmin) {
        words[i] = lut0;
      } else if (v >= vmax) {
        words[i] = lut255;
      } else {
        words[i] = VALUE_LUT_64K[((v - vmin) * scale64k + 0.5) | 0];
      }
    }
    return img;
  }

  // High-dynamic-range (> 4096σ) exact per-pixel transfer with hoisted constants and Uint32 writes.
  if (scale.stretch === "sqrt") {
    const invSpan = 1 / span;
    for (let i = 0; i < nPx; i++) {
      const v = data[i];
      if (v !== v || v === Infinity || v === -Infinity) {
        words[i] = maskedPixel(i, size);
      } else if (v <= vmin) {
        words[i] = lut0;
      } else if (v >= vmax) {
        words[i] = lut255;
      } else {
        words[i] = lut32[(Math.sqrt((v - vmin) * invSpan) * 255 + 0.5) | 0];
      }
    }
    return img;
  }

  const beta = scale.beta > 0 ? scale.beta : span * BETA_NOISELESS;
  const invBeta = 1 / beta;
  const invAsinhMax = 255 / Math.asinh(span * invBeta);
  for (let i = 0; i < nPx; i++) {
    const v = data[i];
    if (v !== v || v === Infinity || v === -Infinity) {
      words[i] = maskedPixel(i, size);
    } else if (v <= vmin) {
      words[i] = lut0;
    } else if (v >= vmax) {
      words[i] = lut255;
    } else {
      const idx = (Math.asinh((v - vmin) * invBeta) * invAsinhMax + 0.5) | 0;
      words[i] = lut32[idx > 255 ? 255 : idx];
    }
  }
  return img;
}

/** Render an arbitrary square float image with a caller-provided transfer t(v). */
export function renderWithTransfer(
  data: Float32Array,
  size: number,
  transfer: (v: number) => number,
  cmap: ColormapId = "inferno",
  target?: ImageData,
): ImageData {
  const nPx = size * size;
  const img =
    target && target.width === size && target.height === size
      ? target
      : new ImageData(new Uint8ClampedArray(nPx * 4), size, size);
  const words = new Uint32Array(img.data.buffer, img.data.byteOffset, nPx);
  const lut32 = getColormapLut32(cmap);
  for (let i = 0; i < nPx; i++) {
    const v = data[i];
    if (v !== v || v === Infinity || v === -Infinity) {
      words[i] = maskedPixel(i, size);
    } else {
      words[i] = lut32[lutIndex(transfer(v))];
    }
  }
  return img;
}

/** Paint a vertical LUT gradient (t = 1 at the top) into a canvas. */
export function paintColorbar(
  canvas: HTMLCanvasElement,
  width: number,
  height: number,
  cmap: ColormapId = "inferno",
): void {
  const lut32 = getColormapLut32(cmap);
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(width * dpr));
  const h = Math.max(1, Math.round(height * dpr));
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const img = ctx.createImageData(w, h);
  const words = new Uint32Array(img.data.buffer, img.data.byteOffset, w * h);
  const denom = Math.max(1, h - 1);
  for (let y = 0; y < h; y++) {
    const color = lut32[lutIndex(1 - y / denom)];
    words.fill(color, y * w, (y + 1) * w);
  }
  ctx.putImageData(img, 0, 0);
}

/** Colour-bar midpoint value, snapped to exactly 0 only when zero lies inside the range, sits
 * visually at the midpoint (|t(0) − 0.5| < 1e-3) and the raw midpoint is within 1% of σ (float
 * round-off when σ = 0). Avoids labelling e.g. +964σ on a high-dynamic-range asinh bar as "0". */
export function snapMidpointToZero(scale: DisplayScale, sigma: number): number {
  const vMidRaw = unitToValue(0.5, scale);
  const span = scale.vmax - scale.vmin;
  if (!(scale.vmin < 0 && scale.vmax > 0 && span > 0)) return vMidRaw;
  const fluxTol = sigma > 0 ? Math.min(1e-2 * sigma, 1e-3 * span) : 1e-9 * span;
  return Math.abs(vMidRaw) <= fluxTol && Math.abs(valueToUnit(0, scale) - 0.5) < 1e-3 ? 0 : vMidRaw;
}
