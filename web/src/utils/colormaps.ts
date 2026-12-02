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

export interface DisplayScale {
  vmin: number;
  vmax: number;
  /** asinh softening in the same physical unit as vmin/vmax (Jy/beam). */
  beta: number;
  stretch: StretchMode;
}

const STOPS: Array<[number, number, number, number]> = [
  [0.0, 0, 0, 4],
  [0.14, 27, 12, 66],
  [0.28, 74, 12, 107],
  [0.42, 120, 28, 109],
  [0.56, 165, 44, 96],
  [0.7, 207, 68, 70],
  [0.82, 237, 105, 37],
  [0.92, 251, 155, 6],
  [1.0, 252, 255, 164],
];

export const INFERNO_LUT: Uint8Array = (() => {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s = 0;
    while (s < STOPS.length - 2 && t > STOPS[s + 1][0]) s++;
    const a = STOPS[s];
    const b = STOPS[s + 1];
    const f = (t - a[0]) / Math.max(b[0] - a[0], 1e-9);
    lut[i * 3] = Math.round(a[1] + (b[1] - a[1]) * f);
    lut[i * 3 + 1] = Math.round(a[2] + (b[2] - a[2]) * f);
    lut[i * 3 + 2] = Math.round(a[3] + (b[3] - a[3]) * f);
  }
  return lut;
})();

/** Fraction of the display span below which a bright field starts to dominate β.
 * At ≳ 1000:1 dynamic range per 3σ, β grows with the span so extremely bright
 * fields keep some contrast in the cores; below that β = 3σ exactly. */
const BETA_SPAN_FLOOR = 1 / 3000;
/** Fallback softening (fraction of span) for noiseless images (σ = 0). */
const BETA_NOISELESS = 1 / 300;

/** Noise-anchored asinh softening β (physical units). */
export function noiseAnchoredBeta(vmin: number, vmax: number, sigma: number): number {
  const span = Math.max(vmax - vmin, 1e-30);
  if (!(sigma > 0) || !Number.isFinite(sigma)) return span * BETA_NOISELESS;
  return Math.max(3 * sigma, span * BETA_SPAN_FLOOR);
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

export function renderFloat32ToImageData(data: Float32Array, size: number, scale: DisplayScale): ImageData {
  // Exact per-pixel transfer (a value-space LUT would quantise the linear
  // noise-anchored region near vmin); cheap enough for ≤ 512² previews.
  const out = new Uint8ClampedArray(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    const idx = lutIndex(valueToUnit(data[i], scale)) * 3;
    const p = i * 4;
    out[p] = INFERNO_LUT[idx];
    out[p + 1] = INFERNO_LUT[idx + 1];
    out[p + 2] = INFERNO_LUT[idx + 2];
    out[p + 3] = 255;
  }
  return new ImageData(out, size, size);
}

/** Render an arbitrary square float image with a caller-provided transfer t(v). */
export function renderWithTransfer(
  data: Float32Array,
  size: number,
  transfer: (v: number) => number,
): ImageData {
  const out = new Uint8ClampedArray(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    const v = data[i];
    const idx = lutIndex(Number.isFinite(v) ? transfer(v) : 0) * 3;
    const p = i * 4;
    out[p] = INFERNO_LUT[idx];
    out[p + 1] = INFERNO_LUT[idx + 1];
    out[p + 2] = INFERNO_LUT[idx + 2];
    out[p + 3] = 255;
  }
  return new ImageData(out, size, size);
}

/** Paint a vertical LUT gradient (t = 1 at the top) into a canvas. */
export function paintColorbar(canvas: HTMLCanvasElement, width: number, height: number): void {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(width * dpr));
  const h = Math.max(1, Math.round(height * dpr));
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const img = ctx.createImageData(w, h);
  for (let y = 0; y < h; y++) {
    const idx = lutIndex(1 - y / Math.max(1, h - 1)) * 3;
    for (let x = 0; x < w; x++) {
      const p = (y * w + x) * 4;
      img.data[p] = INFERNO_LUT[idx];
      img.data[p + 1] = INFERNO_LUT[idx + 1];
      img.data[p + 2] = INFERNO_LUT[idx + 2];
      img.data[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}
