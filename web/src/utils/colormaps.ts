/* Perceptual inferno-like LUT and stretch functions for client-side float32 rendering. */

export type StretchMode = "asinh" | "sqrt" | "linear";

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

export function mapValueToUnit(
  value: number,
  vmin: number,
  vmax: number,
  stretch: StretchMode,
): number {
  if (!Number.isFinite(value)) return 0;
  const span = Math.max(vmax - vmin, 1e-30);
  const t = Math.max(0, Math.min(1, (value - vmin) / span));
  if (stretch === "linear") return t;
  if (stretch === "sqrt") return Math.sqrt(t);
  // asinh stretch: brings out faint emission & noise cleanly without crushing peaks.
  const k = 10.0;
  return Math.asinh(k * t) / Math.asinh(k);
}

export function renderFloat32ToImageData(
  data: Float32Array,
  size: number,
  vmin: number,
  vmax: number,
  stretch: StretchMode,
): ImageData {
  const out = new Uint8ClampedArray(size * size * 4);
  for (let y = 0; y < size; y++) {
    // Flip vertically so north (high y index in numpy) draws at top of canvas.
    const srcRow = (size - 1 - y) * size;
    const dstRow = y * size;
    for (let x = 0; x < size; x++) {
      const idx = Math.min(
        255,
        Math.max(0, Math.round(mapValueToUnit(data[srcRow + x], vmin, vmax, stretch) * 255)),
      );
      const p = (dstRow + x) * 4;
      out[p] = INFERNO_LUT[idx * 3];
      out[p + 1] = INFERNO_LUT[idx * 3 + 1];
      out[p + 2] = INFERNO_LUT[idx * 3 + 2];
      out[p + 3] = 255;
    }
  }
  return new ImageData(out, size, size);
}
