/* Marching-squares contour tracer.
 *
 * Alignment: sample (x, y) of a size×size image is the centre of display pixel
 * x, i.e. canvas coordinate ((x + 0.5)·scale, (y + 0.5)·scale) when the image
 * is drawn with drawImage(img, 0, 0, size·scale, size·scale) — exactly how the
 * Sky preview and PSF panels paint their float images. Crossings are linearly
 * interpolated along cell edges, so adjacent cells share identical vertices.
 * Corner and edge order is clockwise from the top left.
 */

export interface PathSink {
  moveTo(x: number, y: number): void;
  lineTo(x: number, y: number): void;
}

export function traceContour(
  sink: PathSink,
  data: Float32Array,
  size: number,
  scale: number,
  level: number,
  offsetX = 0,
  offsetY = 0,
) {
  for (let y = 0; y < size - 1; y++) {
    for (let x = 0; x < size - 1; x++) {
      const i = y * size + x;
      const a = data[i] - level;
      const b = data[i + 1] - level;
      const c = data[i + size + 1] - level;
      const d = data[i + size] - level;
      const mask = Number(a >= 0) | (Number(b >= 0) << 1) | (Number(c >= 0) << 2) | (Number(d >= 0) << 3);
      if (mask === 0 || mask === 15 || !Number.isFinite(a + b + c + d)) continue;

      const crossings: [number, number][] = [];
      if ((a >= 0) !== (b >= 0)) crossings.push([x + a / (a - b), y]);
      if ((b >= 0) !== (c >= 0)) crossings.push([x + 1, y + b / (b - c)]);
      if ((d >= 0) !== (c >= 0)) crossings.push([x + d / (d - c), y + 1]);
      if ((a >= 0) !== (d >= 0)) crossings.push([x, y + a / (a - d)]);

      const segment = (first: number, second: number) => {
        const [x0, y0] = crossings[first];
        const [x1, y1] = crossings[second];
        sink.moveTo(offsetX + (x0 + 0.5) * scale, offsetY + (y0 + 0.5) * scale);
        sink.lineTo(offsetX + (x1 + 0.5) * scale, offsetY + (y1 + 0.5) * scale);
      };
      if (crossings.length === 2) {
        segment(0, 1);
      } else if (a * c >= b * d) {
        // Use the bilinear saddle to choose the connection in an ambiguous cell.
        segment(0, 1);
        segment(2, 3);
      } else {
        segment(0, 3);
        segment(1, 2);
      }
    }
  }
}

/** Build a Path2D for one contour level. */
export function contourPath(
  data: Float32Array,
  size: number,
  scale: number,
  level: number,
  offsetX = 0,
  offsetY = 0,
): Path2D {
  const path = new Path2D();
  traceContour(path, data, size, scale, level, offsetX, offsetY);
  return path;
}

/** Stroke a path with a dark halo underneath so it stays legible on any colormap. */
export function strokeWithHalo(
  ctx: CanvasRenderingContext2D,
  path: Path2D,
  color: string,
  width = 1.2,
  dash: number[] = [],
) {
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.setLineDash(dash);
  ctx.strokeStyle = "rgba(0,0,0,0.6)";
  ctx.lineWidth = width + 1.6;
  ctx.stroke(path);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke(path);
  ctx.restore();
}
