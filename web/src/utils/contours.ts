/* Marching-squares contour tracer.
 *
 * Alignment: sample (x, y) of a size×size image is the centre of display pixel
 * x, i.e. canvas coordinate ((x + 0.5)·scale, (y + 0.5)·scale) when the image
 * is drawn with drawImage(img, 0, 0, size·scale, size·scale) — exactly how the
 * Sky preview and PSF panels paint their float images. Crossings are linearly
 * interpolated along cell edges, so adjacent cells share identical vertices and
 * integer grid-edge IDs, allowing zero-alloc polyline chaining across cells.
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
  if (size < 2) return;
  const stride = 2 * size + 1;
  const edgeToVert = new Map<number, number>();
  const vx: number[] = [];
  const vy: number[] = [];
  const adj0: number[] = [];
  const adj1: number[] = [];
  const segA: number[] = [];
  const segB: number[] = [];

  const getVert = (edgeId: number, x: number, y: number): number => {
    let v = edgeToVert.get(edgeId);
    if (v === undefined) {
      v = vx.length;
      edgeToVert.set(edgeId, v);
      vx.push(offsetX + (x + 0.5) * scale);
      vy.push(offsetY + (y + 0.5) * scale);
      adj0.push(-1);
      adj1.push(-1);
    }
    return v;
  };

  const addSeg = (v0: number, v1: number) => {
    if (v0 === v1) return;
    const s = segA.length;
    segA.push(v0);
    segB.push(v1);
    if (adj0[v0] === -1) adj0[v0] = s;
    else if (adj1[v0] === -1) adj1[v0] = s;
    if (adj0[v1] === -1) adj0[v1] = s;
    else if (adj1[v1] === -1) adj1[v1] = s;
  };

  for (let y = 0; y < size - 1; y++) {
    const row = y * size;
    const yStride = y * stride;
    for (let x = 0; x < size - 1; x++) {
      const i = row + x;
      const a = data[i] - level;
      const b = data[i + 1] - level;
      const c = data[i + size + 1] - level;
      const d = data[i + size] - level;
      const sum = a + b + c + d;
      if (sum !== sum || sum === Infinity || sum === -Infinity) continue;
      const mask =
        Number(a >= 0) |
        (Number(b >= 0) << 1) |
        (Number(c >= 0) << 2) |
        (Number(d >= 0) << 3);
      if (mask === 0 || mask === 15) continue;

      let c0 = 0;
      let c1 = 0;
      let c2 = 0;
      let c3 = 0;
      let nCross = 0;
      if ((a >= 0) !== (b >= 0)) {
        c0 = getVert(yStride + x, x + a / (a - b), y);
        nCross = 1;
      }
      if ((b >= 0) !== (c >= 0)) {
        const v = getVert(yStride + size + (x + 1), x + 1, y + b / (b - c));
        if (nCross === 0) c0 = v;
        else c1 = v;
        nCross++;
      }
      if ((d >= 0) !== (c >= 0)) {
        const v = getVert(yStride + stride + x, x + d / (d - c), y + 1);
        if (nCross === 0) c0 = v;
        else if (nCross === 1) c1 = v;
        else c2 = v;
        nCross++;
      }
      if ((a >= 0) !== (d >= 0)) {
        const v = getVert(yStride + size + x, x, y + a / (a - d));
        if (nCross === 1) c1 = v;
        else c3 = v;
        nCross++;
      }

      if (nCross === 2) {
        addSeg(c0, c1);
      } else if (nCross === 4) {
        if (a * c >= b * d) {
          // Use the bilinear saddle to choose the connection in an ambiguous cell.
          addSeg(c0, c1);
          addSeg(c2, c3);
        } else {
          addSeg(c0, c3);
          addSeg(c1, c2);
        }
      }
    }
  }

  const nSegs = segA.length;
  if (nSegs === 0) return;

  const used = new Uint8Array(nSegs);
  const walkFrom = (startVert: number, firstSeg: number) => {
    used[firstSeg] = 1;
    sink.moveTo(vx[startVert], vy[startVert]);
    let cur = segA[firstSeg] === startVert ? segB[firstSeg] : segA[firstSeg];
    sink.lineTo(vx[cur], vy[cur]);
    while (adj1[cur] !== -1) {
      const s0 = adj0[cur];
      const s1 = adj1[cur];
      const nextSeg = !used[s0] ? s0 : !used[s1] ? s1 : -1;
      if (nextSeg === -1) break;
      used[nextSeg] = 1;
      cur = segA[nextSeg] === cur ? segB[nextSeg] : segA[nextSeg];
      sink.lineTo(vx[cur], vy[cur]);
    }
  };

  // Walk open chains first (degree 1 endpoints where adj1[v] === -1), then closed loops.
  for (let v = 0; v < vx.length; v++) {
    if (adj1[v] === -1) {
      const s = adj0[v];
      if (s !== -1 && !used[s]) {
        walkFrom(v, s);
      }
    }
  }
  for (let s = 0; s < nSegs; s++) {
    if (!used[s]) {
      walkFrom(segA[s], s);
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

/** True for dark "#rrggbb" colours (they get a light halo instead of a dark one). */
export function isDarkColor(color: string): boolean {
  const m = /^#([0-9a-f]{6})$/i.exec(color);
  if (!m) return false;
  const n = parseInt(m[1], 16);
  const lum = (0.2126 * ((n >> 16) & 255) + 0.7152 * ((n >> 8) & 255) + 0.0722 * (n & 255)) / 255;
  return lum < 0.35;
}

/** Stroke a path with a contrasting halo underneath so it stays legible on any colormap.
 * Pass `pathScale` when `ctx` has an active uniform scale transform so stroke width
 * and dashes stay constant in screen CSS pixels. */
export function strokeWithHalo(
  ctx: CanvasRenderingContext2D,
  path: Path2D,
  color: string,
  width = 1.2,
  dash: number[] = [],
  pathScale = 1,
) {
  const inv = pathScale > 0 && pathScale !== 1 ? 1 / pathScale : 1;
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.setLineDash(inv === 1 || dash.length === 0 ? dash : dash.map((d) => d * inv));
  ctx.strokeStyle = isDarkColor(color) ? "rgba(255,255,255,0.55)" : "rgba(0,0,0,0.6)";
  ctx.lineWidth = (width + 1.6) * inv;
  ctx.stroke(path);
  ctx.strokeStyle = color;
  ctx.lineWidth = width * inv;
  ctx.stroke(path);
  ctx.restore();
}
