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
  if (size < 2) return;
  const stride = 2 * size + 1;
  const edgeToVert = new Map<number, number>();
  const vx: number[] = [];
  const vy: number[] = [];
  const adj: number[][] = [];
  const segA: number[] = [];
  const segB: number[] = [];

  const getVert = (edgeId: number, x: number, y: number): number => {
    let v = edgeToVert.get(edgeId);
    if (v === undefined) {
      v = vx.length;
      edgeToVert.set(edgeId, v);
      vx.push(offsetX + (x + 0.5) * scale);
      vy.push(offsetY + (y + 0.5) * scale);
      adj.push([]);
    }
    return v;
  };

  const addSeg = (v0: number, v1: number) => {
    if (v0 === v1) return;
    const s = segA.length;
    segA.push(v0);
    segB.push(v1);
    adj[v0].push(s);
    adj[v1].push(s);
  };

  for (let y = 0; y < size - 1; y++) {
    for (let x = 0; x < size - 1; x++) {
      const i = y * size + x;
      const a = data[i] - level;
      const b = data[i + 1] - level;
      const c = data[i + size + 1] - level;
      const d = data[i + size] - level;
      const mask = Number(a >= 0) | (Number(b >= 0) << 1) | (Number(c >= 0) << 2) | (Number(d >= 0) << 3);
      if (mask === 0 || mask === 15 || !Number.isFinite(a + b + c + d)) continue;

      const crossings: number[] = [];
      if ((a >= 0) !== (b >= 0)) {
        crossings.push(getVert(y * stride + x, x + a / (a - b), y));
      }
      if ((b >= 0) !== (c >= 0)) {
        crossings.push(getVert(y * stride + size + (x + 1), x + 1, y + b / (b - c)));
      }
      if ((d >= 0) !== (c >= 0)) {
        crossings.push(getVert((y + 1) * stride + x, x + d / (d - c), y + 1));
      }
      if ((a >= 0) !== (d >= 0)) {
        crossings.push(getVert(y * stride + size + x, x, y + a / (a - d)));
      }

      if (crossings.length === 2) {
        addSeg(crossings[0], crossings[1]);
      } else if (a * c >= b * d) {
        // Use the bilinear saddle to choose the connection in an ambiguous cell.
        addSeg(crossings[0], crossings[1]);
        addSeg(crossings[2], crossings[3]);
      } else {
        addSeg(crossings[0], crossings[3]);
        addSeg(crossings[1], crossings[2]);
      }
    }
  }

  const nSegs = segA.length;
  if (nSegs === 0) return;

  const used = new Uint8Array(nSegs);
  const nextUnusedSeg = (v: number): number => {
    const list = adj[v];
    for (let i = 0; i < list.length; i++) {
      const s = list[i];
      if (!used[s]) return s;
    }
    return -1;
  };

  const walkFrom = (startVert: number, firstSeg: number) => {
    used[firstSeg] = 1;
    sink.moveTo(vx[startVert], vy[startVert]);
    let cur = segA[firstSeg] === startVert ? segB[firstSeg] : segA[firstSeg];
    sink.lineTo(vx[cur], vy[cur]);
    while (adj[cur].length === 2) {
      const nextSeg = nextUnusedSeg(cur);
      if (nextSeg === -1) break;
      used[nextSeg] = 1;
      cur = segA[nextSeg] === cur ? segB[nextSeg] : segA[nextSeg];
      sink.lineTo(vx[cur], vy[cur]);
    }
  };

  // Walk open chains first (degree != 2 endpoints), then closed loops.
  for (let v = 0; v < vx.length; v++) {
    if (adj[v].length !== 2) {
      let s = nextUnusedSeg(v);
      while (s !== -1) {
        walkFrom(v, s);
        s = nextUnusedSeg(v);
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
