// Adjacent cells interpolate the same crossing on their shared edge.
// Corner and edge order is clockwise from the top left.
export function traceContour(
  ctx: CanvasRenderingContext2D,
  data: Float32Array,
  size: number,
  scale: number,
  level: number,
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
        ctx.moveTo((x0 + 0.5) * scale, (y0 + 0.5) * scale);
        ctx.lineTo((x1 + 0.5) * scale, (y1 + 0.5) * scale);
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
