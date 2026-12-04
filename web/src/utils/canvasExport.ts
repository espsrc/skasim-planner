/* Helpers to download canvases (single or stacked layers) as PNG and text/JSON payloads as files. */

export function downloadCanvasPng(
  canvas: HTMLCanvasElement | null | ReadonlyArray<HTMLCanvasElement | null | undefined>,
  filename: string,
): void {
  const layers = (Array.isArray(canvas) ? canvas : [canvas]).filter(
    (c): c is HTMLCanvasElement => c != null && c.width > 0 && c.height > 0,
  );
  if (!layers.length) return;
  let target: HTMLCanvasElement;
  if (layers.length === 1) {
    target = layers[0];
  } else {
    const w = layers[0].width;
    const h = layers[0].height;
    target = document.createElement("canvas");
    target.width = w;
    target.height = h;
    const ctx = target.getContext("2d");
    if (!ctx) return;
    for (const layer of layers) {
      ctx.drawImage(layer, 0, 0, w, h);
    }
  }
  const url = target.toDataURL("image/png");
  const a = document.createElement("a");
  a.href = url;
  a.download = filename.endsWith(".png") ? filename : `${filename}.png`;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

export function downloadTextFile(content: string, filename: string, mime = "text/plain"): void {
  downloadBlob(new Blob([content], { type: mime }), filename);
}

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
