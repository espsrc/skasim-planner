import { useEffect, useRef, useState } from "react";
import type { PsfResponse, TelescopeInfo, UvResponse } from "../../api/client";
import { downloadCanvasPng } from "../../utils/canvasExport";
import { renderFloat32ToImageData } from "../../utils/colormaps";
import { fmtAngleArcsec } from "../../utils/format";

interface Props {
  telescope: TelescopeInfo | null;
  psf: PsfResponse | null;
  uv: UvResponse | null;
  robust: number;
  exact: boolean;
  onRobustChange: (r: number) => void;
  onExactChange: (exact: boolean) => void;
}

export function ArrayPsfTab({
  telescope,
  psf,
  uv,
  robust,
  exact,
  onRobustChange,
  onExactChange,
}: Props) {
  const [coreOnly, setCoreOnly] = useState(true);
  const arrCanvas = useRef<HTMLCanvasElement>(null);
  const uvCanvas = useRef<HTMLCanvasElement>(null);
  const psfCanvas = useRef<HTMLCanvasElement>(null);
  const cutsCanvas = useRef<HTMLCanvasElement>(null);

  // 1. Station layout
  useEffect(() => {
    const c = arrCanvas.current;
    if (!c || !telescope) return;
    const W = 380;
    const H = 260;
    const dpr = window.devicePixelRatio || 1;
    c.width = W * dpr;
    c.height = H * dpr;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0e1320";
    ctx.fillRect(0, 0, W, H);

    const e = telescope.e;
    const n = telescope.n;
    const radii = e.map((ev, i) => Math.hypot(ev, n[i]));
    const sorted = [...radii].sort((a, b) => a - b);
    const maxR = coreOnly
      ? Math.max(500, sorted[Math.floor(sorted.length * 0.72)] * 1.25)
      : Math.max(...radii, 100) * 1.08;
    const scale = (Math.min(W, H) * 0.44) / maxR;

    // Reference circle
    ctx.strokeStyle = "rgba(152,164,188,0.22)";
    ctx.beginPath();
    ctx.arc(W / 2, H / 2, maxR * 0.8 * scale, 0, Math.PI * 2);
    ctx.stroke();

    const types = telescope.station_types;
    for (let i = 0; i < e.length; i++) {
      const px = W / 2 + e[i] * scale;
      const py = H / 2 - n[i] * scale;
      if (px < 0 || px > W || py < 0 || py > H) continue;
      ctx.fillStyle = types?.[i] === "M" ? "#f472b6" : "#38bdf8";
      ctx.beginPath();
      ctx.arc(px, py, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = "#e7ecf5";
    ctx.font = "11px monospace";
    ctx.fillText(`±${(maxR / 1000).toFixed(2)} km · ${telescope.n_stations} stations`, 10, H - 10);
  }, [telescope, coreOnly]);

  // 2. uv coverage scatter
  useEffect(() => {
    const c = uvCanvas.current;
    if (!c || !uv) return;
    const W = 380;
    const H = 260;
    const dpr = window.devicePixelRatio || 1;
    c.width = W * dpr;
    c.height = H * dpr;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0e1320";
    ctx.fillRect(0, 0, W, H);

    const lim = Math.max(uv.umax_lambda, 1) * 1.08;
    const scale = (Math.min(W, H) * 0.44) / lim;
    ctx.strokeStyle = "rgba(152,164,188,0.18)";
    ctx.beginPath();
    ctx.moveTo(W / 2, 10);
    ctx.lineTo(W / 2, H - 10);
    ctx.moveTo(10, H / 2);
    ctx.lineTo(W - 10, H / 2);
    ctx.stroke();

    ctx.fillStyle = "rgba(91,124,250,0.45)";
    for (let i = 0; i < uv.u.length; i++) {
      const dx = uv.u[i] * scale;
      const dy = uv.v[i] * scale;
      ctx.fillRect(W / 2 + dx, H / 2 - dy, 1.3, 1.3);
      ctx.fillRect(W / 2 - dx, H / 2 + dy, 1.3, 1.3);
    }
    ctx.fillStyle = "#e7ecf5";
    ctx.font = "11px monospace";
    ctx.fillText(`±${(lim / 1000).toFixed(1)} kλ (${uv.n_returned.toLocaleString()} pts)`, 10, H - 10);
  }, [uv]);

  // 3. PSF 2D image + fitted ellipse
  useEffect(() => {
    const c = psfCanvas.current;
    if (!c || !psf) return;
    const W = 380;
    const H = 260;
    const dpr = window.devicePixelRatio || 1;
    c.width = W * dpr;
    c.height = H * dpr;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, W, H);

    const bin = atob(psf.image_b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const data = new Float32Array(bytes.buffer);
    const off = document.createElement("canvas");
    off.width = psf.size;
    off.height = psf.size;
    const octx = off.getContext("2d");
    if (!octx) return;
    octx.putImageData(renderFloat32ToImageData(data, psf.size, -0.1, 1.0, "asinh"), 0, 0);

    const side = Math.min(W, H) - 16;
    const x0 = (W - side) / 2;
    const y0 = (H - side) / 2;
    ctx.drawImage(off, x0, y0, side, side);

    // Draw FWHM ellipse
    const pxPerArcsec = side / (psf.size * psf.cell_arcsec);
    ctx.save();
    const peakOffset = (Math.floor(psf.size / 2) + 0.5) * side / psf.size;
    ctx.translate(x0 + peakOffset, y0 + peakOffset);
    ctx.rotate((-psf.pa_deg * Math.PI) / 180);
    ctx.strokeStyle = "#4ade80";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.ellipse(
      0,
      0,
      (psf.min_arcsec / 2) * pxPerArcsec,
      (psf.maj_arcsec / 2) * pxPerArcsec,
      0,
      0,
      Math.PI * 2,
    );
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#fff";
    ctx.font = "11px monospace";
    ctx.fillText(
      `${fmtAngleArcsec(psf.maj_arcsec)} × ${fmtAngleArcsec(psf.min_arcsec)} PA ${psf.pa_deg.toFixed(1)}°`,
      10,
      H - 8,
    );
  }, [psf]);

  // 4. Main-lobe cuts & weight vs |uv| histogram
  useEffect(() => {
    const c = cutsCanvas.current;
    if (!c || !psf) return;
    const W = 380;
    const H = 260;
    const dpr = window.devicePixelRatio || 1;
    c.width = W * dpr;
    c.height = H * dpr;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0e1320";
    ctx.fillRect(0, 0, W, H);

    // Top half: PSF major & minor cuts
    const padL = 36;
    const padR = 14;
    const plotW = W - padL - padR;
    const yTop = 14;
    const yMid = 122;
    const maxR = Math.max(...psf.cut_maj.map((p) => p[0]), 1e-6);
    const mapY = (v: number) => yMid - ((v + 0.2) / 1.25) * (yMid - yTop);

    ctx.strokeStyle = "rgba(152,164,188,0.2)";
    ctx.strokeRect(padL, yTop, plotW, yMid - yTop);
    const halfY = mapY(0.5);
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, halfY);
    ctx.lineTo(padL + plotW, halfY);
    ctx.stroke();
    ctx.setLineDash([]);

    const drawCut = (pts: Array<[number, number]>, color: string) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      pts.forEach(([r, val], idx) => {
        const x = padL + (r / maxR) * plotW;
        const y = mapY(val);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };
    drawCut(psf.cut_maj, "#38bdf8");
    drawCut(psf.cut_min, "#f472b6");
    ctx.fillStyle = "#e7ecf5";
    ctx.font = "10px sans-serif";
    ctx.fillText("PSF cuts (major cyan, minor pink)", padL + 4, yTop + 12);

    const hTop = 151;
    const hBot = H - 31;
    const natural = psf.natural_weight_histogram ?? [];
    const imaging = psf.weight_histogram;
    const weightFraction = (bins: number[]) => {
      const total = bins.reduce((sum, weight) => sum + weight, 0);
      return bins.map((weight) => total > 0 ? weight / total : 0);
    };
    const naturalFraction = weightFraction(natural);
    const imagingFraction = weightFraction(imaging);
    const maxH = Math.max(...naturalFraction, ...imagingFraction, 1e-12);
    const bw = plotW / Math.max(1, imaging.length);
    const drawBars = (bins: number[], color: string, width: number) => {
      ctx.fillStyle = color;
      bins.forEach((v, i) => {
        const bh = v / maxH * (hBot - hTop);
        ctx.fillRect(padL + (i + 0.5) * bw - width / 2, hBot - bh, width, bh);
      });
    };
    drawBars(naturalFraction, "rgba(152,164,188,0.42)", bw);
    drawBars(imagingFraction, "rgba(116,142,255,0.9)", bw * 0.65);
    ctx.strokeStyle = "rgba(152,164,188,0.35)";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, hTop, plotW, hBot - hTop);
    ctx.fillStyle = "#a9b8ff";
    ctx.fillText("■ Imaging", padL, hTop - 5);
    if (natural.length) {
      ctx.fillStyle = "#98a4bc";
      ctx.fillText("■ Natural", padL + 65, hTop - 5);
    }
    ctx.fillStyle = "#98a4bc";
    ctx.textAlign = "right";
    ctx.fillText("Fraction of total weight", padL + plotW, hTop - 5);
    const lo = psf.uv_edges[0] / 1000;
    const hi = psf.uv_edges[psf.uv_edges.length - 1] / 1000;
    if (lo > 0 && hi > lo) {
      const logLo = Math.log10(lo);
      const logHi = Math.log10(hi);
      ctx.textAlign = "center";
      for (let power = Math.ceil(logLo); power <= logHi; power++) {
        const x = padL + (power - logLo) / (logHi - logLo) * plotW;
        ctx.beginPath();
        ctx.moveTo(x, hBot);
        ctx.lineTo(x, hBot + 4);
        ctx.stroke();
        ctx.fillText(String(Number((10 ** power).toPrecision(2))), x, hBot + 15);
      }
      ctx.fillText("Baseline length |uv| (kλ, log scale)", padL + plotW / 2, H - 4);
    }
  }, [psf]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <div className="toolbar" style={{ justifyContent: "space-between" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
            Briggs robust: <strong className="mono">{robust.toFixed(1)}</strong>
            <input
              type="range"
              min={-2}
              max={2}
              step={0.1}
              value={robust}
              onChange={(e) => onRobustChange(Number(e.target.value))}
            />
          </label>
          <label style={{ display: "flex", alignItems: "center", gap: 5 }}>
            <input
              type="checkbox"
              checked={exact}
              onChange={(e) => onExactChange(e.target.checked)}
            />
            Exact (all dumps)
          </label>
        </div>
        <div className="seg">
          <button className={coreOnly ? "active" : ""} onClick={() => setCoreOnly(true)}>
            Core
          </button>
          <button className={!coreOnly ? "active" : ""} onClick={() => setCoreOnly(false)}>
            Full array
          </button>
        </div>
      </div>

      <div className="plot-grid-2">
        <div className="plot-card">
          <div className="plot-card-head">
            <span>Station layout</span>
            <button className="btn btn-sm" onClick={() => downloadCanvasPng(arrCanvas.current, "skasim-array.png")}>
              PNG
            </button>
          </div>
          <canvas ref={arrCanvas} style={{ width: "100%", height: "auto", borderRadius: 4 }} />
        </div>

        <div className="plot-card">
          <div className="plot-card-head">
            <span>uv coverage</span>
            <button className="btn btn-sm" onClick={() => downloadCanvasPng(uvCanvas.current, "skasim-uv.png")}>
              PNG
            </button>
          </div>
          <canvas ref={uvCanvas} style={{ width: "100%", height: "auto", borderRadius: 4 }} />
        </div>

        <div className="plot-card">
          <div className="plot-card-head">
            <span>Synthesised PSF</span>
            <button className="btn btn-sm" onClick={() => downloadCanvasPng(psfCanvas.current, "skasim-psf.png")}>
              PNG
            </button>
          </div>
          <canvas ref={psfCanvas} style={{ width: "100%", height: "auto", borderRadius: 4 }} />
        </div>

        <div className="plot-card">
          <div className="plot-card-head">
            <span>Main-lobe cuts &amp; uv weights</span>
            <button className="btn btn-sm" onClick={() => downloadCanvasPng(cutsCanvas.current, "skasim-psf-cuts.png")}>
              PNG
            </button>
          </div>
          <canvas ref={cutsCanvas} style={{ width: "100%", height: "auto", borderRadius: 4 }} />
        </div>
      </div>
    </div>
  );
}
