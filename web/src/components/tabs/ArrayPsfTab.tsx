import { useEffect, useMemo, useRef, useState } from "react";
import type { EstimateResponse, PsfResponse, TelescopeInfo, UvResponse } from "../../api/client";
import { downloadCanvasPng } from "../../utils/canvasExport";
import { INFERNO_LUT, lutIndex, renderWithTransfer } from "../../utils/colormaps";
import { contourPath, strokeWithHalo } from "../../utils/contours";
import { fmtAngleArcsec } from "../../utils/format";
import {
  crisp,
  drawFrame,
  drawLegend,
  drawTitle,
  drawXAxis,
  drawYAxis,
  fmtTick,
  font,
  line,
  niceStep,
  niceTicks,
  plotTheme,
  setupCanvas,
  useElementWidth,
  type Box,
  type PlotTheme,
  type Theme,
  type Tick,
} from "../../utils/plot";

type PsfScale = "asinh" | "db" | "linear";

interface Props {
  telescope: TelescopeInfo | null;
  psf: PsfResponse | null;
  uv: UvResponse | null;
  estimate: EstimateResponse | null;
  robust: number;
  exact: boolean;
  theme: Theme;
  onRobustChange: (r: number) => void;
  onExactChange: (exact: boolean) => void;
}

const C_M_S = 299792458;

/** PSF display transfer functions and their colour-bar ticks. */
const PSF_SCALES: Record<PsfScale, { label: string; t: (v: number) => number; ticks: Array<{ v: number; label: string }> }> = {
  // Sidelobe-enhanced stretch from the v2.1 PoC
  asinh: {
    label: "asinh",
    t: (v) => Math.min(1, Math.max(0, Math.asinh(Math.max(v + 0.05, 0) * 30) / Math.asinh(31.5))),
    ticks: [
      { v: 1, label: "1.0" },
      { v: 0.5, label: "0.5" },
      { v: 0.1, label: "0.1" },
      { v: 0, label: "0" },
    ],
  },
  db: {
    label: "dB",
    t: (v) => Math.min(1, Math.max(0, (10 * Math.log10(Math.max(Math.abs(v), 1e-6)) + 30) / 30)),
    ticks: [
      { v: 1, label: "0 dB" },
      { v: 0.1, label: "−10 dB" },
      { v: 0.01, label: "−20 dB" },
      { v: 0.001, label: "−30 dB" },
    ],
  },
  linear: {
    label: "linear",
    t: (v) => Math.min(1, Math.max(0, (v + 0.1) / 1.1)),
    ticks: [
      { v: 1, label: "1.0" },
      { v: 0.5, label: "0.5" },
      { v: 0.1, label: "0.1" },
      { v: 0, label: "0" },
    ],
  },
};

function decodePsf(psf: PsfResponse): Float32Array {
  const bin = atob(psf.image_b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

/** Square data box centred horizontally in a canvas of width W. */
function squareBox(W: number, H: number, m: { l: number; r: number; t: number; b: number }): Box {
  const side = Math.max(60, Math.min(W - m.l - m.r, H - m.t - m.b));
  const x = m.l + Math.max(0, (W - m.l - m.r - side) / 2);
  return { x, y: m.t, w: side, h: side };
}

function linearTicks(lo: number, hi: number, toPos: (v: number) => number, n = 5): Tick[] {
  const step = niceStep(hi - lo, n);
  return niceTicks(lo, hi, n).map((v) => ({ pos: toPos(v), label: fmtTick(v, step) }));
}

export function ArrayPsfTab({
  telescope,
  psf,
  uv,
  estimate,
  robust,
  exact,
  theme,
  onRobustChange,
  onExactChange,
}: Props) {
  const [coreOnly, setCoreOnly] = useState(true);
  const [psfScale, setPsfScale] = useState<PsfScale>("db");
  const arrCanvas = useRef<HTMLCanvasElement>(null);
  const uvCanvas = useRef<HTMLCanvasElement>(null);
  const psfCanvas = useRef<HTMLCanvasElement>(null);
  const cutsCanvas = useRef<HTMLCanvasElement>(null);
  const arrWrap = useRef<HTMLDivElement>(null);
  const uvWrap = useRef<HTMLDivElement>(null);
  const psfWrap = useRef<HTMLDivElement>(null);
  const cutsWrap = useRef<HTMLDivElement>(null);
  const arrW = useElementWidth(arrWrap, 420);
  const uvW = useElementWidth(uvWrap, 420);
  const psfW = useElementWidth(psfWrap, 420);
  const cutsW = useElementWidth(cutsWrap, 420);
  const th: PlotTheme = plotTheme(theme);

  const freqMhz = estimate?.grid.mean_freq_mhz ?? (uv?.subband_freqs_mhz.length
    ? uv.subband_freqs_mhz.reduce((a, b) => a + b, 0) / uv.subband_freqs_mhz.length
    : 0);
  const psfData = useMemo(() => (psf ? decodePsf(psf) : null), [psf]);
  const nStations = telescope?.n_stations ?? 0;
  const nBaselines = (nStations * (nStations - 1)) / 2;
  const ha = estimate?.track.ha_hours ?? [];
  const haRange = ha.length ? [Math.min(...ha), Math.max(...ha)] : null;
  const noisePenalty = estimate?.kpis.weighting_factor.value;

  // 1. Station layout — true 1:1 aspect ratio
  useEffect(() => {
    const c = arrCanvas.current;
    if (!c || !telescope) return;
    const W = arrW;
    const H = Math.round(W * 0.98);
    const ctx = setupCanvas(c, W, H, th.bg);
    if (!ctx) return;
    const box = squareBox(W, H, { l: 60, r: 14, t: 12, b: 46 });

    const { e, n } = telescope;
    const radii = e.map((ev, i) => Math.hypot(ev, n[i]));
    const sorted = [...radii].sort((a, b) => a - b);
    const rawR = coreOnly
      ? Math.max(400, (sorted[Math.floor(sorted.length * 0.6)] ?? 400) * 1.3)
      : Math.max(...radii, 100) * 1.06;
    const rStepAxis = niceStep(rawR, 4);
    const R = Math.ceil(rawR / rStepAxis) * rStepAxis;
    const Rk = R / 1000;
    const scale = box.w / (2 * R);
    const cx = box.x + box.w / 2;
    const cy = box.y + box.h / 2;

    drawXAxis(ctx, box, linearTicks(-Rk, Rk, (v) => cx + v * 1000 * scale), th, { title: "ΔE (km)" });
    drawYAxis(ctx, box, linearTicks(-Rk, Rk, (v) => cy - v * 1000 * scale), th, { title: "ΔN (km)" });

    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x, box.y, box.w, box.h);
    ctx.clip();
    // concentric radius circles
    const rStep = niceStep(R, 3);
    ctx.strokeStyle = th.muted;
    ctx.globalAlpha = 0.45;
    ctx.setLineDash([2, 3]);
    ctx.lineWidth = 1;
    ctx.font = font(9.5);
    ctx.fillStyle = th.muted;
    for (let r = rStep; r < R * 1.42; r += rStep) {
      ctx.beginPath();
      ctx.arc(cx, cy, r * scale, 0, Math.PI * 2);
      ctx.stroke();
      const lx = cx + r * scale * Math.SQRT1_2 + 2;
      const ly = cy - r * scale * Math.SQRT1_2 - 2;
      if (lx < box.x + box.w - 30 && ly > box.y + 10) {
        ctx.globalAlpha = 0.9;
        ctx.textAlign = "left";
        ctx.fillText(r >= 1000 ? `${fmtTick(r / 1000, rStep / 1000)} km` : `${Math.round(r)} m`, lx, ly);
        ctx.globalAlpha = 0.45;
      }
    }
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;

    const types = telescope.station_types;
    const rDot = Math.max(1.8, Math.min(4.5, (telescope.dish_diameter_m / 2) * scale));
    let outside = 0;
    for (let i = 0; i < e.length; i++) {
      const px = cx + e[i] * scale;
      const py = cy - n[i] * scale;
      if (px < box.x - 3 || px > box.x + box.w + 3 || py < box.y - 3 || py > box.y + box.h + 3) {
        outside++;
        continue;
      }
      ctx.fillStyle = types?.[i] === "M" ? th.secondary : th.primary;
      ctx.beginPath();
      ctx.arc(px, py, rDot, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
    drawFrame(ctx, box, th);

    const nMK = types ? [...types].filter((t) => t === "M").length : 0;
    const unit = telescope.instrument === "MID" ? "dishes" : "stations";
    drawLegend(
      ctx,
      box,
      nMK
        ? [
            { label: `SKA ${unit} (${telescope.n_stations - nMK})`, color: th.primary, kind: "marker" },
            { label: `MeerKAT (${nMK})`, color: th.secondary, kind: "marker" },
          ]
        : [{ label: `${telescope.label} ${unit} (${telescope.n_stations})`, color: th.primary, kind: "marker" }],
      th,
      "tr",
    );
    if (outside > 0) {
      ctx.fillStyle = th.muted;
      ctx.font = font(10);
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      ctx.fillText(`${outside} outside view`, box.x + 6, box.y + box.h - 5);
    }
  }, [telescope, coreOnly, arrW, th]);

  // 2. uv coverage — true 1:1 aspect ratio
  useEffect(() => {
    const c = uvCanvas.current;
    if (!c || !uv) return;
    const W = uvW;
    const H = Math.round(W * 0.98);
    const ctx = setupCanvas(c, W, H, th.bg);
    if (!ctx) return;
    const box = squareBox(W, H, { l: 60, r: 14, t: 12, b: 46 });
    const limK = (Math.max(uv.umax_lambda, 1) * 1.06) / 1000;
    const scale = box.w / (2 * limK * 1000);
    const cx = box.x + box.w / 2;
    const cy = box.y + box.h / 2;
    drawXAxis(ctx, box, linearTicks(-limK, limK, (v) => cx + v * 1000 * scale), th, { title: "u (kλ)" });
    drawYAxis(ctx, box, linearTicks(-limK, limK, (v) => cy - v * 1000 * scale), th, { title: "v (kλ)" });

    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x, box.y, box.w, box.h);
    ctx.clip();
    const nPts = uv.u.length;
    const alpha = Math.max(0.08, Math.min(0.55, 2500 / Math.max(1, nPts)));
    ctx.fillStyle = theme === "dark" ? `rgba(147,180,255,${alpha})` : `rgba(27,36,81,${alpha})`;
    const sz = nPts > 60000 ? 1 : 1.4;
    for (let i = 0; i < nPts; i++) {
      const dx = uv.u[i] * scale;
      const dy = uv.v[i] * scale;
      ctx.fillRect(cx + dx - sz / 2, cy - dy - sz / 2, sz, sz);
      ctx.fillRect(cx - dx - sz / 2, cy + dy - sz / 2, sz, sz);
    }
    // B_max / λ reference circle
    if (telescope && freqMhz > 0) {
      const rLam = telescope.bmax_m / (C_M_S / (freqMhz * 1e6));
      ctx.strokeStyle = th.red;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.arc(cx, cy, rLam * scale, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.restore();
    drawFrame(ctx, box, th);
    drawLegend(
      ctx,
      box,
      [
        { label: "uv samples (± conjugates)", color: th.primary, kind: "marker" },
        ...(telescope && freqMhz > 0 ? [{ label: `B_max/λ = ${(telescope.bmax_m / (C_M_S / (freqMhz * 1e6)) / 1000).toPrecision(3)} kλ`, color: th.red, kind: "dash" as const }] : []),
      ],
      th,
      "tr",
    );
  }, [uv, uvW, th, theme, telescope, freqMhz]);

  // 3. Synthesised PSF with colour bar, 50% contour and fitted FWHM ellipse
  useEffect(() => {
    const c = psfCanvas.current;
    if (!c || !psf || !psfData) return;
    const W = psfW;
    const H = Math.round(W * 0.98);
    const ctx = setupCanvas(c, W, H, th.bg);
    if (!ctx) return;
    const box = squareBox(W, H, { l: 60, r: 84, t: 12, b: 46 });
    const N = psf.size;
    const pxScale = box.w / N;
    const c0 = Math.floor(N / 2); // peak sample (fftshift convention)
    const px0 = box.x + (c0 + 0.5) * pxScale;
    const py0 = box.y + (c0 + 0.5) * pxScale;
    const arcsecToPx = pxScale / psf.cell_arcsec;
    const sc = PSF_SCALES[psfScale];

    const off = document.createElement("canvas");
    off.width = N;
    off.height = N;
    const octx = off.getContext("2d");
    if (!octx) return;
    octx.putImageData(renderWithTransfer(psfData, N, sc.t), 0, 0);
    ctx.fillStyle = "#000";
    ctx.fillRect(box.x, box.y, box.w, box.h);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, box.x, box.y, box.w, box.h);

    // axes: ΔRA increases to the left (East left), ΔDec up — centred on the peak
    const halfLeft = (px0 - box.x) / arcsecToPx;
    const halfRight = (box.x + box.w - px0) / arcsecToPx;
    const xTicks = linearTicks(-halfRight, halfLeft, (a) => px0 - a * arcsecToPx, 5);
    const yTicks = linearTicks(-(box.y + box.h - py0) / arcsecToPx, (py0 - box.y) / arcsecToPx, (d) => py0 - d * arcsecToPx, 5);
    drawXAxis(ctx, box, xTicks, th, { grid: false, title: "ΔRA (″)  ← East" });
    drawYAxis(ctx, box, yTicks, th, { grid: false, title: "ΔDec (″)" });

    // 50% contour (white, dashed) + fitted FWHM ellipse (green)
    const half = contourPath(psfData, N, pxScale, 0.5, box.x, box.y);
    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x, box.y, box.w, box.h);
    ctx.clip();
    strokeWithHalo(ctx, half, "#ffffff", 1.1, [3, 2]);
    ctx.translate(px0, py0);
    ctx.rotate((-psf.pa_deg * Math.PI) / 180);
    ctx.strokeStyle = "rgba(0,0,0,0.6)";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.ellipse(0, 0, (psf.min_arcsec / 2) * arcsecToPx, (psf.maj_arcsec / 2) * arcsecToPx, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = "#4ade80";
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.restore();
    drawFrame(ctx, box, th);

    // in-image legend
    ctx.save();
    ctx.font = font(10);
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    const lx = box.x + 8;
    const ly = box.y + box.h - 24;
    ctx.fillStyle = "rgba(0,0,0,0.55)";
    ctx.fillRect(lx - 4, ly - 8, 152, 30);
    ctx.strokeStyle = "#ffffff";
    ctx.setLineDash([3, 2]);
    ctx.lineWidth = 1.1;
    line(ctx, lx, ly, lx + 16, ly);
    ctx.setLineDash([]);
    ctx.fillStyle = "#ffffff";
    ctx.fillText("50% contour", lx + 21, ly);
    ctx.strokeStyle = "#4ade80";
    ctx.lineWidth = 1.6;
    line(ctx, lx, ly + 14, lx + 16, ly + 14);
    ctx.fillText(`fitted FWHM, PA ${psf.pa_deg.toFixed(0)}°`, lx + 21, ly + 14);
    ctx.restore();

    // vertical colour bar with transfer-exact ticks
    const cbX = box.x + box.w + 12;
    const cbW = 13;
    for (let y = 0; y < box.h; y++) {
      const idx = lutIndex(1 - y / Math.max(1, box.h - 1)) * 3;
      ctx.fillStyle = `rgb(${INFERNO_LUT[idx]},${INFERNO_LUT[idx + 1]},${INFERNO_LUT[idx + 2]})`;
      ctx.fillRect(cbX, box.y + y, cbW, 1);
    }
    ctx.strokeStyle = th.frame;
    ctx.lineWidth = 1;
    ctx.strokeRect(crisp(cbX), crisp(box.y), cbW, Math.round(box.h));
    ctx.font = font(10);
    ctx.fillStyle = th.ink;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    for (const tk of sc.ticks) {
      const y = box.y + (1 - sc.t(tk.v)) * box.h;
      line(ctx, cbX + cbW, crisp(y), cbX + cbW + 4, crisp(y));
      ctx.fillText(tk.label, cbX + cbW + 6, y);
    }
    ctx.save();
    ctx.translate(W - 6, box.y + box.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.font = font(11, 600);
    ctx.fillText(psfScale === "db" ? "10·log₁₀|PSF| (dB)" : "PSF / peak", 0, 0);
    ctx.restore();
  }, [psf, psfData, psfW, psfScale, th]);

  // 4. Principal-axis cuts + uv weight distribution
  useEffect(() => {
    const c = cutsCanvas.current;
    if (!c || !psf) return;
    const W = cutsW;
    const H = Math.round(W * 0.98);
    const ctx = setupCanvas(c, W, H, th.bg);
    if (!ctx) return;
    const left = 60;
    const right = 14;
    const gap = 62;
    const top1 = 22;
    const h1 = Math.round((H - top1 - gap - 46 - 20) * 0.55);
    const box1: Box = { x: left, y: top1, w: W - left - right, h: h1 };
    const box2: Box = { x: left, y: top1 + h1 + gap, w: W - left - right, h: H - (top1 + h1 + gap) - 46 };

    // --- cuts ---
    drawTitle(ctx, left, top1 - 8, "PSF principal-axis cuts", th);
    const maxR = Math.max(...psf.cut_maj.map((p) => p[0]), ...psf.cut_min.map((p) => p[0]), 1e-6);
    const yLo = -0.2;
    const yHi = 1.05;
    const xOf = (r: number) => box1.x + (r / maxR) * box1.w;
    const yOf = (v: number) => box1.y + (1 - (v - yLo) / (yHi - yLo)) * box1.h;
    drawXAxis(ctx, box1, linearTicks(0, maxR, xOf, 5), th, { title: "Angular radius (″)" });
    drawYAxis(ctx, box1, [-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0].map((v) => ({ pos: yOf(v), label: fmtTick(v, 0.2) })), th, {
      title: "Normalized response",
    });
    ctx.save();
    ctx.beginPath();
    ctx.rect(box1.x, box1.y, box1.w, box1.h);
    ctx.clip();
    ctx.strokeStyle = th.muted;
    ctx.lineWidth = 1;
    line(ctx, box1.x, crisp(yOf(0)), box1.x + box1.w, crisp(yOf(0)));
    ctx.setLineDash([5, 3]);
    ctx.strokeStyle = th.green;
    line(ctx, box1.x, crisp(yOf(0.5)), box1.x + box1.w, crisp(yOf(0.5)));
    ctx.setLineDash([]);
    const drawCut = (pts: Array<[number, number]>, color: string) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      pts.forEach(([r, v], i) => (i ? ctx.lineTo(xOf(r), yOf(v)) : ctx.moveTo(xOf(r), yOf(v))));
      ctx.stroke();
    };
    drawCut(psf.cut_maj, th.primary);
    drawCut(psf.cut_min, th.secondary);
    // HWHM markers of the fitted ellipse
    for (const [r, col] of [[psf.maj_arcsec / 2, th.primary], [psf.min_arcsec / 2, th.secondary]] as const) {
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(xOf(r), yOf(0.5), 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
    drawFrame(ctx, box1, th);
    drawLegend(
      ctx,
      box1,
      [
        { label: `major axis (PA ${psf.pa_deg.toFixed(0)}°) · FWHM ${fmtAngleArcsec(psf.maj_arcsec)}`, color: th.primary, kind: "line" },
        { label: `minor axis · FWHM ${fmtAngleArcsec(psf.min_arcsec)}`, color: th.secondary, kind: "line" },
        { label: "0.5 (half power)", color: th.green, kind: "dash" },
      ],
      th,
      "tr",
    );

    // --- weight histogram ---
    drawTitle(ctx, left, box2.y - 8, "uv weight distribution", th);
    const edges = psf.uv_edges.map((e) => e / 1000);
    const nat = psf.natural_weight_histogram ?? [];
    const img = psf.weight_histogram;
    const share = (bins: number[]) => {
      const tot = bins.reduce((s, w) => s + w, 0);
      return bins.map((w) => (tot > 0 ? w / tot : 0));
    };
    const natS = share(nat);
    const imgS = share(img);
    const maxS = Math.max(...natS, ...imgS, 1e-9);
    const yTop = niceStep(maxS, 4) * Math.ceil(maxS / niceStep(maxS, 4));
    const lo = Math.max(edges[0], 1e-6);
    const hi = edges[edges.length - 1];
    const logLo = Math.log10(lo);
    const logHi = Math.log10(Math.max(hi, lo * 1.01));
    const xL = (k: number) => box2.x + ((Math.log10(Math.max(k, lo)) - logLo) / (logHi - logLo)) * box2.w;
    const yS = (s: number) => box2.y + box2.h - (s / yTop) * box2.h;
    const xt: Tick[] = [];
    for (let p = Math.floor(logLo); p <= Math.ceil(logHi); p++) {
      for (let m = 1; m <= 9; m++) {
        const v = m * 10 ** p;
        if (v < lo * 0.999 || v > hi * 1.001) continue;
        xt.push({ pos: xL(v), label: m === 1 ? `${Number(v.toPrecision(2))}` : undefined, minor: m !== 1 });
      }
    }
    drawXAxis(ctx, box2, xt, th, { title: "|uv| (kλ)" });
    const yStep = niceStep(yTop, 4);
    drawYAxis(ctx, box2, niceTicks(0, yTop, 4).map((s) => ({ pos: yS(s), label: fmtTick(s, yStep) })), th, { title: "Weight share" });
    ctx.save();
    ctx.beginPath();
    ctx.rect(box2.x, box2.y, box2.w, box2.h);
    ctx.clip();
    for (let i = 0; i < img.length; i++) {
      const x1 = xL(edges[i]);
      const x2 = xL(edges[i + 1] ?? edges[i]);
      const w = Math.max(1, x2 - x1);
      if (natS.length) {
        ctx.fillStyle = th.muted;
        ctx.globalAlpha = 0.4;
        ctx.fillRect(x1 + 0.5, yS(natS[i]), w / 2 - 0.5, yS(0) - yS(natS[i]));
        ctx.globalAlpha = 1;
      }
      ctx.fillStyle = th.primary;
      ctx.fillRect(x1 + w / 2, yS(imgS[i]), w / 2 - 0.5, yS(0) - yS(imgS[i]));
    }
    ctx.restore();
    drawFrame(ctx, box2, th);
    drawLegend(
      ctx,
      box2,
      [
        ...(natS.length ? [{ label: "Natural", color: th.muted, kind: "box" as const, fill: theme === "dark" ? "rgba(148,163,184,0.45)" : "rgba(100,116,139,0.4)" }] : []),
        { label: robust >= 2 ? "Imaging (≈ natural)" : `Briggs R = ${robust.toFixed(1)}`, color: th.primary, kind: "box" },
      ],
      th,
      "tl",
    );
  }, [psf, cutsW, th, theme, robust]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <div className="toolbar" style={{ justifyContent: "space-between" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
          <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
            Briggs robust: <strong className="mono">{robust.toFixed(1)}</strong>
            <input type="range" min={-2} max={2} step={0.1} value={robust} onChange={(e) => onRobustChange(Number(e.target.value))} />
          </label>
          <label style={{ display: "flex", alignItems: "center", gap: 5 }}>
            <input type="checkbox" checked={exact} onChange={(e) => onExactChange(e.target.checked)} />
            Exact (all dumps)
          </label>
        </div>
        {psf && (
          <span className="stats-line">
            <span>PSF <b className="mono">{fmtAngleArcsec(psf.maj_arcsec)} × {fmtAngleArcsec(psf.min_arcsec)}</b></span>
            <span>PA <b className="mono">{psf.pa_deg.toFixed(1)}°</b></span>
            <span>max sidelobe <b className="mono">{psf.max_sidelobe != null ? `${(psf.max_sidelobe * 100).toFixed(1)}%` : "—"}</b></span>
            <span>noise penalty <b className="mono">×{noisePenalty != null ? noisePenalty.toFixed(2) : "—"}</b></span>
          </span>
        )}
      </div>

      <div className="plot-grid-2">
        <div className="plot-card">
          <div className="plot-card-head">
            <span>
              Station layout{" "}
              <span className="section-summary">{telescope ? `${telescope.label} · B_max ${(telescope.bmax_m / 1000).toFixed(1)} km` : ""}</span>
            </span>
            <span className="head-tools">
              <span className="seg">
                <button className={coreOnly ? "active" : ""} onClick={() => setCoreOnly(true)}>Core</button>
                <button className={!coreOnly ? "active" : ""} onClick={() => setCoreOnly(false)}>Full</button>
              </span>
              <button className="btn btn-sm" onClick={() => downloadCanvasPng(arrCanvas.current, "skasim-array.png")}>PNG</button>
            </span>
          </div>
          <div className="plot-canvas-wrap" ref={arrWrap}>
            <canvas ref={arrCanvas} aria-label="Station layout" />
          </div>
        </div>

        <div className="plot-card">
          <div className="plot-card-head">
            <span>
              uv coverage{" "}
              <span className="section-summary">
                {uv
                  ? `${nBaselines.toLocaleString()} baselines${haRange ? ` · HA ${haRange[0] >= 0 ? "+" : "−"}${Math.abs(haRange[0]).toFixed(1)} h → ${haRange[1] >= 0 ? "+" : "−"}${Math.abs(haRange[1]).toFixed(1)} h` : ""} · ${uv.n_returned.toLocaleString()} of ${uv.n_total.toLocaleString()} samples`
                  : "computing…"}
              </span>
            </span>
            <button className="btn btn-sm" onClick={() => downloadCanvasPng(uvCanvas.current, "skasim-uv.png")}>PNG</button>
          </div>
          <div className="plot-canvas-wrap" ref={uvWrap}>
            <canvas ref={uvCanvas} aria-label="uv coverage" />
          </div>
        </div>

        <div className="plot-card">
          <div className="plot-card-head">
            <span>
              Synthesised PSF{" "}
              <span className="section-summary">{psf ? `${fmtAngleArcsec(psf.size * psf.cell_arcsec)} across` : "computing…"}</span>
            </span>
            <span className="head-tools">
              <span className="seg" title="Display scale">
                {(["asinh", "db", "linear"] as const).map((s) => (
                  <button key={s} className={psfScale === s ? "active" : ""} onClick={() => setPsfScale(s)}>
                    {PSF_SCALES[s].label}
                  </button>
                ))}
              </span>
              <button className="btn btn-sm" onClick={() => downloadCanvasPng(psfCanvas.current, "skasim-psf.png")}>PNG</button>
            </span>
          </div>
          <div className="plot-canvas-wrap" ref={psfWrap}>
            <canvas ref={psfCanvas} aria-label="Synthesised PSF" />
          </div>
        </div>

        <div className="plot-card">
          <div className="plot-card-head">
            <span>PSF cuts &amp; uv weights</span>
            <button className="btn btn-sm" onClick={() => downloadCanvasPng(cutsCanvas.current, "skasim-psf-cuts.png")}>PNG</button>
          </div>
          <div className="plot-canvas-wrap" ref={cutsWrap}>
            <canvas ref={cutsCanvas} aria-label="PSF principal-axis cuts and uv weight distribution" />
          </div>
        </div>
      </div>
    </div>
  );
}
