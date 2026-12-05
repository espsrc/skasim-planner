import { useEffect, useMemo, useRef, useState } from "react";
import type { EstimateResponse, PresetsResponse, ReceiverBand } from "../../api/client";
import { downloadCanvasPng } from "../../utils/canvasExport";
import { fmtFreq, fmtJy } from "../../utils/format";
import { formatReceiverBandName, receiverBand } from "../../utils/planner";
import {
  assignLabelRows,
  crisp,
  drawFrame,
  drawXAxis,
  drawYAxis,
  fmtJyCompact,
  fmtTick,
  font,
  line,
  logTicks,
  modelColorFor,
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

const C_KMS = 299792.458;

interface Props {
  estimate: EstimateResponse | null;
  bands: ReceiverBand[];
  freqRange: [number, number] | null;
  presets: PresetsResponse | null;
  frequencyMhz: number;
  /** Configured (effective) bandwidth in MHz — drawn live while dragging. */
  bandwidthMhz: number;
  lineName: string;
  theme: Theme;
  /** Sky-preview channel (null = continuum). */
  activeChannel: number | null;
  onSelectChannel: (channel: number) => void;
  onRetuneFreq: (freqMhz: number) => void;
  /** Resize/move the observed band: new centre frequency and bandwidth (MHz). */
  onBandChange: (freqMhz: number, bandwidthMhz: number) => void;
}

type BandZone = "lo" | "hi" | "move";
const EDGE_TOL_PX = 7;
const MIN_BW_MHZ = 0.1;

interface BandDrag {
  mode: BandZone;
  /** log10(pointer f) − log10(centre) at grab time (move mode) */
  offsetLog: number;
  /** fixed opposite edge while resizing */
  anchorLo: number;
  anchorHi: number;
}

type Spectrum = EstimateResponse["model_spectra"][number];

interface PreparedSpectrum {
  spec: Spectrum;
  f: number[];
  s: number[];
  cube: boolean;
}

/** Sort samples by frequency once (cube axes may be descending). */
function prepare(spec: Spectrum): PreparedSpectrum {
  const idx = spec.freq_mhz.map((_, i) => i).sort((a, b) => spec.freq_mhz[a] - spec.freq_mhz[b]);
  return {
    spec,
    f: idx.map((i) => spec.freq_mhz[i]),
    s: idx.map((i) => spec.flux_jy[i]),
    cube: spec.kind === "spectral_cube",
  };
}

/** Apparent flux at frequency f: power-law (log-log) interpolation for continuum
 * models, linear for cubes (zero outside the cube's frequency coverage). */
function fluxAt(p: PreparedSpectrum, f: number): number {
  const { f: fs, s } = p;
  const n = fs.length;
  if (!n) return NaN;
  if (n === 1) return p.cube ? (Math.abs(f - fs[0]) < 1e-9 ? s[0] : 0) : s[0];
  if (f <= fs[0]) return p.cube ? (f < fs[0] - (fs[1] - fs[0]) / 2 ? 0 : s[0]) : s[0];
  if (f >= fs[n - 1]) return p.cube ? (f > fs[n - 1] + (fs[n - 1] - fs[n - 2]) / 2 ? 0 : s[n - 1]) : s[n - 1];
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (fs[mid] <= f) lo = mid;
    else hi = mid;
  }
  const a = s[lo];
  const b = s[hi];
  const t = (f - fs[lo]) / Math.max(1e-30, fs[hi] - fs[lo]);
  if (!p.cube && a > 0 && b > 0) {
    const lt = Math.log(f / fs[lo]) / Math.log(fs[hi] / fs[lo]);
    return Math.exp(Math.log(a) * (1 - lt) + Math.log(b) * lt);
  }
  return a * (1 - t) + b * t;
}

/** Log-flux axis limits robust to numerical underflow (e.g. 1e-44 Jy cube tails):
 * the floor never goes below 1e-4 of the peak nor 5% of the 5σ threshold. */
function fluxLimits(values: number[], threshold: number): { minLog: number; maxLog: number; floor: number } {
  let maxFlux = 0;
  for (const v of values) if (v > 0 && Number.isFinite(v) && v > maxFlux) maxFlux = v;
  if (threshold > 0 && Number.isFinite(threshold)) maxFlux = Math.max(maxFlux, threshold);
  if (!(maxFlux > 0)) return { minLog: -6, maxLog: 0, floor: 1e-6 };
  const floorFlux = Math.max(maxFlux * 1e-4, threshold > 0 ? threshold * 0.05 : 0, 1e-9);
  let minFlux = Infinity;
  for (const v of values) if (v >= floorFlux && Number.isFinite(v) && v < minFlux) minFlux = v;
  if (threshold > 0) minFlux = Math.min(minFlux, threshold);
  minFlux = Math.max(floorFlux, Number.isFinite(minFlux) ? minFlux : floorFlux);
  const maxLog = Math.ceil(Math.log10(maxFlux) + 0.12);
  let minLog = Math.floor(Math.log10(minFlux) - 0.15);
  minLog = Math.max(minLog, maxLog - 5, Math.floor(Math.log10(floorFlux)));
  if (maxLog - minLog < 2) minLog = maxLog - 2;
  return { minLog, maxLog, floor: floorFlux };
}

/** Log-axis frequency ticks (MHz) for any range: the densest 1-1.5-2-3-5-7 style
 * sequence that keeps at most 11 labels (SKA-MID, VLA, ALMA, LOFAR alike). */
function freqTicks(lo: number, hi: number): number[] {
  if (!(lo > 0) || !(hi > lo)) return [];
  const p0 = Math.floor(Math.log10(lo));
  const p1 = Math.ceil(Math.log10(hi));
  for (const mults of [[1, 1.5, 2, 3, 5, 7], [1, 2, 3, 5], [1, 2, 5], [1, 3], [1]]) {
    const out: number[] = [];
    for (let p = p0; p <= p1; p++) {
      for (const m of mults) {
        const t = Number((m * 10 ** p).toPrecision(3));
        if (t >= lo && t <= hi) out.push(t);
      }
    }
    if (out.length <= 11) return out;
  }
  return [];
}

interface LineMarker {
  freq: number;
  label: string;
  redshifted: boolean;
}

function lineMarkers(
  lines: PresetsResponse["lines"],
  selected: string,
  showOH: boolean,
  redshift: number,
  lo: number,
  hi: number,
): LineMarker[] {
  return lines
    .filter((l) => l.name === selected || (showOH && l.name.startsWith("OH")))
    .flatMap((l) => [
      { freq: l.freq_mhz, label: `${l.name} rest`, redshifted: false },
      ...(redshift > 1e-6
        ? [{ freq: l.freq_mhz / (1 + redshift), label: `${l.name} z=${Number(redshift.toFixed(4))}`, redshifted: true }]
        : []),
    ])
    .filter((m) => m.freq >= lo && m.freq <= hi);
}

/** Vertical line markers with de-collided labels in up to `rows` rows above `box.y`. */
function drawLineMarkers(
  ctx: CanvasRenderingContext2D,
  markers: LineMarker[],
  xOf: (f: number) => number,
  box: Box,
  th: PlotTheme,
  rows: number,
  labelTop: number,
) {
  ctx.save();
  ctx.font = font(10.5, 600);
  const items = markers.map((m) => ({ x: xOf(m.freq) + 3, width: ctx.measureText(m.label).width }));
  const rowOf = assignLabelRows(items, rows);
  markers.forEach((m, i) => {
    const x = crisp(xOf(m.freq));
    const color = m.redshifted ? th.red : th.tertiary;
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.8;
    ctx.lineWidth = 1;
    ctx.setLineDash(m.redshifted ? [5, 3] : [2, 3]);
    line(ctx, x, box.y, x, box.y + box.h);
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
    if (rowOf[i] >= 0) {
      ctx.fillStyle = color;
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      const tx = Math.min(items[i].x, box.x + box.w - items[i].width);
      ctx.fillText(m.label, tx, labelTop + rowOf[i] * 12);
    }
  });
  ctx.restore();
}

export function SpectrumTab({
  estimate,
  bands,
  freqRange,
  presets,
  frequencyMhz,
  bandwidthMhz,
  lineName,
  theme,
  activeChannel,
  onSelectChannel,
  onRetuneFreq,
  onBandChange,
}: Props) {
  const topWrap = useRef<HTMLDivElement>(null);
  const zoomWrap = useRef<HTMLDivElement>(null);
  const topCanvas = useRef<HTMLCanvasElement>(null);
  const zoomCanvas = useRef<HTMLCanvasElement>(null);
  const zoomOverlay = useRef<HTMLCanvasElement>(null);
  const dragRef = useRef<BandDrag | null>(null);
  const [hoverZone, setHoverZone] = useState<BandZone | null>(null);
  const [dragTip, setDragTip] = useState<{ x: number; text: string } | null>(null);
  const [showOH, setShowOH] = useState(false);
  const [hoverFreq, setHoverFreq] = useState<number | null>(null);
  const [liveBand, setLiveBand] = useState<{ freq: number; bw: number } | null>(null);
  const bandRafRef = useRef<number>(0);
  const latestBandUiRef = useRef<{ freq: number; bw: number; x: number; tip: string } | null>(null);
  const bandCommitRef = useRef<{
    timer: number | undefined;
    lastMs: number;
    pending: { kind: "retune"; freq: number } | { kind: "band"; freq: number; bw: number } | null;
  }>({ timer: undefined, lastMs: 0, pending: null });

  useEffect(() => {
    if (!dragRef.current) setLiveBand(null);
  }, [frequencyMhz, bandwidthMhz]);

  useEffect(() => {
    return () => {
      if (bandRafRef.current) cancelAnimationFrame(bandRafRef.current);
      window.clearTimeout(bandCommitRef.current.timer);
    };
  }, []);

  const topW = useElementWidth(topWrap, 880);
  const zoomW = useElementWidth(zoomWrap, 880);
  const TOP_H = 300;
  const ZOOM_H = 380;
  const th = plotTheme(theme);

  const bw = estimate?.grid.bandwidth_mhz ?? 0;
  const dispFreq = liveBand?.freq ?? frequencyMhz;
  // The top strip follows the live/configured band immediately (the estimate lags while dragging).
  const obsBw = liveBand?.bw ?? (bandwidthMhz > 0 ? bandwidthMhz : bw);
  // Frequency axis: the telescope's receiver coverage when the planner enforces one (SKA),
  // otherwise spanning all defined receiver bands of the observatory (VLA, e-MERLIN, MeerKAT,
  // LOFAR) plus any loaded model spectra or observed window.
  const bandSpanKey = bands.map((b) => `${b.id}:${b.lo_mhz}-${b.hi_mhz}`).join(",");
  const autoRange = useRef<{ key: string; range: [number, number] } | null>(null);
  const [fMin, fMax] = useMemo((): [number, number] => {
    if (freqRange) return freqRange;
    const lo = Math.max(1e-3, dispFreq - obsBw / 2);
    const hi = Math.max(lo * 1.001, dispFreq + obsBw / 2);
    const prev = autoRange.current;
    if (prev && prev.key === bandSpanKey && (dragRef.current || (lo >= prev.range[0] && hi <= prev.range[1]))) {
      return prev.range;
    }
    if (bands.length > 0) {
      const bLo = Math.min(...bands.map((b) => b.lo_mhz));
      const bHi = Math.max(...bands.map((b) => b.hi_mhz));
      let cMin = bLo * 0.88;
      let cMax = bHi * 1.12;
      for (const spec of estimate?.model_spectra ?? []) {
        if (spec.kind !== "spectral_cube") continue;
        for (const f of spec.freq_mhz) {
          if (f > 0 && Number.isFinite(f)) {
            cMin = Math.min(cMin, f * 0.9);
            cMax = Math.max(cMax, f * 1.1);
          }
        }
      }
      const next: [number, number] = [Math.min(cMin, lo / 1.15), Math.max(cMax, hi * 1.15)];
      autoRange.current = { key: bandSpanKey, range: next };
      return next;
    }
    let sMin = Infinity;
    let sMax = 0;
    for (const spec of estimate?.model_spectra ?? []) {
      for (const f of spec.freq_mhz) {
        if (!(f > 0) || !Number.isFinite(f)) continue;
        if (f < sMin) sMin = f;
        if (f > sMax) sMax = f;
      }
    }
    const base: [number, number] = sMax > 0 && sMax / sMin >= 4
      ? [sMin, sMax]
      : [Math.max(10, dispFreq * 0.2), dispFreq * 5];
    const next: [number, number] = [Math.min(base[0], lo / 1.5), Math.max(base[1], hi * 1.5)];
    autoRange.current = { key: bandSpanKey, range: next };
    return next;
  }, [freqRange, bandSpanKey, bands, dispFreq, obsBw, estimate]);
  const logMin = Math.log10(fMin);
  const logMax = Math.log10(fMax);
  const restFreq = presets?.lines.find((l) => l.name === lineName)?.freq_mhz ?? 1420.405752;
  const redshift = Math.max(0, restFreq / dispFreq - 1);
  const prepared = useMemo(() => (estimate?.model_spectra ?? []).map(prepare), [estimate]);
  const chanRms = estimate?.kpis.channel_rms_jy.value ?? 0;
  const threshold = 5 * (chanRms ?? 0);

  // ---------------- Top: receiver coverage, observed window, full-band spectra ----------------
  const topLayout = useMemo(() => {
    const padL = 74;
    const padR = 18;
    const plotW = topW - padL - padR;
    const bandsTop = 26;
    const bandRows = bands.length > 2 ? 2 : 1;
    const bandsH = bandRows * 20;
    const obsTop = bandsTop + bandsH + 10;
    const obsH = 26;
    const flux: Box = { x: padL, y: obsTop + obsH + 40, w: plotW, h: TOP_H - (obsTop + obsH + 40) - 40 };
    const xOf = (f: number) => padL + ((Math.log10(Math.max(fMin, Math.min(fMax, f))) - logMin) / (logMax - logMin)) * plotW;
    const fOf = (x: number) => 10 ** (logMin + ((x - padL) / plotW) * (logMax - logMin));
    return { padL, padR, plotW, bandsTop, bandRows, obsTop, obsH, flux, xOf, fOf };
  }, [topW, bands.length, fMin, fMax, logMin, logMax]);

  const windowFor = (centre: number) => {
    const lo = Math.max(fMin, centre - obsBw / 2);
    const hi = Math.min(fMax, centre + obsBw / 2);
    const x1 = topLayout.xOf(lo);
    const x2 = Math.max(topLayout.xOf(hi), x1 + 6);
    return { lo, hi, x1, x2 };
  };

  useEffect(() => {
    const c = topCanvas.current;
    if (!c) return;
    const ctx = setupCanvas(c, topW, TOP_H, th.bg);
    if (!ctx) return;
    const { padL, plotW, bandsTop, bandRows, obsTop, obsH, flux, xOf } = topLayout;

    // Lane labels
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillStyle = th.ink;
    ctx.font = font(11, 700);
    ctx.fillText("Receivers", 8, bandsTop + (bandRows * 20) / 2 - 1);
    ctx.fillText("Observed", 8, obsTop + obsH / 2);

    // Receiver bands
    const activeReceiverId = receiverBand(bands, dispFreq);
    const isSkaMidStrip = bands.some((rb) => rb.id === "5a");
    bands.forEach((b, i) => {
      const y = bandsTop + (bandRows === 2 ? (i % 2) * 20 : 0);
      const x1 = xOf(b.lo_mhz);
      const x2 = xOf(b.hi_mhz);
      const bwPx = Math.max(2, x2 - x1);
      const isCurrent = b.id === activeReceiverId;
      ctx.fillStyle = th.primaryFill;
      ctx.globalAlpha = isCurrent ? 1 : 0.72;
      ctx.fillRect(x1, y, bwPx, 16);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = isCurrent ? th.primary : th.grid;
      ctx.lineWidth = isCurrent ? 1.6 : 1;
      ctx.strokeRect(crisp(x1), crisp(y), Math.round(bwPx), 16);
      const fullText =
        b.id === "LOW"
          ? `${b.lo_mhz}–${b.hi_mhz} MHz`
          : formatReceiverBandName(isSkaMidStrip ? "MID" : null, b.id, b.hi_mhz);
      const shortText = isSkaMidStrip ? `B${b.id}` : b.id;
      ctx.fillStyle = th.ink;
      ctx.font = font(10, isCurrent ? 700 : 500);
      const fullW = ctx.measureText(fullText).width;
      const shortW = ctx.measureText(shortText).width;
      if (bwPx >= fullW + 10) {
        ctx.textAlign = "left";
        ctx.fillText(fullText, x1 + 5, y + 8.5);
      } else if (bwPx >= shortW + 6) {
        ctx.textAlign = "center";
        ctx.fillText(shortText, (x1 + x2) / 2, y + 8.5);
      }
      ctx.textAlign = "left";
    });

    // Observed-band track + draggable amber window with || handles
    ctx.fillStyle = th.gridMinor;
    ctx.fillRect(padL, obsTop, plotW, obsH);
    ctx.strokeStyle = th.grid;
    ctx.strokeRect(crisp(padL), crisp(obsTop), Math.round(plotW), obsH);
    if (obsBw > 0) {
      const { x1, x2 } = windowFor(dispFreq);
      const active = dragRef.current?.mode ?? hoverZone;
      ctx.fillStyle = th.amberFill;
      ctx.fillRect(x1, obsTop - 2, x2 - x1, obsH + 4);
      ctx.strokeStyle = th.amber;
      ctx.lineWidth = active === "move" ? 2.2 : 1.5;
      ctx.strokeRect(x1, obsTop - 2, x2 - x1, obsH + 4);
      // resize handles: tall amber bars straddling each edge, with grip lines
      for (const [hx, zone] of [[x1, "lo"], [x2, "hi"]] as const) {
        const hot = active === zone;
        const hw = hot ? 9 : 7;
        ctx.fillStyle = th.amber;
        ctx.globalAlpha = hot ? 1 : 0.9;
        ctx.beginPath();
        ctx.roundRect(hx - hw / 2, obsTop - 6, hw, obsH + 12, 2);
        ctx.fill();
        ctx.globalAlpha = 1;
        ctx.strokeStyle = th.bg;
        ctx.lineWidth = 1;
        for (let k = -1; k <= 1; k++) line(ctx, hx - 2.5, crisp(obsTop + obsH / 2 + k * 4), hx + 2.5, crisp(obsTop + obsH / 2 + k * 4));
      }
      const label = `${fmtFreq(dispFreq)} · ${Number(obsBw.toPrecision(4))} MHz`;
      ctx.font = font(10.5, 700);
      const lw = ctx.measureText(label).width;
      const trackL = padL + 4;
      const trackR = padL + plotW - 4;
      let lx: number;
      if (x2 + 10 + lw <= trackR) {
        lx = x2 + 10;
      } else if (x1 - 10 - lw >= trackL) {
        lx = x1 - 10 - lw;
      } else if (x2 - x1 >= lw + 20) {
        lx = (x1 + x2 - lw) / 2;
      } else {
        lx = Math.max(trackL, Math.min(trackR - lw, (x1 + x2 - lw) / 2));
      }
      ctx.fillStyle = th.amber;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(label, lx, obsTop + obsH / 2);
      // zoom wedge towards the flux panel
      ctx.fillStyle = th.amberFill;
      ctx.globalAlpha = 0.5;
      ctx.fillRect(x1, flux.y, x2 - x1, flux.h);
      ctx.globalAlpha = 1;
    }

    // Full-band apparent spectra (log-log), floored against underflow
    const all: number[] = [];
    for (const p of prepared) for (let i = 0; i < p.f.length; i++) if (p.f[i] >= fMin && p.f[i] <= fMax) all.push(p.s[i]);
    const { minLog, maxLog, floor } = fluxLimits(all, threshold);
    const yOf = (v: number) => flux.y + flux.h - ((Math.log10(Math.max(v, 10 ** (minLog - 1))) - minLog) / (maxLog - minLog)) * flux.h;
    const yTicks = logTicks(minLog, maxLog, (lv) => flux.y + flux.h - ((lv - minLog) / (maxLog - minLog)) * flux.h, fmtJyCompact);
    drawYAxis(ctx, flux, yTicks, th, { title: "Flux" });
    const xt: Tick[] = freqTicks(fMin, fMax)
      .map((t) => ({ pos: xOf(t), label: t >= 1000 ? `${Number((t / 1000).toPrecision(3))} GHz` : `${t} MHz` }));
    drawXAxis(ctx, flux, xt, th, { title: "Frequency (log scale)" });

    // threshold
    if (threshold > 0) {
      ctx.strokeStyle = th.amber;
      ctx.setLineDash([5, 3]);
      ctx.lineWidth = 1;
      line(ctx, flux.x, crisp(yOf(threshold)), flux.x + flux.w, crisp(yOf(threshold)));
      ctx.setLineDash([]);
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(flux.x, flux.y, flux.w, flux.h);
    ctx.clip();
    for (const p of prepared) {
      const col = modelColorFor(p.spec.color_index, th);
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      let pen = false;
      const n = Math.max(2, Math.floor(plotW / 2));
      for (let i = 0; i <= n; i++) {
        const f = 10 ** (logMin + (i / n) * (logMax - logMin));
        if (!p.cube && p.f.length > 1 && (f < p.f[0] * 0.999 || f > p.f[p.f.length - 1] * 1.001)) {
          pen = false;
          continue;
        }
        const v = fluxAt(p, f);
        if (!Number.isFinite(v) || v < floor) {
          pen = false;
          continue;
        }
        const x = padL + (i / n) * plotW;
        if (pen) ctx.lineTo(x, yOf(v));
        else ctx.moveTo(x, yOf(v));
        pen = true;
      }
      ctx.stroke();
      if (p.cube && p.f.length) {
        // cube extent bar on the floor of the panel
        ctx.fillStyle = col;
        const cx1 = xOf(p.f[0]);
        const cx2 = Math.max(cx1 + 2, xOf(p.f[p.f.length - 1]));
        ctx.fillRect(cx1, flux.y + flux.h - 4, cx2 - cx1, 4);
      }
    }
    ctx.restore();
    drawFrame(ctx, flux, th);

    // line markers (selected line + optional OH)
    const markers = lineMarkers(presets?.lines ?? [], lineName, showOH, redshift, fMin, fMax);
    drawLineMarkers(ctx, markers, xOf, flux, th, 2, flux.y - 18);

    // model legend (top-right, compact)
    ctx.font = font(10.5);
    let lx = flux.x + flux.w;
    ctx.textBaseline = "middle";
    for (const p of [...prepared].reverse()) {
      const label = p.spec.name.length > 26 ? `${p.spec.name.slice(0, 25)}…` : p.spec.name;
      const w = ctx.measureText(label).width + 18;
      lx -= w + 8;
      if (lx < flux.x) break;
      ctx.fillStyle = modelColorFor(p.spec.color_index, th);
      ctx.fillRect(lx, 9, 10, 3);
      ctx.fillStyle = th.ink;
      ctx.textAlign = "left";
      ctx.fillText(label, lx + 14, 11);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [topW, topLayout, th, bands, prepared, threshold, dispFreq, obsBw, hoverZone, dragTip, presets, lineName, showOH, redshift, fMin, fMax]);

  /** Which part of the observed band (if any) is under canvas x. */
  const zoneAt = (x: number): BandZone | null => {
    if (!(obsBw > 0)) return null;
    const { x1, x2 } = windowFor(dispFreq);
    const inner = Math.min(EDGE_TOL_PX, (x2 - x1) / 3);
    if (x >= x1 - EDGE_TOL_PX && x <= x1 + inner) return "lo";
    if (x >= x2 - inner && x <= x2 + EDGE_TOL_PX) return "hi";
    if (x > x1 + inner && x < x2 - inner) return "move";
    return null;
  };

  const bandTip = (lo: number, hi: number) =>
    `${lo.toFixed(3)} – ${hi.toFixed(3)} MHz · BW ${Number((hi - lo).toPrecision(5))} MHz`;

  const cursorFor = (zone: BandZone | null, inPlot: boolean, dragging: boolean) =>
    zone === "lo" || zone === "hi" ? "ew-resize" : zone === "move" ? (dragging ? "grabbing" : "grab") : inPlot ? "pointer" : "default";

  const flushBandCommit = () => {
    const bc = bandCommitRef.current;
    window.clearTimeout(bc.timer);
    bc.timer = undefined;
    const act = bc.pending;
    if (!act) return;
    bc.pending = null;
    bc.lastMs = performance.now();
    if (act.kind === "retune") onRetuneFreq(act.freq);
    else onBandChange(act.freq, act.bw);
  };

  const scheduleBandCommit = (
    act: { kind: "retune"; freq: number } | { kind: "band"; freq: number; bw: number },
    immediate = false,
  ) => {
    const bc = bandCommitRef.current;
    bc.pending = act;
    if (immediate) {
      flushBandCommit();
      return;
    }
    const elapsed = performance.now() - bc.lastMs;
    if (elapsed >= 120) {
      flushBandCommit();
    } else if (bc.timer === undefined) {
      bc.timer = window.setTimeout(flushBandCommit, 120 - elapsed);
    }
  };

  const receiverPresetFor = (b: ReceiverBand): { freq: number; bw: number } => {
    const c = presets?.continuum;
    if (c) {
      const inst = bands.some((rb) => rb.id === "5a")
        ? "MID"
        : bands.some((rb) => rb.id === "LOW")
          ? "LOW"
          : bands.some((rb) => rb.id === "Ku")
            ? "VLA"
            : bands.some((rb) => rb.id === "UHF")
              ? "MeerKAT"
              : bands.some((rb) => rb.id === "LBA")
                ? "LOFAR"
                : bands.length === 3 && bands[0]?.id === "L" && bands[1]?.id === "C"
                  ? "e-MERLIN"
                  : null;
      const table = inst ? c[inst] : undefined;
      const entry = table?.[b.id] ?? (b.id === "LOW" ? table?.full : b.id === "S" && inst === "MeerKAT" ? table?.S2 : undefined);
      if (entry) return { freq: entry.freq_mhz, bw: entry.bandwidth_mhz };
    }
    return { freq: b.center_mhz, bw: Math.max(MIN_BW_MHZ, b.hi_mhz - b.lo_mhz) };
  };

  const receiverHitAt = (x: number, y: number): ReceiverBand | null => {
    const { bandsTop, bandRows, xOf } = topLayout;
    for (let i = 0; i < bands.length; i++) {
      const b = bands[i];
      const by = bandsTop + (bandRows === 2 ? (i % 2) * 20 : 0);
      if (y < by - 2 || y > by + 18) continue;
      const x1 = xOf(b.lo_mhz);
      const x2 = Math.max(x1 + 4, xOf(b.hi_mhz));
      if (x >= x1 && x <= x2) return b;
    }
    return null;
  };

  const topPointer = (e: React.PointerEvent<HTMLCanvasElement>, phase: "down" | "move" | "up") => {
    const c = e.currentTarget;
    const rect = c.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const { padL, plotW, fOf } = topLayout;
    const inPlot = x >= padL - EDGE_TOL_PX && x <= padL + plotW + EDGE_TOL_PX;
    const span = fMax - fMin;
    const bwNow = Math.min(obsBw, span);
    const clampCentre = (f: number, b: number) => Math.min(fMax - b / 2, Math.max(fMin + b / 2, f));
    const fAtX = () => fOf(Math.max(padL, Math.min(padL + plotW, x)));

    if (phase === "down") {
      if (e.button !== 0 || !inPlot) return;
      const hitBand = receiverHitAt(x, y);
      if (hitBand) {
        const preset = receiverPresetFor(hitBand);
        setLiveBand(preset);
        scheduleBandCommit({ kind: "band", freq: preset.freq, bw: preset.bw }, true);
        return;
      }
      c.setPointerCapture(e.pointerId);
      const zone = zoneAt(x);
      const lo = Math.max(fMin, dispFreq - bwNow / 2);
      const hi = Math.min(fMax, dispFreq + bwNow / 2);
      if (zone) {
        dragRef.current = {
          mode: zone,
          offsetLog: Math.log10(fAtX()) - Math.log10(dispFreq),
          anchorLo: lo,
          anchorHi: hi,
        };
        setLiveBand({ freq: dispFreq, bw: bwNow });
      } else {
        // Outside the band: recentre on the clicked frequency, then keep sliding.
        const centre = Number(clampCentre(fAtX(), bwNow).toFixed(4));
        dragRef.current = { mode: "move", offsetLog: 0, anchorLo: centre - bwNow / 2, anchorHi: centre + bwNow / 2 };
        setLiveBand({ freq: centre, bw: bwNow });
        scheduleBandCommit({ kind: "retune", freq: centre }, true);
      }
      setHoverZone(dragRef.current.mode);
      setDragTip({ x, text: bandTip(dragRef.current.anchorLo, dragRef.current.anchorHi) });
      c.style.cursor = cursorFor(dragRef.current.mode, true, true);
      return;
    }

    if (phase === "up") {
      dragRef.current = null;
      if (c.hasPointerCapture(e.pointerId)) c.releasePointerCapture(e.pointerId);
      if (bandRafRef.current) {
        cancelAnimationFrame(bandRafRef.current);
        bandRafRef.current = 0;
      }
      flushBandCommit();
      setDragTip(null);
      const zone = zoneAt(x);
      setHoverZone(zone);
      c.style.cursor = cursorFor(zone, inPlot, false);
      return;
    }

    const drag = dragRef.current;
    if (drag && c.hasPointerCapture(e.pointerId)) {
      const f = fAtX();
      const scheduleUi = (freq: number, width: number, loEdge: number, hiEdge: number) => {
        latestBandUiRef.current = { freq, bw: width, x, tip: bandTip(loEdge, hiEdge) };
        if (!bandRafRef.current) {
          bandRafRef.current = requestAnimationFrame(() => {
            bandRafRef.current = 0;
            const ui = latestBandUiRef.current;
            if (!ui) return;
            setLiveBand({ freq: ui.freq, bw: ui.bw });
            setDragTip({ x: ui.x, text: ui.tip });
          });
        }
      };
      if (drag.mode === "move") {
        const bwMove = Math.min(drag.anchorHi - drag.anchorLo, span);
        const centre = Number(clampCentre(10 ** (Math.log10(f) - drag.offsetLog), bwMove).toFixed(4));
        scheduleUi(centre, bwMove, centre - bwMove / 2, centre + bwMove / 2);
        scheduleBandCommit({ kind: "retune", freq: centre });
      } else {
        const lo = drag.mode === "lo" ? Math.max(fMin, Math.min(drag.anchorHi - MIN_BW_MHZ, f)) : drag.anchorLo;
        const hi = drag.mode === "hi" ? Math.min(fMax, Math.max(drag.anchorLo + MIN_BW_MHZ, f)) : drag.anchorHi;
        const centre = Number(((lo + hi) / 2).toFixed(4));
        const width = Math.max(MIN_BW_MHZ, Number((hi - lo).toFixed(4)));
        scheduleUi(centre, width, lo, hi);
        scheduleBandCommit({ kind: "band", freq: centre, bw: width });
      }
      return;
    }
    const hitBand = inPlot ? receiverHitAt(x, y) : null;
    if (hitBand) {
      const preset = receiverPresetFor(hitBand);
      const isSkaMidStrip = bands.some((rb) => rb.id === "5a");
      const name = formatReceiverBandName(isSkaMidStrip ? "MID" : null, hitBand.id, hitBand.hi_mhz);
      setDragTip({
        x,
        text: `${name} (${fmtFreq(hitBand.lo_mhz)}–${fmtFreq(hitBand.hi_mhz)}) · click for ${fmtFreq(preset.freq)} · ${preset.bw} MHz`,
      });
      if (hoverZone !== null) setHoverZone(null);
      c.style.cursor = "pointer";
      return;
    }
    if (dragTip && !dragRef.current) setDragTip(null);
    const zone = inPlot ? zoneAt(x) : null;
    if (zone !== hoverZone) setHoverZone(zone);
    c.style.cursor = cursorFor(zone, inPlot, false);
  };

  // ---------------- Bottom: zoomed observing band ----------------
  const zoomLayout = useMemo(() => {
    if (!estimate) return null;
    const [lo, hi] = estimate.grid.band_edges_mhz;
    if (!(hi > lo)) return null;
    const box: Box = { x: 78, y: 62, w: zoomW - 78 - 22, h: ZOOM_H - 62 - 48 };
    const xOf = (f: number) => box.x + ((f - lo) / (hi - lo)) * box.w;
    const fOf = (x: number) => lo + ((x - box.x) / box.w) * (hi - lo);
    const n = estimate.grid.n_output_channels ?? estimate.grid.n_channels;
    const chw = estimate.grid.output_channel_width_mhz ?? estimate.grid.channel_width_mhz;
    const chanOf = (f: number) => Math.max(0, Math.min(n - 1, Math.floor((f - lo) / chw)));
    const chanCentre = (k: number) => lo + (k + 0.5) * chw;
    // sampled model fluxes across the band
    const nS = Math.max(64, Math.floor(box.w));
    const fs = Array.from({ length: nS + 1 }, (_, i) => lo + (i / nS) * (hi - lo));
    const curves = prepared.map((p) => ({ p, ys: fs.map((f) => fluxAt(p, f)) }));
    const all: number[] = [];
    curves.forEach((c) => all.push(...c.ys));
    const lim = fluxLimits(all, threshold);
    const yOf = (v: number) =>
      box.y + box.h - ((Math.log10(Math.max(v, 10 ** (lim.minLog - 1))) - lim.minLog) / (lim.maxLog - lim.minLog)) * box.h;
    return { lo, hi, box, xOf, fOf, n, chw, chanOf, chanCentre, fs, curves, lim, yOf };
  }, [estimate, zoomW, prepared, threshold]);

  useEffect(() => {
    const c = zoomCanvas.current;
    const L = zoomLayout;
    if (!c || !L || !estimate) return;
    const ctx = setupCanvas(c, zoomW, ZOOM_H, th.bg);
    if (!ctx) return;
    const { lo, hi, box, xOf, fs, curves, lim, yOf, n, chanCentre } = L;
    const centre = (lo + hi) / 2;

    // y: log apparent flux density
    const yTicks = logTicks(lim.minLog, lim.maxLog, (lv) => box.y + box.h - ((lv - lim.minLog) / (lim.maxLog - lim.minLog)) * box.h, fmtJyCompact);
    drawYAxis(ctx, box, yTicks, th, { title: "Apparent flux density" });

    // x bottom: frequency (MHz)
    const fStep = niceStep(hi - lo, Math.max(3, Math.floor(box.w / 110)));
    drawXAxis(ctx, box, niceTicks(lo, hi, Math.max(3, Math.floor(box.w / 110))).map((f) => ({ pos: xOf(f), label: fmtTick(f, fStep) })), th, {
      title: "Frequency (MHz)",
    });
    // x top: radio velocity offset from band centre (= redshifted line)
    const vAt = (f: number) => (C_KMS * (centre - f)) / centre;
    const vLo = vAt(hi);
    const vHi = vAt(lo);
    const vStep = niceStep(vHi - vLo, Math.max(3, Math.floor(box.w / 110)));
    const vTicks: Tick[] = niceTicks(vLo, vHi, Math.max(3, Math.floor(box.w / 110))).map((v) => ({
      pos: xOf(centre * (1 - v / C_KMS)),
      label: fmtTick(v, vStep),
    }));
    drawXAxis(ctx, box, vTicks, th, {
      grid: false,
      opposite: true,
      title: `Radio velocity offset from ${redshift > 1e-6 ? `${lineName} at z = ${Number(redshift.toFixed(4))}` : "band centre"} (km/s)`,
    });

    // channel ticks along the bottom edge
    if (n <= box.w / 3) {
      ctx.strokeStyle = th.muted;
      ctx.globalAlpha = 0.5;
      ctx.lineWidth = 1;
      for (let k = 0; k < n; k++) {
        const x = crisp(xOf(chanCentre(k)));
        line(ctx, x, box.y + box.h, x, box.y + box.h - 4);
      }
      ctx.globalAlpha = 1;
    }

    // selected Sky-preview channel
    if (activeChannel != null && activeChannel < n) {
      const x1 = xOf(lo + activeChannel * L.chw);
      const x2 = Math.max(x1 + 2, xOf(lo + (activeChannel + 1) * L.chw));
      ctx.fillStyle = th.primaryFill;
      ctx.fillRect(x1, box.y, x2 - x1, box.h);
      ctx.strokeStyle = th.primary;
      ctx.lineWidth = 1.2;
      line(ctx, crisp((x1 + x2) / 2), box.y, crisp((x1 + x2) / 2), box.y + box.h);
      ctx.font = font(10.5, 700);
      ctx.fillStyle = th.primary;
      const lbl = `Sky ch ${activeChannel + 1} · ${chanCentre(activeChannel).toFixed(4)} MHz`;
      const lw = ctx.measureText(lbl).width;
      const lx = (x1 + x2) / 2 + 5 + lw < box.x + box.w ? (x1 + x2) / 2 + 5 : (x1 + x2) / 2 - 5 - lw;
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(lbl, lx, box.y + box.h - 8);
    }

    // 5σ per-channel point-source threshold
    if (threshold > 0) {
      const y = crisp(yOf(threshold));
      ctx.strokeStyle = th.amber;
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 1.2;
      line(ctx, box.x, y, box.x + box.w, y);
      ctx.setLineDash([]);
      ctx.fillStyle = th.amber;
      ctx.font = font(10.5, 600);
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      ctx.fillText(`5σ point source per channel · ${fmtJy(threshold, "/beam")}`, box.x + 6, y - 3);
    }

    // model curves (fill + line), clipped; values below the floor fall off the bottom
    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x, box.y, box.w, box.h);
    ctx.clip();
    const yBase = box.y + box.h + 2;
    for (const { p, ys } of curves) {
      const col = modelColorFor(p.spec.color_index, th);
      const yv = (v: number) => (Number.isFinite(v) && v >= lim.floor ? yOf(v) : yBase);
      ctx.beginPath();
      ctx.moveTo(xOf(fs[0]), yBase);
      fs.forEach((f, i) => ctx.lineTo(xOf(f), yv(ys[i])));
      ctx.lineTo(xOf(fs[fs.length - 1]), yBase);
      ctx.closePath();
      ctx.globalAlpha = 0.12;
      ctx.fillStyle = col;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      fs.forEach((f, i) => (i ? ctx.lineTo(xOf(f), yv(ys[i])) : ctx.moveTo(xOf(f), yv(ys[i]))));
      ctx.stroke();
    }
    ctx.restore();

    // line markers (selected line + optional OH) with de-collided labels inside the frame
    const markers = lineMarkers(presets?.lines ?? [], lineName, showOH, redshift, lo, hi);
    drawLineMarkers(ctx, markers, xOf, box, th, 3, box.y + 14);

    drawFrame(ctx, box, th);

    // legend (top-left inside the frame, below the line labels)
    ctx.font = font(10.5);
    let ly = box.y + 14 + 3 * 12 + 4;
    for (const { p } of curves) {
      ctx.fillStyle = modelColorFor(p.spec.color_index, th);
      ctx.fillRect(box.x + 8, ly - 4, 12, 3);
      ctx.fillStyle = th.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(p.spec.name, box.x + 25, ly - 2.5);
      ly += 14;
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [zoomLayout, zoomW, th, threshold, activeChannel, presets, lineName, showOH, redshift, estimate]);

  // hover crosshair overlay
  useEffect(() => {
    const c = zoomOverlay.current;
    const L = zoomLayout;
    if (!c || !L) return;
    const ctx = setupCanvas(c, zoomW, ZOOM_H, null);
    if (!ctx || hoverFreq == null) return;
    const { box, xOf, chanOf, lo, chw, yOf, lim } = L;
    const k = chanOf(hoverFreq);
    const x1 = xOf(lo + k * chw);
    const x2 = Math.max(x1 + 1, xOf(lo + (k + 1) * chw));
    ctx.fillStyle = th.gridMinor;
    ctx.fillRect(x1, box.y, x2 - x1, box.h);
    const x = crisp(xOf(hoverFreq));
    ctx.strokeStyle = th.ink;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    line(ctx, x, box.y, x, box.y + box.h);
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
    for (const { p } of L.curves) {
      const v = fluxAt(p, hoverFreq);
      if (!(v >= lim.floor)) continue;
      const y = yOf(v);
      ctx.fillStyle = modelColorFor(p.spec.color_index, th);
      ctx.strokeStyle = th.bg;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(xOf(hoverFreq), y, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.strokeStyle = th.muted;
      ctx.globalAlpha = 0.4;
      ctx.setLineDash([2, 3]);
      line(ctx, box.x, crisp(y), box.x + box.w, crisp(y));
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }
  }, [hoverFreq, zoomLayout, zoomW, th]);

  const zoomFreqFromEvent = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const L = zoomLayout;
    if (!L) return null;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    if (x < L.box.x || x > L.box.x + L.box.w) return null;
    return L.fOf(x);
  };

  const hover = (() => {
    const L = zoomLayout;
    if (!L || hoverFreq == null) return null;
    const centre = (L.lo + L.hi) / 2;
    return {
      f: hoverFreq,
      dv: (C_KMS * (centre - hoverFreq)) / centre,
      cz: (C_KMS * (restFreq - hoverFreq)) / restFreq,
      ch: L.chanOf(hoverFreq),
      fluxes: L.curves.map(({ p }) => ({ name: p.spec.name, color: modelColorFor(p.spec.color_index, th), v: fluxAt(p, hoverFreq) })),
    };
  })();

  const g = estimate?.grid;
  const nOut = g ? (g.n_output_channels ?? g.n_channels) : 0;
  const outChw = g ? (g.output_channel_width_mhz ?? g.channel_width_mhz) : 0;
  const chanVel = g ? (C_KMS * outChw) / g.mean_freq_mhz : 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <div className="toolbar" style={{ justifyContent: "space-between" }}>
        <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
          {g ? (
            <>
              <b style={{ color: "var(--ink)" }}>
                {g.band_edges_mhz[0].toFixed(3)}–{g.band_edges_mhz[1].toFixed(3)} MHz
              </b>{" "}
              · {nOut} {nOut !== g.n_channels ? "output " : ""}channels of {Number((outChw * 1000).toPrecision(4))} kHz ({chanVel.toPrecision(3)} km/s)
              {nOut !== g.n_channels ? ` (from ${g.n_channels} MS ch)` : ""}
              · per-channel rms {fmtJy(chanRms, "/beam")}
            </>
          ) : "Computing spectral grid…"}
        </span>
        <span className="toolbar-group">
          <label style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 12 }}>
            <input type="checkbox" checked={showOH} onChange={(e) => setShowOH(e.target.checked)} /> Show OH lines
          </label>
          <button className="btn btn-sm" onClick={() => downloadCanvasPng(topCanvas.current, "skasim-spectrum-coverage.png")}>
            PNG (coverage)
          </button>
          <button className="btn btn-sm" disabled={!estimate} onClick={() => downloadCanvasPng(zoomCanvas.current, "skasim-observing-band.png")}>
            PNG (band)
          </button>
        </span>
      </div>

      <div className="plot-card">
        <div className="plot-card-head">
          <span>Receiver coverage &amp; observed band</span>
          <span className="section-summary">apparent flux after the primary beam · log–log</span>
        </div>
        <div className="plot-canvas-wrap" ref={topWrap}>
          <canvas
            ref={topCanvas}
            aria-label="Receiver coverage, draggable and resizable observed band and full-band apparent spectra"
            style={{ touchAction: "none" }}
            onPointerDown={(e) => topPointer(e, "down")}
            onPointerMove={(e) => topPointer(e, "move")}
            onPointerUp={(e) => topPointer(e, "up")}
            onPointerCancel={(e) => topPointer(e, "up")}
            onPointerLeave={() => {
              if (!dragRef.current) {
                setHoverZone(null);
                setDragTip(null);
              }
            }}
          />
          {dragTip && (
            <span
              className="band-drag-tip mono"
              style={{
                left: Math.max(4, Math.min(topW - 250, dragTip.x - 120)),
                top: Math.max(0, topLayout.obsTop - 30),
              }}
            >
              [{dragTip.text}]
            </span>
          )}
        </div>
      </div>

      <div className="plot-card">
        <div className="plot-card-head">
          <span>Observed band</span>
          {estimate && (
            <span className="section-summary">
              {nOut} {g && nOut !== g.n_channels ? "output " : ""}channels · {activeChannel != null ? `Sky ch ${activeChannel + 1}` : "Sky: continuum"}
            </span>
          )}
        </div>
        <div className="plot-canvas-wrap" ref={zoomWrap}>
          {estimate ? (
            <>
              <canvas
                ref={zoomCanvas}
                aria-label="Observing band with channel centres, line frequencies, radio velocity and apparent flux"
                style={{ cursor: "crosshair" }}
                onMouseMove={(e) => setHoverFreq(zoomFreqFromEvent(e))}
                onMouseLeave={() => setHoverFreq(null)}
                onClick={(e) => {
                  const f = zoomFreqFromEvent(e);
                  if (f != null && zoomLayout) onSelectChannel(zoomLayout.chanOf(f));
                }}
              />
              <canvas ref={zoomOverlay} className="overlay" />
            </>
          ) : (
            <span className="section-summary">Computing observing band…</span>
          )}
        </div>
        <div className="hover-readout">
          {hover ? (
            <>
              <span>ν = <b className="mono">{hover.f.toFixed(4)} MHz</b></span>
              <span>Δv = <b className="mono">{hover.dv >= 0 ? "+" : "−"}{Math.abs(hover.dv).toFixed(1)} km/s</b></span>
              <span>v<sub>radio</sub>({lineName}) = <b className="mono">{hover.cz.toFixed(0)} km/s</b></span>
              <span>ch <b className="mono">{hover.ch + 1}/{zoomLayout?.n}</b></span>
              {hover.fluxes.map((fl) => (
                <span key={fl.name}>
                  <i className="sw" style={{ background: fl.color }} />
                  {fl.name}: <b className="mono">{Number.isFinite(fl.v) && fl.v > 0 ? fmtJy(fl.v) : "—"}</b>
                </span>
              ))}
            </>
          ) : (
            <span>Hover the band to read frequency, velocity and model fluxes · click to send that channel to Sky preview</span>
          )}
        </div>
      </div>
    </div>
  );
}
