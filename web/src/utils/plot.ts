/* Shared helpers for theme-aware, publication-style canvas figures. */

import { useLayoutEffect, useState, type RefObject } from "react";

export type Theme = "light" | "dark";

export interface PlotTheme {
  bg: string;
  frame: string;
  ink: string;
  muted: string;
  grid: string;
  gridMinor: string;
  primary: string;
  primaryFill: string;
  secondary: string;
  tertiary: string;
  amber: string;
  amberFill: string;
  red: string;
  redFill: string;
  green: string;
  models: string[];
}

const LIGHT: PlotTheme = {
  bg: "#ffffff",
  frame: "#334155",
  ink: "#1e293b",
  muted: "#64748b",
  grid: "rgba(100,116,139,0.18)",
  gridMinor: "rgba(100,116,139,0.07)",
  primary: "#1a2250",
  primaryFill: "rgba(26,34,80,0.10)",
  secondary: "#e8692a",
  tertiary: "#7c3aed",
  amber: "#b45309",
  amberFill: "rgba(245,158,11,0.22)",
  red: "#b91c1c",
  redFill: "rgba(185,28,28,0.08)",
  green: "#15803d",
  models: ["#0284c7", "#db2777", "#16a34a", "#d97706", "#7c3aed", "#e11d48"],
};

const DARK: PlotTheme = {
  bg: "#131822",
  frame: "#cbd5e1",
  ink: "#e2e8f0",
  muted: "#94a3b8",
  grid: "rgba(148,163,184,0.16)",
  gridMinor: "rgba(148,163,184,0.06)",
  primary: "#8db4ee",
  primaryFill: "rgba(141,180,238,0.14)",
  secondary: "#fb923c",
  tertiary: "#c4b5fd",
  amber: "#fbbf24",
  amberFill: "rgba(251,191,36,0.24)",
  red: "#f87171",
  redFill: "rgba(248,113,113,0.10)",
  green: "#4ade80",
  models: ["#38bdf8", "#f472b6", "#4ade80", "#fbbf24", "#a78bfa", "#fb7185"],
};

export function plotTheme(theme: Theme): PlotTheme {
  return theme === "dark" ? DARK : LIGHT;
}

export function modelColorFor(index: number, th: PlotTheme): string {
  const n = th.models.length;
  return th.models[((index % n) + n) % n];
}

export const FONT_FAMILY =
  '"Inter Variable", Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';

export function font(size: number, weight: number | string = 400): string {
  return `${weight} ${size}px ${FONT_FAMILY}`;
}

/** Track an element's content width (CSS px) with a ResizeObserver. */
export function useElementWidth(ref: RefObject<HTMLElement | null>, fallback = 480): number {
  const [width, setWidth] = useState(fallback);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const initial = Math.floor(el.clientWidth);
    if (initial > 0) setWidth(initial);
    const ro = new ResizeObserver((entries) => {
      const w = Math.floor(entries[0].contentRect.width);
      if (w > 0) setWidth((prev) => (Math.abs(prev - w) >= 1 ? w : prev));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return width;
}

/** Track an element's content box (CSS px) with a ResizeObserver. */
export function useElementSize(
  ref: RefObject<HTMLElement | null>,
  fallback: { width: number; height: number } = { width: 420, height: 300 },
): { width: number; height: number } {
  const [size, setSize] = useState(fallback);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = (w: number, h: number) => {
      const width = Math.floor(w);
      const height = Math.floor(h);
      if (width <= 0 || height <= 0) return;
      setSize((prev) => (Math.abs(prev.width - width) >= 1 || Math.abs(prev.height - height) >= 1 ? { width, height } : prev));
    };
    update(el.clientWidth, el.clientHeight);
    const ro = new ResizeObserver((entries) => {
      const r = entries[0].contentRect;
      update(r.width, r.height);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return size;
}

/** Size a canvas for the device pixel ratio, fill its background, return a CSS-px context. */
export function setupCanvas(
  canvas: HTMLCanvasElement,
  width: number,
  height: number,
  background: string | null,
): CanvasRenderingContext2D | null {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(width * dpr));
  canvas.height = Math.max(1, Math.round(height * dpr));
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (background) {
    ctx.fillStyle = background;
    ctx.fillRect(0, 0, width, height);
  } else {
    ctx.clearRect(0, 0, width, height);
  }
  ctx.lineCap = "butt";
  ctx.lineJoin = "round";
  return ctx;
}

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** "Nice" tick step (1, 2, 2.5, 5 × 10^k) for roughly n intervals. */
export function niceStep(range: number, n: number): number {
  const raw = Math.abs(range) / Math.max(1, n);
  if (!(raw > 0) || !Number.isFinite(raw)) return 1;
  const p = 10 ** Math.floor(Math.log10(raw));
  const f = raw / p;
  return (f < 1.5 ? 1 : f < 2.25 ? 2 : f < 3.5 ? 2.5 : f < 7.5 ? 5 : 10) * p;
}

export function niceTicks(lo: number, hi: number, n = 5): number[] {
  const a = Math.min(lo, hi);
  const b = Math.max(lo, hi);
  const step = niceStep(b - a, n);
  const out: number[] = [];
  const start = Math.ceil(a / step - 1e-9) * step;
  for (let v = start; v <= b + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

export function fmtTick(v: number, step?: number): string {
  if (v === 0) return "0";
  const s = Math.abs(step ?? v);
  let decimals = Math.max(0, -Math.floor(Math.log10(s) + 1e-9));
  // 2.5 × 10^k steps need one more digit than their decade
  while (decimals < 8 && Math.abs(s * 10 ** decimals - Math.round(s * 10 ** decimals)) > 1e-6) decimals++;
  return v.toFixed(decimals).replace(/^-/, "−");
}

/** Compact flux label for log axes: 1 µJy, 10 µJy, 100 mJy, 1 Jy… */
export function fmtJyCompact(v: number): string {
  if (!(v > 0) || !Number.isFinite(v)) return "0";
  const units: Array<[number, string]> = [
    [1, "Jy"],
    [1e-3, "mJy"],
    [1e-6, "µJy"],
    [1e-9, "nJy"],
  ];
  for (const [f, u] of units) {
    if (v >= f * 0.9999) return `${Number((v / f).toPrecision(3))} ${u}`;
  }
  return `${Number((v / 1e-9).toPrecision(3))} nJy`;
}

export function crisp(v: number): number {
  return Math.round(v) + 0.5;
}

export function line(ctx: CanvasRenderingContext2D, x1: number, y1: number, x2: number, y2: number): void {
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

export function drawFrame(ctx: CanvasRenderingContext2D, box: Box, th: PlotTheme): void {
  ctx.save();
  ctx.setLineDash([]);
  ctx.strokeStyle = th.frame;
  ctx.lineWidth = 1;
  ctx.strokeRect(crisp(box.x), crisp(box.y), Math.round(box.w), Math.round(box.h));
  ctx.restore();
}

export interface Tick {
  pos: number;
  label?: string;
  minor?: boolean;
}

interface AxisOpts {
  grid?: boolean;
  title?: string;
  /** draw labels on the opposite side (top for x, right for y) */
  opposite?: boolean;
  tickLen?: number;
  labelColor?: string;
}

/** Ticks + optional gridlines along the x axis of a box. `pos` is a canvas x coordinate. */
export function drawXAxis(ctx: CanvasRenderingContext2D, box: Box, ticks: Tick[], th: PlotTheme, opts: AxisOpts = {}): void {
  const { grid = true, title, opposite = false, tickLen = 5 } = opts;
  ctx.save();
  ctx.setLineDash([]);
  const yEdge = opposite ? box.y : box.y + box.h;
  const dir = opposite ? -1 : 1;
  for (const t of ticks) {
    if (t.pos < box.x - 0.5 || t.pos > box.x + box.w + 0.5) continue;
    const x = crisp(t.pos);
    if (grid) {
      ctx.strokeStyle = t.minor ? th.gridMinor : th.grid;
      ctx.lineWidth = 1;
      line(ctx, x, box.y, x, box.y + box.h);
    }
    ctx.strokeStyle = th.frame;
    ctx.lineWidth = 1;
    const len = t.minor ? tickLen * 0.55 : tickLen;
    line(ctx, x, yEdge, x, yEdge + dir * len);
    if (t.label && !t.minor) {
      ctx.fillStyle = opts.labelColor ?? th.ink;
      ctx.font = font(10.5);
      ctx.textAlign = "center";
      ctx.textBaseline = opposite ? "bottom" : "top";
      ctx.fillText(t.label, t.pos, yEdge + dir * (tickLen + 3));
    }
  }
  if (title) {
    ctx.fillStyle = th.ink;
    ctx.font = font(11.5, 600);
    ctx.textAlign = "center";
    ctx.textBaseline = opposite ? "bottom" : "top";
    ctx.fillText(title, box.x + box.w / 2, yEdge + dir * (tickLen + 18));
  }
  ctx.restore();
}

/** Ticks + optional gridlines along the y axis of a box. `pos` is a canvas y coordinate. */
export function drawYAxis(ctx: CanvasRenderingContext2D, box: Box, ticks: Tick[], th: PlotTheme, opts: AxisOpts = {}): void {
  const { grid = true, title, opposite = false, tickLen = 5 } = opts;
  ctx.save();
  ctx.setLineDash([]);
  const xEdge = opposite ? box.x + box.w : box.x;
  const dir = opposite ? 1 : -1;
  let maxLabel = 0;
  ctx.font = font(10.5);
  for (const t of ticks) {
    if (t.pos < box.y - 0.5 || t.pos > box.y + box.h + 0.5) continue;
    const y = crisp(t.pos);
    if (grid) {
      ctx.strokeStyle = t.minor ? th.gridMinor : th.grid;
      ctx.lineWidth = 1;
      line(ctx, box.x, y, box.x + box.w, y);
    }
    ctx.strokeStyle = th.frame;
    const len = t.minor ? tickLen * 0.55 : tickLen;
    line(ctx, xEdge, y, xEdge + dir * len, y);
    if (t.label && !t.minor) {
      ctx.fillStyle = opts.labelColor ?? th.ink;
      ctx.textAlign = opposite ? "left" : "right";
      ctx.textBaseline = "middle";
      ctx.fillText(t.label, xEdge + dir * (tickLen + 3), t.pos);
      maxLabel = Math.max(maxLabel, ctx.measureText(t.label).width);
    }
  }
  if (title) {
    ctx.save();
    ctx.fillStyle = th.ink;
    ctx.font = font(11.5, 600);
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    const tx = xEdge + dir * (tickLen + 7 + maxLabel);
    ctx.translate(tx, box.y + box.h / 2);
    ctx.rotate(opposite ? Math.PI / 2 : -Math.PI / 2);
    ctx.fillText(title, 0, 0);
    ctx.restore();
  }
  ctx.restore();
}

export type LegendKind = "line" | "dash" | "dot" | "box" | "fill" | "marker" | "ring";

export interface LegendItem {
  label: string;
  color: string;
  kind: LegendKind;
  fill?: string;
}

/** Width of the sample drawn before a legend label. */
const SWATCH_W = 20;

function drawLegendItem(ctx: CanvasRenderingContext2D, it: LegendItem, x0: number, cy: number, th: PlotTheme): void {
  ctx.strokeStyle = it.color;
  ctx.fillStyle = it.fill ?? it.color;
  ctx.lineWidth = 2;
  ctx.setLineDash(it.kind === "dash" ? [5, 3] : it.kind === "dot" ? [1.5, 2.5] : []);
  if (it.kind === "box" || it.kind === "fill") {
    ctx.fillRect(x0 + 3, cy - 4.5, SWATCH_W - 6, 9);
    if (it.kind === "fill") {
      ctx.lineWidth = 1;
      ctx.strokeRect(x0 + 3.5, cy - 4, SWATCH_W - 7, 8);
    }
  } else if (it.kind === "marker") {
    ctx.beginPath();
    ctx.arc(x0 + SWATCH_W / 2, cy, 3.5, 0, Math.PI * 2);
    ctx.fill();
  } else if (it.kind === "ring") {
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.arc(x0 + SWATCH_W / 2, cy, 3.5, 0, Math.PI * 2);
    ctx.stroke();
  } else {
    line(ctx, x0, cy, x0 + SWATCH_W, cy);
  }
  ctx.setLineDash([]);
  ctx.fillStyle = th.ink;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(it.label, x0 + SWATCH_W + 6, cy);
}

/** Unframed legend in rows of width `maxW`, for plots without a free corner. Returns its height. */
export function drawLegendRows(
  ctx: CanvasRenderingContext2D, x: number, y: number, maxW: number, items: LegendItem[], th: PlotTheme,
): number {
  const rowH = 16;
  ctx.save();
  ctx.font = font(10.5);
  let cx = 0;
  let row = 0;
  for (const it of items) {
    const w = SWATCH_W + 6 + ctx.measureText(it.label).width;
    if (cx > 0 && cx + w > maxW) {
      cx = 0;
      row++;
    }
    drawLegendItem(ctx, it, x + cx, y + row * rowH + rowH / 2, th);
    cx += w + 14;
  }
  ctx.restore();
  return (row + 1) * rowH;
}

/** Framed legend box anchored at a corner of `box`. */
export function drawLegend(
  ctx: CanvasRenderingContext2D,
  box: Box,
  items: LegendItem[],
  th: PlotTheme,
  corner: "tr" | "tl" | "br" | "bl" = "tr",
): void {
  if (!items.length) return;
  ctx.save();
  ctx.font = font(10.5);
  const rowH = 15;
  const pad = 6;
  const textW = Math.max(...items.map((i) => ctx.measureText(i.label).width));
  const w = pad * 2 + SWATCH_W + 6 + textW;
  const h = pad * 2 + rowH * items.length - 3;
  const x = corner.endsWith("r") ? box.x + box.w - w - 6 : box.x + 6;
  const y = corner.startsWith("t") ? box.y + 6 : box.y + box.h - h - 6;
  ctx.globalAlpha = 0.92;
  ctx.fillStyle = th.bg;
  ctx.fillRect(x, y, w, h);
  ctx.globalAlpha = 1;
  ctx.strokeStyle = th.grid;
  ctx.lineWidth = 1;
  ctx.strokeRect(crisp(x), crisp(y), Math.round(w), Math.round(h));
  items.forEach((it, i) => drawLegendItem(ctx, it, x + pad, y + pad + i * rowH + 5, th));
  ctx.restore();
}

/** Title (bold) + optional subtitle (muted) drawn above a plot box. */
export function drawTitle(ctx: CanvasRenderingContext2D, x: number, y: number, title: string, th: PlotTheme, subtitle?: string): void {
  ctx.save();
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillStyle = th.ink;
  ctx.font = font(12, 700);
  ctx.fillText(title, x, y);
  if (subtitle) {
    const tw = ctx.measureText(title).width;
    ctx.font = font(10.5);
    ctx.fillStyle = th.muted;
    ctx.fillText(subtitle, x + tw + 8, y);
  }
  ctx.restore();
}

/** Decade ticks (+ 2..9 minor ticks) for a log10 axis spanning [logLo, logHi]. */
export function logTicks(
  logLo: number,
  logHi: number,
  toPos: (logV: number) => number,
  label: (v: number) => string,
): Tick[] {
  const ticks: Tick[] = [];
  const decades = logHi - logLo;
  const labelEvery = decades > 8 ? 2 : 1;
  for (let p = Math.floor(logLo); p <= Math.ceil(logHi); p++) {
    if (p >= logLo - 1e-9 && p <= logHi + 1e-9) {
      ticks.push({ pos: toPos(p), label: (p - Math.floor(logLo)) % labelEvery === 0 ? label(10 ** p) : undefined });
    }
    if (decades <= 6) {
      for (let m = 2; m <= 9; m++) {
        const lv = p + Math.log10(m);
        if (lv > logLo && lv < logHi) ticks.push({ pos: toPos(lv), minor: true });
      }
    }
  }
  return ticks;
}

/** Greedy horizontal label de-collision: returns a row index (or -1 to skip) per label. */
export function assignLabelRows(items: Array<{ x: number; width: number }>, maxRows: number, gap = 6): number[] {
  const order = items.map((it, i) => ({ ...it, i })).sort((a, b) => a.x - b.x);
  const rowEnd: number[] = new Array(maxRows).fill(-Infinity);
  const rows = new Array(items.length).fill(-1);
  for (const it of order) {
    const r = rowEnd.findIndex((end) => it.x >= end + gap);
    if (r >= 0) {
      rows[it.i] = r;
      rowEnd[r] = it.x + it.width;
    }
  }
  return rows;
}
