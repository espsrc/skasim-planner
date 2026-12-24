import { useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent } from "react";
import type { EstimateResponse, PsfResponse, TelescopeInfo, UvResponse } from "../../api/client";
import { downloadCanvasPng } from "../../utils/canvasExport";
import type { ArrayView, PsfScale } from "../../utils/session";
import { INFERNO_LUT, lutIndex, renderWithTransfer } from "../../utils/colormaps";
import { contourPath, strokeWithHalo } from "../../utils/contours";
import { fmtAngleArcsec, fmtFreq, fmtLambda, fmtLength } from "../../utils/format";
import { activeBaselineRange, observatoryOf, parseUvCut, stationKindLabel, stationNoun, type UvCut } from "../../utils/planner";
import { PlotEmpty } from "../PlotEmpty";
import { UvRangeSlider } from "../UvRangeSlider";
import { RobustSliderScale } from "../SliderTicks";
import type { UvRange } from "../../utils/uvRange";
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
  useElementSize,
  type Box,
  type LegendItem,
  type PlotTheme,
  type Theme,
  type Tick,
} from "../../utils/plot";


interface Props {
  telescope: TelescopeInfo | null;
  psf: PsfResponse | null;
  uv: UvResponse | null;
  estimate: EstimateResponse | null;
  /** Why there is no PSF and uv coverage (shown when they are null). */
  missing: string;
  robust: number;
  exact: boolean;
  theme: Theme;
  onRobustChange: (r: number) => void;
  onExactChange: (exact: boolean) => void;
  /** 0-based indices into telescope.e / telescope.n that are flagged (excluded). */
  flaggedStations: number[];
  onFlaggedChange: (next: number[]) => void;
  /** 0-based indices of stations without a receiver in the selected band (not user-toggleable). */
  bandExcludedStations?: number[];
  /** WSClean extra flags of the active pass (source of -minuv-l / -maxuv-l). */
  extraFlagsForPass: string;
  onUvCutChange: (minUvLambda: number | null, maxUvLambda: number | null) => void;
  /** When set, the uv-range slider is disabled with this explanation. */
  uvCutDisabledReason?: string | null;
  /** Why the Briggs slider has no effect on the active pass (null: it has). */
  robustDisabledReason?: string | null;
  /** uv-range slider track ends (shared with the Imaging passes slider); null while unknown. */
  uvRange: UvRange | null;
  /** PSF scale, station-layout and uv zoom. Held by the App, which also resets the zooms when
   * the telescope or band changes, so they survive tab switches and are saved in a session. */
  view: ArrayView;
  onViewChange: (patch: Partial<ArrayView>) => void;
}

const NO_STATIONS: number[] = [];

const C_M_S = 299792458;
const HIT_RADIUS_PX = 10;
const MIN_ACTIVE = 2;
/** Closest station-layout zoom (half-width, metres). */
const MIN_SPAN_M = 150;
/** Plot margins of the station layout (shared with the HTML zoom overlay). */
const LAYOUT_MARGINS = { l: 56, r: 12, t: 8, b: 42 };

/** Station markers: navy/cyan SKA, magenta MeerKAT, muted dark-red flagged, grey hollow band-excluded. */
const STATION_COLORS: Record<Theme, { ska: string; meerkat: string; flagged: string; hover: string; excluded: string }> = {
  light: { ska: "#1b2451", meerkat: "#c026d3", flagged: "rgba(153,27,27,0.8)", hover: "#0284c7", excluded: "rgba(100,116,139,0.6)" },
  dark: { ska: "#22d3ee", meerkat: "#e879f9", flagged: "rgba(248,113,113,0.75)", hover: "#fbbf24", excluded: "rgba(148,163,184,0.55)" },
};

interface StationGeom {
  cx: number;
  cy: number;
  scale: number;
  box: Box;
}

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

/** PSF image to draw: the finer display resampling when the server sends one, else the
 * measurement-grid crop (both cover the same field, peak at index floor(size / 2)). */
function decodePsf(psf: PsfResponse): { data: Float32Array; size: number; cell: number } {
  const fine = psf.display_image_b64 && psf.display_size && psf.display_cell_arcsec;
  const bin = atob(fine ? psf.display_image_b64! : psf.image_b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return {
    data: new Float32Array(bytes.buffer),
    size: fine ? psf.display_size! : psf.size,
    cell: fine ? psf.display_cell_arcsec! : psf.cell_arcsec,
  };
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
  missing,
  robust,
  exact,
  theme,
  onRobustChange,
  onExactChange,
  flaggedStations,
  onFlaggedChange,
  bandExcludedStations = NO_STATIONS,
  extraFlagsForPass,
  onUvCutChange,
  uvCutDisabledReason = null,
  robustDisabledReason = null,
  uvRange,
  view,
  onViewChange,
}: Props) {
  const { layoutSpan, psfScale, uvSpan } = view;
  const setLayoutSpan = (layout: ArrayView["layoutSpan"]) => onViewChange({ layoutSpan: layout });
  const setPsfScale = (scale: ArrayView["psfScale"]) => onViewChange({ psfScale: scale });
  const setUvSpan = (uvZoom: ArrayView["uvSpan"]) => onViewChange({ uvSpan: uvZoom });
  const [hoverStation, setHoverStation] = useState<{ idx: number; group: number[]; x: number; y: number } | null>(null);
  const [flagNote, setFlagNote] = useState<string | null>(null);
  const stationGeom = useRef<StationGeom | null>(null);
  const hoverIdx = hoverStation?.idx ?? null;
  useEffect(() => {
    if (!flagNote) return;
    const t = window.setTimeout(() => setFlagNote(null), 6000);
    return () => window.clearTimeout(t);
  }, [flagNote]);
  const [robustDraft, setRobustDraft] = useState<number | null>(null);
  const robustTimerRef = useRef<number | undefined>(undefined);
  const [uvCutDraft, setUvCutDraft] = useState<UvCut | null>(null);
  const uvIdMapRef = useRef(new WeakMap<UvResponse, number>());
  const nextUvIdRef = useRef(1);
  const uvScatterCacheRef = useRef<{
    canvas: HTMLCanvasElement;
    key: string;
    outsideUv: number;
  } | null>(null);
  const psfOffCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const psfImgDataRef = useRef<ImageData | undefined>(undefined);

  useEffect(() => {
    setRobustDraft(null);
  }, [robust]);
  useEffect(() => () => window.clearTimeout(robustTimerRef.current), []);

  const shownRobust = robustDraft ?? robust;
  const commitRobustNow = () => {
    window.clearTimeout(robustTimerRef.current);
    if (robustDraft != null && robustDraft !== robust) {
      onRobustChange(robustDraft);
    }
  };
  const arrCanvas = useRef<HTMLCanvasElement>(null);
  const uvCanvas = useRef<HTMLCanvasElement>(null);
  const psfCanvas = useRef<HTMLCanvasElement>(null);
  const cutsCanvas = useRef<HTMLCanvasElement>(null);
  const arrWrap = useRef<HTMLDivElement>(null);
  const uvWrap = useRef<HTMLDivElement>(null);
  const psfWrap = useRef<HTMLDivElement>(null);
  const cutsWrap = useRef<HTMLDivElement>(null);
  const arrSize = useElementSize(arrWrap);
  const uvSize = useElementSize(uvWrap);
  const psfSize = useElementSize(psfWrap);
  const cutsSize = useElementSize(cutsWrap);
  const th: PlotTheme = plotTheme(theme);
  const stationColors = STATION_COLORS[theme];

  const freqMhz = estimate?.grid.mean_freq_mhz ?? (uv?.subband_freqs_mhz.length
    ? uv.subband_freqs_mhz.reduce((a, b) => a + b, 0) / uv.subband_freqs_mhz.length
    : 0);
  const maxUvFreqMhz = Math.max(0, ...(uv?.subband_freqs_mhz ?? []));
  const psfImg = useMemo(() => (psf ? decodePsf(psf) : null), [psf]);
  const nStations = telescope?.e.length ?? telescope?.n_stations ?? 0;
  const flaggedSet = useMemo(
    () => new Set(flaggedStations.filter((i) => Number.isInteger(i) && i >= 0 && i < nStations)),
    [flaggedStations, nStations],
  );
  // Stations without a receiver in the selected band (e.g. MeerKAT in SKA-MID Bands 3–5b).
  const bandSet = useMemo(
    () => new Set(bandExcludedStations.filter((i) => Number.isInteger(i) && i >= 0 && i < nStations)),
    [bandExcludedStations, nStations],
  );
  const inactiveCount = (flags: Set<number>) => {
    let n = bandSet.size;
    for (const i of flags) if (!bandSet.has(i)) n++;
    return n;
  };
  const nFlaggedOnly = [...flaggedSet].filter((i) => !bandSet.has(i)).length;
  const nActive = nStations - inactiveCount(flaggedSet);
  const nBaselines = (nActive * (nActive - 1)) / 2;
  const types = telescope?.station_types ?? null;
  const meerkatIdx = useMemo(
    () => (types ? [...types].flatMap((t, i) => (t === "M" ? [i] : [])) : []),
    [types],
  );
  const unit = stationNoun(telescope);
  const stationKind = (i: number) => stationKindLabel(telescope, i);
  // Mixed SKA + MeerKAT arrays (SKA-MID AA*, AA4) get a two-entry legend.
  const mixedMeerKat = !!telescope && observatoryOf(telescope) === "SKA-MID" && meerkatIdx.length > 0 &&
    meerkatIdx.length < (telescope.e.length || 0);

  // Exact shortest / longest baseline of the active array for the station-layout header.
  // N ≤ 512 stations → ≤ 130k pairs: well under a millisecond.
  const activeBaselines = useMemo<{ bminM: number; bmaxM: number } | null>(
    () => activeBaselineRange(telescope, (i) => flaggedSet.has(i) || bandSet.has(i)),
    [telescope, flaggedSet, bandSet],
  );
  const activeBmaxM = activeBaselines?.bmaxM ?? uv?.bmax_m ?? telescope?.bmax_m ?? 0;
  const activeBminM = activeBaselines?.bminM ?? uv?.bmin_m ?? telescope?.bmin_m ?? 0;
  // Match the baseline and frequency to the samples on screen, including while flags reload.
  const uvCircleLam = uv ? ((uv.bmax_m ?? activeBmaxM) * maxUvFreqMhz * 1e6) / C_M_S : 0;
  const fullBmaxM = useMemo(
    () => activeBaselineRange(telescope, () => false)?.bmaxM ?? telescope?.bmax_m ?? 0,
    [telescope],
  );

  // ---- station-layout zoom: Full / Core presets plus ×2 steps and wheel zoom ----
  const layoutRadii = useMemo(() => {
    if (!telescope || !telescope.e.length) return { fullR: 1000, coreR: 400 };
    const radii = telescope.e.map((ev, i) => Math.hypot(ev, telescope.n[i]));
    const sorted = [...radii].sort((a, b) => a - b);
    const fullR = Math.max(sorted[sorted.length - 1], 100) * 1.06;
    const coreR = Math.min(fullR, Math.max(400, (sorted[Math.floor(sorted.length * 0.6)] ?? 400) * 1.3));
    return { fullR, coreR };
  }, [telescope]);
  const presetR = layoutSpan === "core" ? layoutRadii.coreR : layoutRadii.fullR;
  // Presets snap the frame to a nice tick; numeric spans are shown exactly.
  const layoutR = typeof layoutSpan === "number"
    ? Math.min(layoutRadii.fullR, Math.max(MIN_SPAN_M, layoutSpan))
    : Math.ceil(presetR / niceStep(presetR, 4)) * niceStep(presetR, 4);
  const zoomLayout = (factor: number) => {
    const next = layoutR * factor;
    if (next >= layoutRadii.fullR * 0.999) setLayoutSpan("full");
    else setLayoutSpan(Math.max(MIN_SPAN_M, next));
  };
  const layoutZoomRef = useRef(zoomLayout);
  layoutZoomRef.current = zoomLayout;
  useEffect(() => {
    const c = arrCanvas.current;
    if (!c) return;
    const onWheel = (e: WheelEvent) => {
      if (e.deltaY === 0) return;
      e.preventDefault();
      layoutZoomRef.current(e.deltaY < 0 ? Math.SQRT1_2 : Math.SQRT2);
    };
    c.addEventListener("wheel", onWheel, { passive: false });
    return () => c.removeEventListener("wheel", onWheel);
  }, []);

  // ---- uv-coverage zoom ("full" or explicit half-width in wavelengths) ----
  const fullUvLam = useMemo(() => {
    const raw = Math.max(uv?.umax_lambda ?? 0, uvCircleLam, 1) * 1.06;
    const step = niceStep(raw, 4);
    return Math.ceil(raw / step) * step;
  }, [uv?.umax_lambda, uvCircleLam]);
  const minUvSpanLam = Math.max(10, fullUvLam / 256);
  const currentUvLam = uvSpan === "full" ? fullUvLam : Math.min(fullUvLam, Math.max(minUvSpanLam, uvSpan));
  const zoomUv = (factor: number) => {
    const next = currentUvLam * factor;
    if (next >= fullUvLam * 0.999) setUvSpan("full");
    else setUvSpan(Math.max(minUvSpanLam, next));
  };
  const uvZoomRef = useRef(zoomUv);
  uvZoomRef.current = zoomUv;
  useEffect(() => {
    const c = uvCanvas.current;
    if (!c) return;
    const onWheel = (e: WheelEvent) => {
      if (e.deltaY === 0) return;
      e.preventDefault();
      uvZoomRef.current(e.deltaY < 0 ? Math.SQRT1_2 : Math.SQRT2);
    };
    c.addEventListener("wheel", onWheel, { passive: false });
    return () => c.removeEventListener("wheel", onWheel);
  }, []);

  // ---- flagging actions (always keep ≥ 2 active stations) ----
  const commitFlags = (next: Set<number>, note?: string) => {
    if (nStations - inactiveCount(next) < MIN_ACTIVE) {
      setFlagNote(`At least ${MIN_ACTIVE} ${unit} must remain active.`);
      return;
    }
    setFlagNote(note ?? null);
    onFlaggedChange([...next].sort((a, b) => a - b));
  };
  const toggleStations = (indices: number[]) => {
    const eligible = indices.filter((i) => !bandSet.has(i));
    if (!eligible.length) {
      if (indices.length) setFlagNote(`${stationKind(indices[0])} — no receiver in this band`);
      return;
    }
    const next = new Set(flaggedSet);
    const shouldFlag = eligible.some((i) => !next.has(i));
    for (const i of eligible) {
      if (shouldFlag) next.add(i);
      else next.delete(i);
    }
    const note =
      eligible.length > 1
        ? `${shouldFlag ? "Flagged" : "Unflagged"} ${eligible.length} co-located ${unit} at this site (zoom in to select individually).`
        : undefined;
    commitFlags(next, note);
  };
  const unflagAll = () => commitFlags(new Set());

  /** Nearest in-view station within HIT_RADIUS_PX, plus any co-located stations stacked within 2.5 px. */
  const stationAt = (ev: ReactMouseEvent<HTMLCanvasElement>) => {
    const g = stationGeom.current;
    if (!g || !telescope) return null;
    const rect = ev.currentTarget.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    if (x < g.box.x || x > g.box.x + g.box.w || y < g.box.y || y > g.box.y + g.box.h) return null;
    let best = -1;
    let bestD = HIT_RADIUS_PX;
    for (let i = 0; i < telescope.e.length; i++) {
      const d = Math.hypot(g.cx + telescope.e[i] * g.scale - x, g.cy - telescope.n[i] * g.scale - y);
      if (d <= bestD) {
        bestD = d;
        best = i;
      }
    }
    if (best < 0) return null;
    const bx = g.cx + telescope.e[best] * g.scale;
    const by = g.cy - telescope.n[best] * g.scale;
    const group: number[] = [];
    for (let i = 0; i < telescope.e.length; i++) {
      const px = g.cx + telescope.e[i] * g.scale;
      const py = g.cy - telescope.n[i] * g.scale;
      if (Math.hypot(px - bx, py - by) <= 2.5) group.push(i);
    }
    return { idx: best, group: group.length ? group : [best], x, y };
  };
  /** Keyboard: arrows go from station to station, Enter or space flags the marked one. */
  const onStationKey = (ev: ReactKeyboardEvent<HTMLCanvasElement>) => {
    const g = stationGeom.current;
    if (!g || !telescope || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[ev.key];
    if (step) {
      const n = telescope.e.length;
      let idx = hoverIdx ?? (step > 0 ? -1 : n);
      do idx = (idx + step + n) % n; while (bandSet.has(idx) && bandSet.size < n);
      setHoverStation({
        idx,
        group: [idx],
        x: g.cx + telescope.e[idx] * g.scale,
        y: g.cy - telescope.n[idx] * g.scale,
      });
    } else if (hoverStation && (ev.key === "Enter" || ev.key === " ")) {
      toggleStations(hoverStation.group);
    } else if (hoverStation && ev.key === "Escape") {
      setHoverStation(null);
    } else return;
    ev.preventDefault();
  };
  const hoverInfo = hoverStation && telescope && hoverStation.idx < telescope.e.length
    ? (() => {
        const eligible = hoverStation.group.filter((i) => !bandSet.has(i));
        const nFlaggedInGroup = eligible.filter((i) => flaggedSet.has(i)).length;
        const allExcluded = eligible.length === 0;
        const allFlagged = !allExcluded && nFlaggedInGroup === eligible.length;
        return {
          ...hoverStation,
          kind: stationKind(hoverStation.idx),
          km: Math.hypot(telescope.e[hoverStation.idx], telescope.n[hoverStation.idx]) / 1000,
          flagged: allFlagged,
          nFlaggedInGroup,
          nEligible: eligible.length,
          excluded: allExcluded,
        };
      })()
    : null;
  const arrBox = squareBox(arrSize.width, arrSize.height, LAYOUT_MARGINS);
  const uvBox = squareBox(uvSize.width, uvSize.height, LAYOUT_MARGINS);
  const ha = estimate?.track.ha_hours ?? [];
  const haRange = ha.length ? [Math.min(...ha), Math.max(...ha)] : null;
  const noisePenalty = estimate?.kpis.weighting_factor.value;

  // ---- uv-range cut (-minuv-l / -maxuv-l of the active pass) ----
  const committedUvCut = useMemo(() => parseUvCut(extraFlagsForPass), [extraFlagsForPass]);
  useEffect(() => {
    setUvCutDraft(null);
  }, [extraFlagsForPass]);
  const uvCut = uvCutDraft ?? committedUvCut;
  const lambdaM = freqMhz > 0 ? C_M_S / (freqMhz * 1e6) : 0;

  // 1. Station layout — true 1:1 aspect ratio
  useEffect(() => {
    const c = arrCanvas.current;
    if (!c || !telescope) return;
    const W = arrSize.width;
    const H = arrSize.height;
    const ctx = setupCanvas(c, W, H, th.bg);
    if (!ctx) return;
    const box = squareBox(W, H, LAYOUT_MARGINS);

    const { e, n } = telescope;
    const R = layoutR;
    const scale = box.w / (2 * R);
    const cx = box.x + box.w / 2;
    const cy = box.y + box.h / 2;
    stationGeom.current = { cx, cy, scale, box };

    const axisUnitKm = R >= 1500;
    const axisF = axisUnitKm ? 1000 : 1;
    const Ra = R / axisF;
    drawXAxis(ctx, box, linearTicks(-Ra, Ra, (v) => cx + v * axisF * scale), th, { title: axisUnitKm ? "ΔE (km)" : "ΔE (m)" });
    drawYAxis(ctx, box, linearTicks(-Ra, Ra, (v) => cy - v * axisF * scale), th, { title: axisUnitKm ? "ΔN (km)" : "ΔN (m)" });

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

    const rDot = Math.max(1.8, Math.min(6, (telescope.station_diameters_m[0] / 2) * scale));
    let outside = 0;
    const inView = (px: number, py: number) =>
      px >= box.x - 3 && px <= box.x + box.w + 3 && py >= box.y - 3 && py <= box.y + box.h + 3;
    // band-excluded stations: muted hollow rings underneath everything else
    ctx.strokeStyle = stationColors.excluded;
    ctx.lineWidth = 1.2;
    for (const i of bandSet) {
      const px = cx + e[i] * scale;
      const py = cy - n[i] * scale;
      if (!inView(px, py)) {
        outside++;
        continue;
      }
      ctx.beginPath();
      ctx.arc(px, py, Math.max(2.4, rDot), 0, Math.PI * 2);
      ctx.stroke();
    }
    // active stations, then flagged × markers on top so they stay visible in dense cores
    for (let i = 0; i < e.length; i++) {
      if (flaggedSet.has(i) || bandSet.has(i)) continue;
      const px = cx + e[i] * scale;
      const py = cy - n[i] * scale;
      if (!inView(px, py)) {
        outside++;
        continue;
      }
      ctx.fillStyle = mixedMeerKat && types?.[i] === "M" ? stationColors.meerkat : stationColors.ska;
      ctx.beginPath();
      ctx.arc(px, py, rDot, 0, Math.PI * 2);
      ctx.fill();
    }
    const xr = Math.max(2.5, rDot + 0.5);
    ctx.strokeStyle = stationColors.flagged;
    ctx.lineWidth = 1.5;
    for (const i of flaggedSet) {
      if (bandSet.has(i)) continue;
      const px = cx + e[i] * scale;
      const py = cy - n[i] * scale;
      if (!inView(px, py)) {
        outside++;
        continue;
      }
      line(ctx, px - xr, py - xr, px + xr, py + xr);
      line(ctx, px - xr, py + xr, px + xr, py - xr);
    }
    if (hoverIdx != null && hoverIdx < e.length) {
      const i = hoverIdx;
      const px = cx + e[i] * scale;
      const py = cy - n[i] * scale;
      ctx.strokeStyle = stationColors.hover;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, rDot + 4, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
    drawFrame(ctx, box, th);

    const nMK = meerkatIdx.length;
    const nMKband = meerkatIdx.filter((i) => bandSet.has(i)).length;
    const nMKflag = meerkatIdx.filter((i) => flaggedSet.has(i) && !bandSet.has(i)).length;
    const nSKA = e.length - nMK;
    const nSKAband = bandSet.size - nMKband;
    const nSKAflag = nFlaggedOnly - nMKflag;
    const mkAllExcluded = nMK > 0 && nMKband === nMK;
    const legend: LegendItem[] = mixedMeerKat
      ? [
          { label: `SKA ${unit} (${nSKA - nSKAflag - nSKAband}/${nSKA})`, color: stationColors.ska, kind: "marker" },
          mkAllExcluded
            ? { label: "MeerKAT (excluded in band)", color: stationColors.excluded, kind: "ring" }
            : { label: `MeerKAT (${nMK - nMKflag - nMKband}/${nMK})`, color: stationColors.meerkat, kind: "marker" },
        ]
      : [{ label: `${telescope.label} ${unit} (${e.length - nFlaggedOnly - bandSet.size}/${e.length})`, color: stationColors.ska, kind: "marker" }];
    const otherBand = mixedMeerKat && mkAllExcluded ? bandSet.size - nMK : bandSet.size;
    if (otherBand > 0) legend.push({ label: `no receiver in band (${otherBand})`, color: stationColors.excluded, kind: "ring" });
    if (nFlaggedOnly) legend.push({ label: `flagged (${nFlaggedOnly})`, color: stationColors.flagged, kind: "line" });
    drawLegend(ctx, box, legend, th, "tr");

    // stations outside the current zoom (bottom-right; the zoom controls sit bottom-left)
    if (outside > 0) {
      ctx.font = font(10);
      ctx.textBaseline = "bottom";
      ctx.fillStyle = th.muted;
      ctx.textAlign = "right";
      ctx.fillText(`${outside} outside view`, box.x + box.w - 6, box.y + box.h - 5);
    }
  }, [telescope, layoutR, arrSize, th, stationColors, flaggedSet, bandSet, nFlaggedOnly, meerkatIdx, hoverIdx, unit, types, mixedMeerKat]);

  // 2. uv coverage — 72,000-sample scatter cached on an offscreen bitmap; uvCut overlays in < 0.4 ms
  useEffect(() => {
    const c = uvCanvas.current;
    if (!c || !uv) return;
    const W = uvSize.width;
    const H = uvSize.height;
    if (!(W > 0) || !(H > 0)) return;
    const dpr = window.devicePixelRatio || 1;
    const box = squareBox(W, H, LAYOUT_MARGINS);
    const limLam = currentUvLam;
    const scale = box.w / (2 * limLam);
    const cx = box.x + box.w / 2;
    const cy = box.y + box.h / 2;

    let uvId = uvIdMapRef.current.get(uv);
    if (uvId === undefined) {
      uvId = nextUvIdRef.current++;
      uvIdMapRef.current.set(uv, uvId);
    }
    const cacheKey = `${uvId}|${W}|${H}|${dpr}|${limLam}|${theme}|${uvCircleLam}`;
    let cached = uvScatterCacheRef.current;
    if (!cached || cached.key !== cacheKey) {
      const off = cached?.canvas ?? document.createElement("canvas");
      const octx = setupCanvas(off, W, H, th.bg);
      let outsideUv = 0;
      if (octx) {
        const uvUnitScale = limLam >= 1.5e6 ? 1e6 : limLam >= 1500 ? 1e3 : 1;
        const uvUnitLabel = uvUnitScale === 1e6 ? "Mλ" : uvUnitScale === 1e3 ? "kλ" : "λ";
        const limAxis = limLam / uvUnitScale;
        drawXAxis(octx, box, linearTicks(-limAxis, limAxis, (v) => cx + v * uvUnitScale * scale), th, { title: `u (${uvUnitLabel})` });
        drawYAxis(octx, box, linearTicks(-limAxis, limAxis, (v) => cy - v * uvUnitScale * scale), th, { title: `v (${uvUnitLabel})` });

        octx.save();
        octx.beginPath();
        octx.rect(box.x, box.y, box.w, box.h);
        octx.clip();
        const nPts = uv.u.length;
        const alpha = Math.max(0.08, Math.min(0.55, 2500 / Math.max(1, nPts)));
        octx.fillStyle = theme === "dark" ? `rgba(147,180,255,${alpha})` : `rgba(27,36,81,${alpha})`;
        const sz = nPts > 60000 ? 1 : 1.4;
        for (let i = 0; i < nPts; i++) {
          const uVal = uv.u[i];
          const vVal = uv.v[i];
          if (Math.abs(uVal) > limLam || Math.abs(vVal) > limLam) {
            outsideUv++;
            continue;
          }
          const dx = uVal * scale;
          const dy = vVal * scale;
          octx.fillRect(cx + dx - sz / 2, cy - dy - sz / 2, sz, sz);
          octx.fillRect(cx - dx - sz / 2, cy + dy - sz / 2, sz, sz);
        }
        if (uvCircleLam > 0) {
          octx.strokeStyle = th.red;
          octx.lineWidth = 1.2;
          octx.setLineDash([6, 4]);
          octx.beginPath();
          octx.arc(cx, cy, uvCircleLam * scale, 0, Math.PI * 2);
          octx.stroke();
          octx.setLineDash([]);
        }
        octx.restore();
      }
      cached = { canvas: off, key: cacheKey, outsideUv };
      uvScatterCacheRef.current = cached;
    }

    const ctx = setupCanvas(c, W, H, null);
    if (!ctx) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(cached.canvas, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // uv-range cut: dim the excluded samples and outline the kept annulus
    const rMin = uvCut.min != null ? uvCut.min * scale : null;
    const rMax = uvCut.max != null ? uvCut.max * scale : null;
    if (rMin != null || rMax != null) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(box.x, box.y, box.w, box.h);
      ctx.clip();
      const cutShade = theme === "dark" ? "rgba(12,16,24,0.6)" : "rgba(255,255,255,0.66)";
      const cutTint = theme === "dark" ? "rgba(251,191,36,0.07)" : "rgba(194,120,3,0.06)";
      for (const fill of [cutShade, cutTint]) {
        ctx.fillStyle = fill;
        if (rMin != null) {
          ctx.beginPath();
          ctx.arc(cx, cy, rMin, 0, Math.PI * 2);
          ctx.fill();
        }
        if (rMax != null) {
          ctx.beginPath();
          ctx.rect(box.x, box.y, box.w, box.h);
          ctx.arc(cx, cy, rMax, 0, Math.PI * 2, true);
          ctx.fill("evenodd");
        }
      }
      ctx.strokeStyle = th.amber;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 3]);
      for (const r of [rMin, rMax]) {
        if (r == null) continue;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.restore();
    }
    drawFrame(ctx, box, th);
    const cutLabel = uvCut.min != null || uvCut.max != null
      ? `uv cut ${uvCut.min != null ? fmtLambda(uvCut.min) : "0"} – ${uvCut.max != null ? fmtLambda(uvCut.max) : "∞"}`
      : null;
    drawLegend(
      ctx,
      box,
      [
        { label: "uv samples (± conjugates)", color: th.primary, kind: "marker" },
        ...(uvCircleLam > 0 ? [{
          // Radius at the highest sampled sub-band (the plotted samples' outer limit), not the band edge.
          label: `B_max/λ = ${fmtLambda(uvCircleLam)} (at ${fmtFreq(maxUvFreqMhz)})`,
          color: th.red,
          kind: "dash" as const,
        }] : []),
        ...(cutLabel ? [{ label: cutLabel, color: th.amber, kind: "dash" as const }] : []),
      ],
      th,
      "tr",
    );
    if (cached.outsideUv > 0) {
      ctx.font = font(10);
      ctx.textBaseline = "bottom";
      ctx.fillStyle = th.muted;
      ctx.textAlign = "right";
      ctx.fillText(`${cached.outsideUv.toLocaleString()} outside view`, box.x + box.w - 6, box.y + box.h - 5);
    }
  }, [uv, uvSize, currentUvLam, th, theme, uvCircleLam, maxUvFreqMhz, uvCut]);

  // 3. Synthesised PSF with colour bar, 50% contour and fitted FWHM ellipse
  useEffect(() => {
    const c = psfCanvas.current;
    if (!c || !psf || !psfImg) return;
    const psfData = psfImg.data;
    const W = psfSize.width;
    const H = psfSize.height;
    const ctx = setupCanvas(c, W, H, th.bg);
    if (!ctx) return;
    const sc = PSF_SCALES[psfScale];
    ctx.font = font(10);
    const maxTickW = Math.ceil(Math.max(...sc.ticks.map((tk) => ctx.measureText(tk.label).width)));
    const cbGap = 12;
    const cbW = 13;
    const tickGap = 6;
    const titleGap = 8;
    const titleBand = 14;
    const rightMargin = Math.max(80, cbGap + cbW + tickGap + maxTickW + titleGap + titleBand + 4);
    const box = squareBox(W, H, { l: 56, r: rightMargin, t: 8, b: 42 });
    const N = psfImg.size;
    const pxScale = box.w / N;
    const c0 = Math.floor(N / 2); // peak sample (fftshift convention)
    const px0 = box.x + (c0 + 0.5) * pxScale;
    const py0 = box.y + (c0 + 0.5) * pxScale;
    const arcsecToPx = pxScale / psfImg.cell;

    if (!psfOffCanvasRef.current) psfOffCanvasRef.current = document.createElement("canvas");
    const off = psfOffCanvasRef.current;
    if (off.width !== N || off.height !== N) {
      off.width = N;
      off.height = N;
    }
    const octx = off.getContext("2d");
    if (!octx) return;
    psfImgDataRef.current = renderWithTransfer(psfData, N, sc.t, "inferno", psfImgDataRef.current);
    octx.putImageData(psfImgDataRef.current, 0, 0);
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
    const cbX = box.x + box.w + cbGap;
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
      ctx.fillText(tk.label, cbX + cbW + tickGap, y);
    }
    const titleX = cbX + cbW + tickGap + maxTickW + titleGap;
    ctx.save();
    ctx.translate(titleX, box.y + box.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.font = font(11, 600);
    ctx.fillText(psfScale === "db" ? "10·log₁₀|PSF| (dB)" : "PSF / peak", 0, 0);
    ctx.restore();
  }, [psf, psfImg, psfSize, psfScale, th]);

  // 4. Principal-axis cuts + uv weight distribution
  useEffect(() => {
    const c = cutsCanvas.current;
    if (!c || !psf) return;
    const W = cutsSize.width;
    const H = cutsSize.height;
    const ctx = setupCanvas(c, W, H, th.bg);
    if (!ctx) return;
    const left = 56;
    const right = 12;
    const gap = 58;
    const top1 = 18;
    const h1 = Math.round((H - top1 - gap - 42) * 0.55);
    const box1: Box = { x: left, y: top1, w: W - left - right, h: h1 };
    const box2: Box = { x: left, y: top1 + h1 + gap, w: W - left - right, h: H - (top1 + h1 + gap) - 42 };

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
    // uv-range cut: shade excluded |uv| and mark the cut edges
    const cutK = [
      { v: uvCut.min ?? psf.minuv_lambda ?? null, side: "lo" as const, label: "minuv" },
      { v: uvCut.max ?? psf.maxuv_lambda ?? null, side: "hi" as const, label: "maxuv" },
    ].filter((c): c is { v: number; side: "lo" | "hi"; label: string } => c.v != null && c.v > 0);
    for (const c of cutK) {
      const x = Math.min(box2.x + box2.w, Math.max(box2.x, xL(c.v / 1000)));
      ctx.fillStyle = theme === "dark" ? "rgba(251,191,36,0.10)" : "rgba(194,120,3,0.08)";
      if (c.side === "lo") ctx.fillRect(box2.x, box2.y, x - box2.x, box2.h);
      else ctx.fillRect(x, box2.y, box2.x + box2.w - x, box2.h);
      ctx.strokeStyle = th.amber;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 3]);
      line(ctx, crisp(x), box2.y, crisp(x), box2.y + box2.h);
      ctx.setLineDash([]);
      ctx.fillStyle = th.amber;
      ctx.font = font(10, 600);
      ctx.textBaseline = "top";
      // Label inside the kept region; drop below the top-left legend if they would collide.
      const text = `${c.label} ${fmtLambda(c.v)}`;
      const tw = ctx.measureText(text).width;
      const left = c.side === "lo" ? x + 4 : x - 4 - tw;
      ctx.textAlign = "left";
      ctx.fillText(text, left, box2.y + 4 + (left < box2.x + 150 ? 40 : 0));
    }
    ctx.restore();
    drawFrame(ctx, box2, th);
    drawLegend(
      ctx,
      box2,
      [
        ...(natS.length ? [{ label: "Natural", color: th.muted, kind: "box" as const, fill: theme === "dark" ? "rgba(148,163,184,0.45)" : "rgba(100,116,139,0.4)" }] : []),
        { label: shownRobust >= 2 ? "Imaging (≈ natural)" : `Briggs R = ${shownRobust.toFixed(1)}`, color: th.primary, kind: "box" },
      ],
      th,
      "tl",
    );
  }, [psf, cutsSize, th, theme, shownRobust, uvCut]);

  return (
    <div className="array-tab">
      <div className="array-toolbar">
        <div className="toolbar-cluster">
          <label className="robust-ctl" title={robustDisabledReason ?? "Briggs robust parameter of the active imaging pass"}>
            <span className="toolbar-label">Briggs robust</span>
            <strong className="mono">{robustDisabledReason ? "natural" : shownRobust.toFixed(1)}</strong>
            <RobustSliderScale>
              <input
                type="range"
                min={-2}
                max={2}
                step={0.1}
                value={shownRobust}
                aria-label="Briggs robust"
                disabled={robustDisabledReason != null}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  setRobustDraft(val);
                  window.clearTimeout(robustTimerRef.current);
                  robustTimerRef.current = window.setTimeout(() => onRobustChange(val), 120);
                }}
                onPointerUp={commitRobustNow}
                onKeyUp={commitRobustNow}
                onBlur={commitRobustNow}
              />
            </RobustSliderScale>
          </label>
          <span className="toolbar-sep" />
          {uvRange ? (
            <UvRangeSlider
              lo={uvRange.lo}
              hi={uvRange.hi}
              min={committedUvCut.min}
              max={committedUvCut.max}
              lambdaM={lambdaM}
              disabledReason={uvCutDisabledReason}
              onPreview={(mn, mx) => setUvCutDraft({ min: mn, max: mx })}
              onCommit={(mn, mx) => {
                setUvCutDraft({ min: mn, max: mx });
                onUvCutChange(mn, mx);
              }}
            />
          ) : (
            <span className="section-summary">uv range: —</span>
          )}
        </div>
        <div className="toolbar-cluster">
          {psf && (
            <div className="stat-chips inline-chips">
              <span className="stat-chip">PSF <b className="mono">{fmtAngleArcsec(psf.maj_arcsec)} × {fmtAngleArcsec(psf.min_arcsec)}</b></span>
              <span className="stat-chip">PA <b className="mono">{psf.pa_deg.toFixed(1)}°</b></span>
              <span className="stat-chip">Sidelobe <b className="mono">{psf.max_sidelobe != null ? `${(psf.max_sidelobe * 100).toFixed(1)}%` : "—"}</b></span>
              <span className="stat-chip" title="Thermal-noise penalty of the imaging weights relative to natural weighting">
                Penalty <b className="mono">×{noisePenalty != null ? noisePenalty.toFixed(2) : "—"}</b>
              </span>
              {estimate && (
                <span className="stat-chip" title="Largest angular scale recoverable from the shortest (kept) baseline">
                  LAS <b className="mono">{fmtAngleArcsec(estimate.kpis.las_arcsec.value)}</b>
                </span>
              )}
            </div>
          )}
          <label className="check-label" title="Use every correlator dump for the PSF and uv weights (slower)">
            <input type="checkbox" checked={exact} onChange={(e) => onExactChange(e.target.checked)} />
            Exact
          </label>
        </div>
      </div>

      <div className="plot-grid-2 array-grid">
        <div className="plot-card">
          <div className="plot-card-head">
            <span
              className="head-title"
              title={telescope
                ? `${telescope.label} · B_max ${(activeBmaxM / 1000).toFixed(1)} km` +
                  (activeBminM > 0 ? ` · B_min ${fmtLength(activeBminM)}` : "") +
                  (Math.abs(activeBmaxM - fullBmaxM) > 0.5 ? ` (full array ${(fullBmaxM / 1000).toFixed(1)} km)` : "")
                : undefined}
            >
              Station layout{" "}
              <span className="section-summary">{telescope ? `${telescope.label} · B_max ${(activeBmaxM / 1000).toFixed(1)} km` : ""}</span>
            </span>
            <span className="head-tools">
              <span
                className={`count-badge ${nFlaggedOnly ? "warn" : bandSet.size ? "muted" : ""}`}
                title={[
                  bandSet.size ? `${bandSet.size} ${unit} have no receiver in this band and are excluded automatically` : null,
                  nFlaggedOnly ? `${nFlaggedOnly} flagged ${unit} excluded from uv coverage, PSF and sensitivity` : null,
                ].filter(Boolean).join(" · ") || `All ${unit} active`}
              >
                {bandSet.size ? `${nActive} active (${bandSet.size} excluded in band)` : `${nActive}/${nStations} active`}
              </span>
              {nFlaggedOnly > 0 && (
                <button className="btn btn-sm btn-ghost" onClick={unflagAll} title="Restore every manually flagged station">
                  Unflag all ({nFlaggedOnly})
                </button>
              )}
              <button className="btn btn-sm btn-ghost" onClick={() => downloadCanvasPng(arrCanvas.current, "skasim-array.png")}>PNG</button>
            </span>
          </div>
          <div className="plot-canvas-wrap fit-wrap" ref={arrWrap}>
            <div
              className="map-controls"
              style={{ left: arrBox.x + 8, top: arrBox.y + arrBox.h - 8 }}
              onClick={(e) => e.stopPropagation()}
            >
              <span className="seg" role="group" aria-label="Layout zoom presets">
                <button className={layoutSpan === "full" ? "active" : ""} onClick={() => setLayoutSpan("full")} title="Whole array">Full</button>
                <button className={layoutSpan === "core" ? "active" : ""} onClick={() => setLayoutSpan("core")} title="Dense core">Core</button>
              </span>
              <span className="seg" role="group" aria-label="Layout zoom" title="Zoom out / in ×2 (the mouse wheel also zooms)">
                <button aria-label="Zoom out" disabled={layoutSpan === "full"} onClick={() => zoomLayout(2)}>−</button>
                <span className="seg-readout mono">±{fmtLength(layoutR)}</span>
                <button aria-label="Zoom in" disabled={layoutR <= MIN_SPAN_M + 1e-6} onClick={() => zoomLayout(0.5)}>+</button>
              </span>
            </div>
            <canvas
              ref={arrCanvas}
              tabIndex={0}
              role="application"
              aria-label="Station layout: arrow keys go from station to station, Enter flags or unflags; or click a station, mouse wheel zooms"
              onKeyDown={onStationKey}
              onBlur={() => setHoverStation(null)}
              style={{ cursor: hoverStation ? "pointer" : "crosshair" }}
              onMouseMove={(ev) => {
                const hit = stationAt(ev);
                setHoverStation((prev) =>
                  hit?.idx === prev?.idx && (!hit || (Math.abs(hit.x - prev!.x) < 2 && Math.abs(hit.y - prev!.y) < 2)) ? prev : hit,
                );
              }}
              onMouseLeave={() => setHoverStation(null)}
              onClick={(ev) => {
                const hit = stationAt(ev);
                if (hit) toggleStations(hit.group);
              }}
            />
            {hoverInfo && (
              <span
                className="station-tip"
                role="status"
                style={{
                  left: Math.max(4, Math.min(arrSize.width - 250, hoverInfo.x + 12)),
                  top: Math.max(4, hoverInfo.y - 44),
                }}
              >
                <b>
                  {hoverInfo.group.length > 1
                    ? `${hoverInfo.group.length} stacked (${hoverInfo.group.slice(0, 3).map((i) => `#${i}`).join(", ")}${hoverInfo.group.length > 3 ? "…" : ""})`
                    : `#${hoverInfo.idx}`}
                </b>{" "}
                · {hoverInfo.kind}
                {hoverInfo.flagged && !hoverInfo.excluded
                  ? " · flagged"
                  : hoverInfo.nFlaggedInGroup > 0 && hoverInfo.nFlaggedInGroup < hoverInfo.nEligible
                    ? ` · ${hoverInfo.nFlaggedInGroup}/${hoverInfo.nEligible} flagged`
                    : ""}
                <br />
                {hoverInfo.km < 1 ? `${(hoverInfo.km * 1000).toFixed(0)} m` : `${hoverInfo.km.toFixed(2)} km`} from centre ·{" "}
                <i>
                  {hoverInfo.excluded
                    ? `${stationKind(hoverInfo.idx)} — no receiver in this band`
                    : hoverInfo.group.length > 1
                      ? `click to ${hoverInfo.flagged ? "unflag" : "flag"} all ${hoverInfo.nEligible}`
                      : `click to ${hoverInfo.flagged ? "unflag" : "flag"}`}
                </i>
              </span>
            )}
            {flagNote && (
              <span
                className="station-note"
                role="status"
                style={{ left: arrBox.x + 8, top: arrBox.y + 8, maxWidth: Math.max(160, arrBox.w - 180) }}
                onClick={() => setFlagNote(null)}
              >
                {flagNote}
              </span>
            )}
          </div>
        </div>

        <div className="plot-card">
          <div className="plot-card-head">
            <span className="head-title">
              uv coverage{" "}
              <span className="section-summary">
                {uv
                  ? `${nBaselines.toLocaleString()} baselines${haRange ? ` · HA ${haRange[0] >= 0 ? "+" : "−"}${Math.abs(haRange[0]).toFixed(1)} h → ${haRange[1] >= 0 ? "+" : "−"}${Math.abs(haRange[1]).toFixed(1)} h` : ""} · ${uv.n_returned.toLocaleString()} of ${uv.n_total.toLocaleString()} samples`
                  : ""}
              </span>
            </span>
            <span className="head-tools">
              <button className="btn btn-sm btn-ghost" disabled={!uv} onClick={() => downloadCanvasPng(uvCanvas.current, "skasim-uv.png")}>PNG</button>
            </span>
          </div>
          <div className="plot-canvas-wrap fit-wrap" ref={uvWrap}>
            {uv && (
              <div
                className="map-controls"
                style={{ left: uvBox.x + 8, top: uvBox.y + uvBox.h - 8 }}
                onClick={(e) => e.stopPropagation()}
              >
                <span className="seg" role="group" aria-label="uv zoom reset">
                  <button className={uvSpan === "full" ? "active" : ""} onClick={() => setUvSpan("full")} title="Full uv plane">Full</button>
                </span>
                <span className="seg" role="group" aria-label="uv zoom" title="Zoom out / in ×2 (the mouse wheel also zooms)">
                  <button aria-label="Zoom out uv" disabled={uvSpan === "full"} onClick={() => zoomUv(2)}>−</button>
                  <span className="seg-readout mono">±{fmtLambda(currentUvLam)}</span>
                  <button aria-label="Zoom in uv" disabled={currentUvLam <= minUvSpanLam + 1e-6} onClick={() => zoomUv(0.5)}>+</button>
                </span>
              </div>
            )}
            <canvas ref={uvCanvas} aria-label="uv coverage — mouse wheel zooms" />
            {!uv && <PlotEmpty note={missing} />}
          </div>
        </div>

        <div className="plot-card">
          <div className="plot-card-head">
            <span className="head-title">
              Synthesised PSF{" "}
              <span className="section-summary">{psf ? `${fmtAngleArcsec(psf.size * psf.cell_arcsec)} across` : ""}</span>
            </span>
            <span className="head-tools">
              <span className="seg" title="Display scale">
                {(["asinh", "db", "linear"] as const).map((s) => (
                  <button key={s} className={psfScale === s ? "active" : ""} onClick={() => setPsfScale(s)}>
                    {PSF_SCALES[s].label}
                  </button>
                ))}
              </span>
              <button className="btn btn-sm btn-ghost" disabled={!psf} onClick={() => downloadCanvasPng(psfCanvas.current, "skasim-psf.png")}>PNG</button>
            </span>
          </div>
          <div className="plot-canvas-wrap fit-wrap" ref={psfWrap}>
            <canvas ref={psfCanvas} aria-label="Synthesised PSF" />
            {!psf && <PlotEmpty note={missing} />}
          </div>
        </div>

        <div className="plot-card">
          <div className="plot-card-head">
            <span className="head-title">PSF cuts &amp; uv weights</span>
            <span className="head-tools">
              <button className="btn btn-sm btn-ghost" disabled={!psf} onClick={() => downloadCanvasPng(cutsCanvas.current, "skasim-psf-cuts.png")}>PNG</button>
            </span>
          </div>
          <div className="plot-canvas-wrap fit-wrap" ref={cutsWrap}>
            <canvas ref={cutsCanvas} aria-label="PSF principal-axis cuts and uv weight distribution" />
            {!psf && <PlotEmpty note={missing} />}
          </div>
        </div>
      </div>
    </div>
  );
}
