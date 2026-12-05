import { useEffect, useMemo, useRef, useState } from "react";
import type { ImagingPassConfig, PreviewResult, PreviewView, PrimaryBeamProfile } from "../../api/client";
import { downloadCanvasPng } from "../../utils/canvasExport";
import {
  COLORMAP_OPTIONS,
  noiseAnchoredBeta,
  paintColorbar,
  referenceSigma,
  unitToValue,
  valueToUnit,
  type ColormapId,
  type DisplayScale,
  type SigmaRefMode,
  type StretchMode,
} from "../../utils/colormaps";
import { contourPath, isDarkColor, strokeWithHalo } from "../../utils/contours";
import { lmToRadec, sinRadiusDeg } from "../../utils/skyProjection";
import { fmtAngleArcsec, fmtFreq, fmtJy, fmtRaDec, modelColor } from "../../utils/format";
import { fmtPbPct } from "../../utils/planner";
import { FONT_FAMILY } from "../../utils/plot";
import { SkyRasterRenderer } from "../../utils/webglRaster";
import { Icon } from "../Icons";
import { Switch } from "../Switch";

export type ScaleMode = "auto" | "faint" | "p99.5" | "p99" | "p95" | "minmax";

type FluxUnitId = "Jy" | "mJy" | "uJy" | "nJy";
const FLUX_UNITS: Array<{ id: FluxUnitId; label: string; factor: number }> = [
  { id: "Jy", label: "Jy", factor: 1 },
  { id: "mJy", label: "mJy", factor: 1e3 },
  { id: "uJy", label: "µJy", factor: 1e6 },
  { id: "nJy", label: "nJy", factor: 1e9 },
];

function pickFluxUnit(refJy: number): FluxUnitId {
  const a = Math.abs(refJy);
  if (a >= 1) return "Jy";
  if (a >= 1e-3) return "mJy";
  if (a >= 1e-6) return "uJy";
  return "nJy";
}

function fmtEditableNumber(val: number): string {
  if (!Number.isFinite(val)) return "";
  if (Math.abs(val) < 1e-12) return "0";
  return String(Number(val.toPrecision(4)));
}

const SCALE_PRESETS: Array<{ id: ScaleMode; label: string; title: string }> = [
  {
    id: "auto",
    label: "Auto",
    title: "Auto uses the peak for asinh (β = 3σ). For sqrt, linear and PB-corrected views it uses the 99.97th percentile with a 10σ floor.",
  },
  {
    id: "faint",
    label: "Faint",
    title: "vmax = 25σ: emphasises faint emission and noise texture",
  },
  {
    id: "p99.5",
    label: "99.5%",
    title: "CARTA/DS9 99.5% clip (0.25th–99.75th percentile)",
  },
  {
    id: "p99",
    label: "99%",
    title: "CARTA/DS9 99% clip (0.5th–99.5th percentile)",
  },
  {
    id: "p95",
    label: "95%",
    title: "CARTA/DS9 95% clip (2.5th–97.5th percentile)",
  },
  {
    id: "minmax",
    label: "Min–Max",
    title: "100% full image range (min to peak)",
  },
];

/** Display state lifted to App so it survives tab switches and re-renders. */
export interface SkyDisplay {
  colormap: ColormapId;
  stretch: StretchMode;
  scaleMode: ScaleMode;
  /** multiplies the (vmax − vmin) span of the chosen scale mode; set by colour-bar drag */
  gain: number;
  /** frozen physical scale (Jy/beam) when "Lock scale" is on */
  lock: { vmin: number; vmax: number; beta: number } | null;
  showPb: boolean;
  showFov: boolean;
  showFootprints: boolean;
  showContours: boolean;
  showNegContour: boolean;
  /** Custom positive σ contour levels, or null to use the automatic confusion-aware ladder. */
  customContours: number[] | null;
  /** "levels": the automatic ladder or custom list; "sqrt": base·(√N)^n σ up to the colour-scale max. */
  contourMode: "levels" | "sqrt";
  /** Lowest level (σ) of the √N progression. */
  contourBase: number;
  /** N of the √N step between consecutive levels (2 → ×1.414). */
  contourStepN: number;
  /** One colour for every contour, or null for automatic per-level colours. */
  contourColor: string | null;
  showBeam: boolean;
  /**
   * Noise level the Auto scale, β and σ contours are anchored to: "image" is the full-resolution
   * image σ (zoom-independent, CARTA-like); "display" is the measured σ of the displayed pixels.
   */
  sigmaRef: SigmaRefMode;
}

export const DEFAULT_SKY_DISPLAY: SkyDisplay = {
  colormap: "inferno",
  stretch: "asinh",
  scaleMode: "auto",
  gain: 1,
  lock: null,
  showPb: true,
  showFov: true,
  showFootprints: true,
  showContours: true,
  showNegContour: false,
  customContours: null,
  contourMode: "levels",
  contourBase: 3,
  contourStepN: 2,
  contourColor: null,
  showBeam: true,
  sigmaRef: "image",
};

interface AxisUnit {
  label: string;
  scale: number; // unit per degree
}

interface AxisTick {
  posPx: number;
  label: string;
}

interface AxisGeometry {
  unit: AxisUnit;
  xMajor: AxisTick[];
  xMinorPx: number[];
  yMajor: AxisTick[];
  yMinorPx: number[];
}

function chooseOffsetUnit(fovDeg: number): AxisUnit {
  if (fovDeg >= 2.0) return { label: "deg", scale: 1 };
  if (fovDeg >= 2 / 60) return { label: "arcmin", scale: 60 };
  if (fovDeg >= 2 / 3600) return { label: "arcsec", scale: 3600 };
  return { label: "mas", scale: 3_600_000 };
}

function computeAxisGeometry(
  centerLDeg: number,
  centerMDeg: number,
  fovDeg: number,
  boxPx: number,
  imgSize: number,
): AxisGeometry {
  const unit = chooseOffsetUnit(fovDeg);
  const fovU = fovDeg * unit.scale;
  const rawStep = fovU / 4.5;
  const exp = Math.floor(Math.log10(Math.max(rawStep, 1e-12)));
  const base = 10 ** exp;
  const m = rawStep / base;
  const mantissa = m <= 1.4 ? 1 : m <= 3.2 ? 2 : m <= 7 ? 5 : 10;
  const majorStep = mantissa * base;
  const subdiv = mantissa === 2 ? 4 : 5;
  const minorStep = majorStep / subdiv;
  const decimals = Math.max(0, -Math.floor(Math.log10(majorStep) + 1e-9));
  const degPerPx = fovDeg / boxPx;
  const centerPx = imgSize > 0 ? (imgSize / 2 + 0.5) * (boxPx / imgSize) : boxPx / 2;

  const fmtTick = (val: number) => {
    if (Math.abs(val) < majorStep * 1e-6) return "0";
    const s = Math.abs(val).toFixed(decimals);
    return val < 0 ? `−${s}` : s;
  };

  const buildAxis = (centerDeg: number) => {
    const loU = (centerDeg - (boxPx - centerPx) * degPerPx) * unit.scale;
    const hiU = (centerDeg + centerPx * degPerPx) * unit.scale;
    const kMin = Math.ceil(loU / majorStep - 1e-9);
    const kMax = Math.floor(hiU / majorStep + 1e-9);
    const major: AxisTick[] = [];
    for (let k = kMin; k <= kMax; k++) {
      const val = k * majorStep;
      const posPx = centerPx - (val / unit.scale - centerDeg) / degPerPx;
      if (posPx >= 0.5 && posPx <= boxPx - 0.5) {
        major.push({ posPx, label: fmtTick(val) });
      }
    }
    const mMin = Math.ceil(loU / minorStep - 1e-9);
    const mMax = Math.floor(hiU / minorStep + 1e-9);
    const minorPx: number[] = [];
    for (let k = mMin; k <= mMax; k++) {
      if (k % subdiv === 0) continue;
      const val = k * minorStep;
      const posPx = centerPx - (val / unit.scale - centerDeg) / degPerPx;
      if (posPx >= 1 && posPx <= boxPx - 1) minorPx.push(posPx);
    }
    return { major, minorPx };
  };

  const xAxis = buildAxis(centerLDeg);
  const yAxis = buildAxis(centerMDeg);
  return {
    unit,
    xMajor: xAxis.major,
    xMinorPx: xAxis.minorPx,
    yMajor: yAxis.major,
    yMinorPx: yAxis.minorPx,
  };
}

interface CursorReadout {
  coords: string;
  offset: string;
  flux: string;
  snr: string | null;
  pbPct: string;
  outside?: boolean;
}

const AXIS_LEFT = 62;
const AXIS_BOTTOM = 30;
const CBAR_W = 14;
const CBAR_BLOCK = 100;
/** Gap between the sky axes grid and the colour bar. */
const PLOT_GAP = 8;
/** Docked inspector column width (incl. its border). */
const INSPECTOR_W = 260;
/** Cursor readout bar under the image (height + top margin). */
const READOUT_H = 34;
/** Padding of the image area (left + right, top + bottom). */
const MAIN_PAD_X = 28;
const MAIN_PAD_Y = 26;

const CONTOUR_LADDERS: number[][] = [
  [3, 5, 10],
  [10, 30, 100],
  [30, 100, 300],
  [100, 300, 1000],
];
const CONTOUR_COLORS = ["#22d3ee", "#facc15", "#ffffff", "#fb923c", "#f472b6", "#a3e635"];
const NEG_CONTOUR_COLORS = ["#67e8f9", "#fde047", "#e2e8f0", "#fdba74", "#f9a8d4", "#bef264"];
/** √N contour progression: step choices (N), base choices (σ) and a cap on the number of levels. */
const SQRT_STEPS = [2, 3, 4, 10] as const;
const SQRT_BASES = [2, 3, 4, 5, 10, 20] as const;
const MAX_SQRT_LEVELS = 40;
/** Fixed contour colour swatches (plus a free colour picker). */
const CONTOUR_SWATCHES = ["#ffffff", "#000000", "#22d3ee", "#facc15", "#a3e635", "#f472b6"];

/** Cyan → yellow → white ramp for long √N ladders (t in [0, 1]). */
function contourRamp(t: number): string {
  const stops: Array<[number, number, number]> = [[34, 211, 238], [250, 204, 21], [255, 255, 255]];
  const x = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const c = stops[i].map((a, j) => Math.round(a + (stops[i + 1][j] - a) * f));
  return `#${c.map((v) => v.toString(16).padStart(2, "0")).join("")}`;
}

/** "√2", "√3", "2", "√10" */
function sqrtLabel(n: number): string {
  const r = Math.sqrt(n);
  return Number.isInteger(r) ? String(r) : `√${n}`;
}

/** σ multiple for labels: 3, 4.24, 6, 8.49, … */
function fmtSigmaK(k: number): string {
  return String(Number(k.toPrecision(3)));
}

const PB_CUTOFF_OPTIONS: Array<{ value: number; label: string }> = [
  { value: 0, label: "None" },
  { value: 0.5, label: "50%" },
  { value: 0.3, label: "30%" },
  { value: 0.2, label: "20%" },
  { value: 0.1, label: "10%" },
  { value: 0.05, label: "5%" },
  { value: 0.02, label: "2%" },
  { value: 0.01, label: "1%" },
  { value: 0.005, label: "0.5%" },
];
/** Minimum interpolated PB power used for local SNR contours / hover SNR (avoids beam-null interpolation spikes). */
const MIN_SIG_PB_GAIN = 0.002;
/** Minimum PB power used for robust display quantiles when pb_cutoff < 5% (avoids beam-null noise blowup). */
const ROBUST_STAT_PB_FLOOR = 0.05;
const PAN_COMMIT_THROTTLE_MS = 90;
const DRAG_THRESHOLD_PX = 4;

function sortedQuantile(sorted: Float32Array, frac: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0];
  const pos = Math.max(0, Math.min(n - 1, frac * (n - 1)));
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
}

function passStokesFromFlags(pass: ImagingPassConfig, extra: string | undefined): string | null {
  const combined = `${pass.wsclean_command ?? ""} ${extra ?? ""}`;
  const m = combined.match(/(?:^|\s)-pol\s+(\S+)/i);
  if (!m) return null;
  const tok = m[1].toUpperCase().replace(/,/g, "");
  for (const ch of tok) {
    if ("IQUV".includes(ch)) return ch;
  }
  return null;
}

/** Minimum & maximum sky-preview zoom (powers of two: 1/16× through 256×). */
export const MIN_SKY_ZOOM = 1 / 16;
export const MAX_SKY_ZOOM = 256;
const MIN_ZOOM_STEP = Math.log2(MIN_SKY_ZOOM);
const MAX_ZOOM_STEP = Math.log2(MAX_SKY_ZOOM);
/** Horizon-safe SIN pan bound (degrees) shared by drag-pan, click, wheel, and state commits. */
export const MAX_SKY_PAN_DEG = 55;
export function clampSkyPanDeg(v: number): number {
  return Number.isFinite(v) ? Math.max(-MAX_SKY_PAN_DEG, Math.min(MAX_SKY_PAN_DEG, v)) : 0;
}

function formatZoomLabel(z: number): string {
  if (!Number.isFinite(z) || z <= 0) return "1×";
  return z >= 1 ? `${Math.round(z)}×` : `${Number(z.toPrecision(4))}×`;
}
const GAIN_MIN = 1e-3;
const GAIN_MAX = 10 ** 0.7;

interface Props {
  preview: PreviewResult | null;
  busy: boolean;
  imagingPasses: ImagingPassConfig[];
  activeTag: string;
  extraFlags: Record<string, string>;
  onSelectPass: (tag: string) => void;
  view: PreviewView;
  onViewChange: (v: PreviewView) => void;
  pbCorrected: boolean;
  onPbCorrectedChange: (on: boolean) => void;
  pbCutoff: number;
  onPbCutoffChange: (cutoff: number) => void;
  pbCutoffFromFlag?: boolean;
  channel: number | null;
  nChannels: number;
  onChannelChange: (c: number | null) => void;
  size: number;
  onSizeChange: (s: number) => void;
  zoom: number;
  centerL: number;
  centerM: number;
  onZoomPan: (zoom: number, l: number, m: number) => void;
  onNewNoise: () => void;
  /** Restored view: draw CLEAN residuals (outside sources and flux below the CLEAN depth). */
  residuals: boolean;
  /** Observed views: include realistic anisotropic bandwidth and time-average smearing. */
  smearing: boolean;
  onDownloadFits: () => void;
  fitsBusy?: boolean;
  isCubePass?: boolean;
  display: SkyDisplay;
  onDisplayChange: (updater: (d: SkyDisplay) => SkyDisplay) => void;
  onResetView?: () => void;
}

/** Format several flux levels with a shared unit: "14.0, 23.3, 46.6 µJy/b". */
function fmtJyList(values: number[], suffix = "/b"): string {
  const ref = Math.max(...values.map(Math.abs));
  const [f, u] = ref >= 1 ? [1, "Jy"] : ref >= 1e-3 ? [1e3, "mJy"] : ref >= 1e-6 ? [1e6, "µJy"] : [1e9, "nJy"];
  return `${values.map((v) => (v * f).toPrecision(3).replace(/^-/, "−")).join(", ")} ${u}${suffix}`;
}

function beamGainAt(profile: PrimaryBeamProfile, lDeg: number, mDeg: number): number {
  const rad = Math.PI / 180;
  const pa = profile.pa_deg * rad;
  const c = Math.cos(pa);
  const s = Math.sin(pa);
  const l = lDeg * rad;
  const m = mDeg * rad;
  const az = l * c - m * s;
  const el = (l * s + m * c) * profile.sin_elevation;
  if (l * l + m * m > 1) return 0;
  const theta = Math.asin(Math.min(1, Math.hypot(az, el))) / rad;
  if (theta > profile.max_radius_deg) return 0;
  const index = theta * (profile.power.length - 1) / profile.max_radius_deg;
  const i = Math.min(Math.floor(index), profile.power.length - 1);
  const lower = profile.power[i];
  const upper = profile.power[i + 1] ?? lower;
  return lower + (index - i) * (upper - lower);
}

function beamCutoffRadius(profile: PrimaryBeamProfile, cutoff: number): number | null {
  if (!(cutoff > 0)) return null;
  if (cutoff === profile.cutoff && profile.cutoff_radius_deg != null) return profile.cutoff_radius_deg;
  const i = profile.power.findIndex((power) => power <= cutoff);
  if (i <= 0) return profile.max_radius_deg;
  const p0 = profile.power[i - 1];
  const p1 = profile.power[i];
  return (i - 1 + (p0 - cutoff) / (p0 - p1)) *
    profile.max_radius_deg / (profile.power.length - 1);
}

export function SkyPreviewTab({
  preview,
  busy,
  imagingPasses,
  activeTag,
  extraFlags,
  onSelectPass,
  view,
  onViewChange,
  pbCorrected,
  onPbCorrectedChange,
  pbCutoff,
  onPbCutoffChange,
  pbCutoffFromFlag = false,
  channel,
  nChannels,
  onChannelChange,
  size,
  onSizeChange,
  zoom,
  centerL,
  centerM,
  onZoomPan,
  onNewNoise,
  residuals,
  smearing,
  onDownloadFits,
  fitsBusy = false,
  isCubePass = false,
  display,
  onDisplayChange,
}: Props) {
  const stageRef = useRef<HTMLDivElement>(null);
  const rasterCanvasRef = useRef<HTMLCanvasElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rendererRef = useRef<SkyRasterRenderer | null>(null);
  const cbarRef = useRef<HTMLCanvasElement>(null);
  const dragRef = useRef<{
    y: number;
    gain: number;
    lockVmin: number | null;
    lockVmax: number | null;
  } | null>(null);
  const cbarRafRef = useRef<number>(0);
  const cbarLatestYRef = useRef<number>(0);

  const [bodySize, setBodySize] = useState<{ w: number; h: number }>({ w: 900, h: 700 });
  /** Docked inspector shown (when there is room for it beside the image). */
  const [inspectorOpen, setInspectorOpen] = useState(true);
  /** Floating inspector shown (when there is no room to dock it). */
  const [floatOpen, setFloatOpen] = useState(false);
  const [dpr, setDpr] = useState(() => window.devicePixelRatio || 1);
  const [cursorInfo, setCursorInfo] = useState<CursorReadout | null>(null);
  const [userFluxUnit, setUserFluxUnit] = useState<FluxUnitId | null>(null);
  const [editingBound, setEditingBound] = useState<"min" | "max" | null>(null);
  const [minDraft, setMinDraft] = useState("");
  const [maxDraft, setMaxDraft] = useState("");
  const initialBoundDraftRef = useRef("");
  const skipBoundBlurRef = useRef(false);
  const wheelAccumRef = useRef<{ accum: number; lastMs: number }>({ accum: 0, lastMs: 0 });
  const [contourInput, setContourInput] = useState("");

  // Optimistic live viewport ({ zoom, l, m }) for 0 ms wheel zoom and 60 fps click-drag pan.
  const [liveView, setLiveView] = useState<{ zoom: number; l: number; m: number }>({
    zoom,
    l: centerL,
    m: centerM,
  });
  const [isPanning, setIsPanning] = useState(false);
  const suppressClickRef = useRef(false);
  const panRef = useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    startL: number;
    startM: number;
    moved: boolean;
    rafId: number;
    lastCommitMs: number;
    latestL: number;
    latestM: number;
  } | null>(null);

  const hoverRafRef = useRef<number>(0);
  const hoverPendingRef = useRef<{ x: number; y: number; width: number; height: number } | null>(null);
  const lastHoverKeyRef = useRef<string>("");

  const set = (patch: Partial<SkyDisplay>) => onDisplayChange((d) => ({ ...d, ...patch }));
  const { colormap, stretch, scaleMode, gain, lock } = display;

  // Create WebGL2 / 2D-fallback raster renderer once on mount.
  useEffect(() => {
    const el = rasterCanvasRef.current;
    if (!el) return;
    const renderer = new SkyRasterRenderer(el);
    rendererRef.current = renderer;
    return () => {
      renderer.dispose();
      rendererRef.current = null;
    };
  }, []);

  // Track devicePixelRatio across window resizes and monitor DPI changes.
  useEffect(() => {
    let mql: MediaQueryList | null = null;
    const bind = () => {
      mql?.removeEventListener("change", update);
      mql = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
      mql.addEventListener("change", update);
    };
    function update() {
      const next = window.devicePixelRatio || 1;
      setDpr((prev) => (Math.abs(prev - next) > 1e-4 ? next : prev));
      bind();
    }
    bind();
    window.addEventListener("resize", update);
    return () => {
      mql?.removeEventListener("change", update);
      window.removeEventListener("resize", update);
    };
  }, []);

  // Clean up any pending rAFs on unmount.
  useEffect(() => {
    return () => {
      if (cbarRafRef.current) cancelAnimationFrame(cbarRafRef.current);
      if (hoverRafRef.current) cancelAnimationFrame(hoverRafRef.current);
      if (panRef.current?.rafId) cancelAnimationFrame(panRef.current.rafId);
    };
  }, []);

  // Sync liveView whenever parent props update externally (unless actively mid-drag).
  useEffect(() => {
    if (panRef.current?.moved) return;
    setLiveView((prev) =>
      prev.zoom === zoom && prev.l === centerL && prev.m === centerM
        ? prev
        : { zoom, l: centerL, m: centerM },
    );
  }, [zoom, centerL, centerM]);

  const commitZoomPan = (nz: number, nl: number, nm: number) => {
    const cz = Number.isFinite(nz) ? Math.min(MAX_SKY_ZOOM, Math.max(MIN_SKY_ZOOM, nz)) : 1;
    const cl = clampSkyPanDeg(nl);
    const cm = clampSkyPanDeg(nm);
    setLiveView({ zoom: cz, l: cl, m: cm });
    onZoomPan(cz, cl, cm);
  };

  // Track the size of the image area (toolbar excluded) to keep the sky canvas square and as large as possible.
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        setBodySize((prev) => (prev.w === width && prev.h === height ? prev : { w: width, h: height }));
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // The image is limited by height or by width. The inspector docks beside it only when the image is
  // height-limited even with the inspector docked (so docking costs no image size); otherwise it floats.
  const fixedW = MAIN_PAD_X + AXIS_LEFT + PLOT_GAP + CBAR_BLOCK;
  const boxFromH = bodySize.h - MAIN_PAD_Y - AXIS_BOTTOM - READOUT_H;
  const boxFromW = bodySize.w - fixedW;
  const canDock = bodySize.w >= 700 && boxFromW - INSPECTOR_W >= boxFromH * 0.97;
  const docked = canDock && inspectorOpen;
  const boxPx = Math.max(220, Math.floor(Math.min(boxFromH, docked ? boxFromW - INSPECTOR_W : boxFromW)));

  const meta = preview?.meta;
  const renderedZoom = preview?.renderedZoom && preview.renderedZoom > 0 ? preview.renderedZoom : zoom;
  const liveFovDeg = meta && meta.fov_deg > 0 ? meta.fov_deg * (renderedZoom / liveView.zoom) : 0;

  // Affine UV & pixel transform mapping the currently loaded `preview` onto `liveView`.
  const liveTransform = useMemo(() => {
    if (!meta || !(meta.fov_deg > 0) || !(meta.size > 0)) {
      return { uvOffsetX: 0, uvOffsetY: 0, uvScale: 1, pxScale: 1, tx: 0, ty: 0 };
    }
    const imgSize = meta.size;
    const cFrac = (imgSize / 2 + 0.5) / imgSize;
    const uvScale = renderedZoom / liveView.zoom;
    const uvOffsetX = cFrac * (1 - uvScale) - (liveView.l - meta.center_l_deg) / meta.fov_deg;
    const uvOffsetY = cFrac * (1 - uvScale) - (liveView.m - meta.center_m_deg) / meta.fov_deg;
    const pxScale = boxPx / (imgSize * uvScale);
    const tx = -(uvOffsetX / uvScale) * boxPx;
    const ty = -(uvOffsetY / uvScale) * boxPx;
    return { uvOffsetX, uvOffsetY, uvScale, pxScale, tx, ty };
  }, [meta, renderedZoom, liveView.zoom, liveView.l, liveView.m, boxPx]);

  const axisGeom = useMemo(() => {
    if (!meta || !(liveFovDeg > 0)) return null;
    return computeAxisGeometry(
      liveView.l,
      liveView.m,
      liveFovDeg,
      boxPx,
      meta.size,
    );
  }, [meta, liveView.l, liveView.m, liveFovDeg, boxPx]);

  // Reference σ for the colour scale and contours (see referenceSigma). The image itself stays
  // pixel-averaged when zoomed out; only the anchoring is zoom-independent in "image" mode.
  const sigmaRefMode: SigmaRefMode = display.sigmaRef ?? "image";
  const sigma = referenceSigma(meta, sigmaRefMode);
  const displaySigma = meta && meta.sigma_jy > 0 ? meta.sigma_jy : 0;
  const imageSigma = meta?.image_sigma_jy && meta.image_sigma_jy > 0 ? meta.image_sigma_jy : 0;
  const stokes = meta?.stokes ?? "I";
  const isSignedStokes = stokes === "Q" || stokes === "U" || stokes === "V";

  const significanceData = useMemo(() => {
    if (!preview) return null;
    const { meta: m, data } = preview;
    if (!m.pb_corrected) return data;
    // Dividing by the primary beam amplifies signal and local noise equally.
    // Mask pixels where interpolated PB power is tiny (< 0.2%) so beam-null
    // interpolation mismatch cannot create spurious contour / SNR spikes.
    const normalized = new Float32Array(data.length);
    const cs = m.cell_arcsec / 3600;
    const mid = Math.floor(m.size / 2);
    for (let y = 0; y < m.size; y++) {
      const north = m.center_m_deg - (y - mid) * cs;
      for (let x = 0; x < m.size; x++) {
        const east = m.center_l_deg - (x - mid) * cs;
        const i = y * m.size + x;
        const v = data[i];
        const gain = beamGainAt(m.pb_profile, east, north);
        normalized[i] = gain >= MIN_SIG_PB_GAIN && Number.isFinite(v) ? v * gain : NaN;
      }
    }
    return normalized;
  }, [preview]);

  // Exact order-statistic quantiles on finite pixels (with in-beam robust filtering when
  // PB-corrected with a very low or None cutoff so huge values near beam nulls do not wreck
  // the colour stretch or contour ladder).
  const histStats = useMemo(() => {
    if (!preview) return null;
    const { data, meta: pm } = preview;
    const sig = referenceSigma(pm, sigmaRefMode);
    const signed = pm.stokes === "Q" || pm.stokes === "U" || pm.stokes === "V";
    const filterInBeam = Boolean(pm.pb_corrected && pm.pb_profile && pm.pb_cutoff < ROBUST_STAT_PB_FLOOR);

    const allFinite = new Float32Array(data.length);
    const inBeamFinite = filterInBeam ? new Float32Array(data.length) : null;
    let nValid = 0;
    let nInBeam = 0;
    let min = Infinity;
    let peak = -Infinity;

    const canCountContours = sig > 0 && (pm.view === "restored" || pm.view === "dirty");
    const t0 = CONTOUR_LADDERS[0][0] * sig;
    const t1 = CONTOUR_LADDERS[1][0] * sig;
    const t2 = CONTOUR_LADDERS[2][0] * sig;
    const t3 = CONTOUR_LADDERS[3][0] * sig;
    let nContourValid = 0;
    let c0 = 0;
    let c1 = 0;
    let c2 = 0;
    let c3 = 0;

    const cs = pm.cell_arcsec / 3600;
    const mid = Math.floor(pm.size / 2);
    for (let i = 0; i < data.length; i++) {
      const v = data[i];
      if (!Number.isFinite(v)) continue;
      if (v < min) min = v;
      if (v > peak) peak = v;
      allFinite[nValid++] = v;

      if (inBeamFinite && pm.pb_profile) {
        const y = (i / pm.size) | 0;
        const x = i - y * pm.size;
        const east = pm.center_l_deg - (x - mid) * cs;
        const north = pm.center_m_deg - (y - mid) * cs;
        if (beamGainAt(pm.pb_profile, east, north) >= ROBUST_STAT_PB_FLOOR) {
          inBeamFinite[nInBeam++] = v;
        }
      }

      if (canCountContours) {
        const contourValue = significanceData?.[i] ?? v;
        if (Number.isFinite(contourValue)) {
          nContourValid++;
          const tv = signed ? Math.abs(contourValue) : contourValue;
          if (tv >= t0) {
            c0++;
            if (tv >= t1) {
              c1++;
              if (tv >= t2) {
                c2++;
                if (tv >= t3) c3++;
              }
            }
          }
        }
      }
    }

    if (nValid === 0) {
      return {
        peak: 1e-6,
        robustPeak: 1e-6,
        min: 0,
        p01: 0,
        p05: 0,
        p50: 0,
        p95: 1e-6,
        p99: 1e-6,
        p995: 1e-6,
        p9997: 1e-6,
        q0025: 0,
        q9975: 1e-6,
        q005: 0,
        q995: 1e-6,
        q025: 0,
        q975: 1e-6,
        ladder: CONTOUR_LADDERS[0],
      };
    }

    let ladder = CONTOUR_LADDERS[0];
    if (canCountContours && nContourValid > 0) {
      const counts = [c0, c1, c2, c3];
      for (let k = 0; k < CONTOUR_LADDERS.length; k++) {
        ladder = CONTOUR_LADDERS[k];
        if (counts[k] / nContourValid <= 0.12) break;
      }
    }

    const sample =
      inBeamFinite && nInBeam >= 16
        ? inBeamFinite.subarray(0, nInBeam)
        : allFinite.subarray(0, nValid);
    sample.sort();

    const q0025 = sortedQuantile(sample, 0.0025);
    const q005 = sortedQuantile(sample, 0.005);
    const q025 = sortedQuantile(sample, 0.025);
    const p50 = sortedQuantile(sample, 0.5);
    const q975 = sortedQuantile(sample, 0.975);
    const q995 = sortedQuantile(sample, 0.995);
    const q9975 = sortedQuantile(sample, 0.9975);
    const p9997 = sortedQuantile(sample, 0.9997);
    const robustPeak = sample[sample.length - 1];

    return {
      peak,
      robustPeak,
      min,
      p01: q005,
      p05: q025,
      p50,
      p95: q975,
      p99: q995,
      p995: q995,
      p9997,
      q0025,
      q9975,
      q005,
      q995,
      q025,
      q975,
      ladder,
    };
  }, [preview, sigmaRefMode, significanceData]);

  const stats = histStats;

  /** Unlocked scale for a given preset mode and gain. */
  const presetScale = (mode: ScaleMode, g: number): { vmin: number; vmax: number; beta: number } => {
    if (!stats) return { vmin: 0, vmax: 1, beta: 1 / 300 };
    if (mode === "p99.5" || mode === "p99" || mode === "p95") {
      const [loRaw, hiRaw] =
        mode === "p99.5"
          ? [stats.q0025, stats.q9975]
          : mode === "p99"
            ? [stats.q005, stats.q995]
            : [stats.q025, stats.q975];
      if (isSignedStokes) {
        const half = Math.max(Math.abs(loRaw), Math.abs(hiRaw), 3 * sigma, 1e-9) * g;
        return { vmin: -half, vmax: half, beta: noiseAnchoredBeta(-half, half, sigma) };
      }
      const vmin = loRaw;
      const base = hiRaw > vmin ? hiRaw : vmin + Math.max(Math.abs(vmin), 5 * sigma, 1e-9);
      const vmax = vmin + (base - vmin) * g;
      return { vmin, vmax, beta: noiseAnchoredBeta(vmin, vmax, sigma) };
    }
    if (mode === "minmax") {
      const vmin = stats.min;
      const base = stats.peak > vmin ? stats.peak : vmin + Math.max(Math.abs(vmin), 5 * sigma, 1e-9);
      const vmax = vmin + (base - vmin) * g;
      return { vmin, vmax, beta: noiseAnchoredBeta(vmin, vmax, sigma) };
    }
    if (isSignedStokes) {
      const absPeak = meta?.pb_corrected
        ? Math.max(Math.abs(stats.q0025), Math.abs(stats.p9997), 5 * sigma, 1e-9)
        : Math.max(Math.abs(stats.peak), Math.abs(stats.min), 5 * sigma, 1e-9);
      const half = (mode === "faint" && sigma > 0 ? 25 * sigma : absPeak) * g;
      return { vmin: -half, vmax: half, beta: noiseAnchoredBeta(-half, half, sigma) };
    }
    const vmin = sigma > 0 ? -2.5 * sigma : Math.min(0, meta?.pb_corrected ? stats.q0025 : stats.min);
    let base: number;
    const robust = sigma > 0 ? Math.min(stats.robustPeak, Math.max(10 * sigma, stats.p9997)) : (stats.p9997 > vmin ? stats.p9997 : stats.robustPeak);
    if (mode === "faint" && sigma > 0) base = 25 * sigma;
    // Auto: the noise-anchored asinh already compresses bright cores, so it can
    // span to the peak; sqrt/linear need a robust (99.97th percentile) clip.
    else base = stretch === "asinh" && !meta?.pb_corrected ? stats.peak : robust;
    if (!(base > vmin) || !Number.isFinite(base)) base = vmin + Math.max(Math.abs(vmin), 5 * sigma, 1e-9);
    const vmax = vmin + (base - vmin) * g;
    return { vmin, vmax, beta: noiseAnchoredBeta(vmin, vmax, sigma) };
  };

  const auto = presetScale(scaleMode, gain);
  const phys = lock ?? auto;
  const scale: DisplayScale = { ...phys, stretch };

  const activeUnitId: FluxUnitId = userFluxUnit ?? pickFluxUnit(Math.max(Math.abs(scale.vmin), Math.abs(scale.vmax)));
  const activeUnit = FLUX_UNITS.find((u) => u.id === activeUnitId) ?? FLUX_UNITS[0];

  const commitManualBound = (which: "min" | "max", raw: string) => {
    const trimmed = raw.trim();
    if (!trimmed || trimmed === initialBoundDraftRef.current) return;
    const parsed = Number(trimmed.replace(/−/g, "-"));
    if (!Number.isFinite(parsed)) return;
    const valJy = parsed / activeUnit.factor;
    const nextMin = which === "min" ? valJy : scale.vmin;
    const nextMax = which === "max" ? valJy : scale.vmax;
    if (!(nextMax > nextMin)) return;
    onDisplayChange((d) => ({
      ...d,
      lock: { vmin: nextMin, vmax: nextMax, beta: noiseAnchoredBeta(nextMin, nextMax, sigma) },
    }));
  };

  const applyPreset = (mode: ScaleMode) => {
    setUserFluxUnit(null);
    onDisplayChange((d) => ({ ...d, scaleMode: mode, gain: 1, lock: null }));
  };
  const resetScale = () => applyPreset("auto");
  const toggleLock = () => onDisplayChange((d) => ({ ...d, lock: d.lock ? null : { ...phys } }));

  const autoLadder = histStats?.ladder ?? CONTOUR_LADDERS[0];
  const sqrtMode = display.contourMode === "sqrt";
  const sqrtFactor = Math.sqrt(display.contourStepN);
  // Number of √N levels from the base up to the colour-scale max ("the max selected"). Only this
  // integer feeds the level list, so dragging the colour bar re-traces only when a level appears or goes.
  const sqrtCount = (() => {
    if (!sqrtMode || !(sigma > 0)) return 0;
    const top = scale.vmax / sigma;
    if (!(top >= display.contourBase)) return 1;
    const n = Math.floor(Math.log(top / display.contourBase) / Math.log(sqrtFactor) + 1e-9) + 1;
    return Math.max(1, Math.min(MAX_SQRT_LEVELS, n));
  })();
  const activeContourSigmas = useMemo(() => {
    if (sqrtMode) {
      return Array.from({ length: sqrtCount }, (_, i) => Number((display.contourBase * sqrtFactor ** i).toPrecision(6)));
    }
    return display.customContours !== null ? display.customContours : autoLadder;
  }, [sqrtMode, sqrtCount, sqrtFactor, display.contourBase, display.customContours, autoLadder]);

  const contourLevels = useMemo(() => {
    if (!(sigma > 0) || !preview || (preview.meta.view !== "restored" && preview.meta.view !== "dirty")) {
      return [] as Array<{ k: number; color: string; dash: number[]; label: string }>;
    }
    const ladder = activeContourSigmas;
    if (!ladder.length) return [] as Array<{ k: number; color: string; dash: number[]; label: string }>;
    const fixed = display.contourColor;
    const colorAt = (idx: number, neg: boolean) =>
      fixed ??
      (sqrtMode
        ? contourRamp(ladder.length > 1 ? idx / (ladder.length - 1) : 0)
        : (neg ? NEG_CONTOUR_COLORS : CONTOUR_COLORS)[idx % CONTOUR_COLORS.length]);
    const pos = ladder.map((k, idx) => ({
      k,
      color: colorAt(idx, false),
      dash: [] as number[],
      label: `${fmtSigmaK(k)}σ`,
    }));
    if (isSignedStokes) {
      const neg = ladder.map((k, idx) => ({
        k: -k,
        color: colorAt(idx, true),
        dash: [4, 3],
        label: `−${fmtSigmaK(k)}σ`,
      }));
      return [...pos, ...neg];
    }
    if (display.showNegContour) {
      return [
        ...pos,
        { k: -ladder[0], color: colorAt(0, true), dash: [4, 3], label: `−${fmtSigmaK(ladder[0])}σ` },
      ];
    }
    return pos;
  }, [preview, sigma, isSignedStokes, display.showNegContour, display.contourColor, sqrtMode, activeContourSigmas]);

  // Memoized pixel-space contours (scale = 1 image pixel): never re-traced on colourbar, resize, or live zoom/pan.
  const tracedContours = useMemo(() => {
    if (!preview || !significanceData || !display.showContours || !contourLevels.length) {
      return [] as Array<{ k: number; color: string; dash: number[]; label: string; path: Path2D }>;
    }
    const { meta: m } = preview;
    return contourLevels.map((lv) => ({
      ...lv,
      path: contourPath(significanceData, m.size, 1, lv.k * sigma),
    }));
  }, [preview, significanceData, display.showContours, contourLevels, sigma]);

  const addContourLevels = () => {
    const tokens = contourInput.split(/[\s,;]+/).filter(Boolean);
    const nums = tokens
      .map((t) => Number(t.replace(/σ$/i, "")))
      .filter((n) => Number.isFinite(n) && n > 0);
    if (!nums.length) return;
    const merged = Array.from(new Set([...activeContourSigmas, ...nums])).sort((a, b) => a - b);
    set({ customContours: merged, showContours: true, contourMode: "levels" });
    setContourInput("");
  };

  const removeContourLevel = (k: number) => {
    const next = activeContourSigmas.filter((v) => v !== k);
    set({ customContours: next });
  };

  // Layer 0 (WebGL2 / 2D fallback raster): runs in < 0.2 ms on colourbar/stretch/colormap/liveTransform updates.
  useEffect(() => {
    const renderer = rendererRef.current;
    if (!renderer) return;
    if (!preview) {
      const rc = rasterCanvasRef.current;
      if (rc) {
        rc.width = Math.max(1, Math.round(boxPx * dpr));
        rc.height = Math.max(1, Math.round(boxPx * dpr));
      }
      return;
    }
    renderer.render({
      data: preview.data,
      size: preview.meta.size,
      boxPx,
      dpr,
      scale: { vmin: scale.vmin, vmax: scale.vmax, beta: scale.beta, stretch },
      colormap,
      sigma,
      uvOffsetX: liveTransform.uvOffsetX,
      uvOffsetY: liveTransform.uvOffsetY,
      uvScale: liveTransform.uvScale,
    });
  }, [
    preview,
    boxPx,
    dpr,
    scale.vmin,
    scale.vmax,
    scale.beta,
    stretch,
    colormap,
    sigma,
    liveTransform,
  ]);

  // Layer 1 (Vector overlays + cached pixel-space contours): completely decoupled from colourbar/LUT/stretch.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const targetW = Math.max(1, Math.round(boxPx * dpr));
    const targetH = Math.max(1, Math.round(boxPx * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, boxPx, boxPx);
    if (!preview || !(liveFovDeg > 0)) return;

    const { meta: m } = preview;
    const imgSize = m.size;
    const degPerPx = liveFovDeg / boxPx;
    const centerPx = (imgSize / 2 + 0.5) * (boxPx / imgSize);
    const lmToCanvas = (lDeg: number, mDeg: number): [number, number] => [
      centerPx - (lDeg - liveView.l) / degPerPx,
      centerPx - (mDeg - liveView.m) / degPerPx,
    ];

    // Cached pixel-space σ contours, transformed into current screen space
    if (display.showContours && tracedContours.length) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, boxPx, boxPx);
      ctx.clip();
      ctx.translate(liveTransform.tx, liveTransform.ty);
      ctx.scale(liveTransform.pxScale, liveTransform.pxScale);
      for (const lv of tracedContours) {
        strokeWithHalo(ctx, lv.path, lv.color, 1.2, lv.dash, liveTransform.pxScale);
      }
      ctx.restore();
    }

    // Active imaging pass FoV box coordinates (computed early so PB labels avoid the FoV tag)
    let fovBox: [number, number, number, number] | null = null;
    if (display.showFov && m.active_fov_deg > 0) {
      const half = m.active_fov_deg / 2;
      const [x1, y1] = lmToCanvas(half, half);
      const [x2, y2] = lmToCanvas(-half, -half);
      fovBox = [x1, y1, x2, y2];
    }

    if (display.showPb && m.pb_profile) {
      const [cx, cy] = lmToCanvas(0, 0);
      const beam = m.pb_profile;
      const cutoff = m.pb_corrected ? beam.cutoff : pbCutoff;
      const rotation = -beam.pa_deg * Math.PI / 180;
      const cr = Math.cos(rotation);
      const sr = Math.sin(rotation);
      const nearX = Math.max(0, Math.min(boxPx, cx));
      const nearY = Math.max(0, Math.min(boxPx, cy));
      const minDist = Math.hypot(cx - nearX, cy - nearY);
      const maxDist = Math.max(
        Math.hypot(cx, cy),
        Math.hypot(boxPx - cx, cy),
        Math.hypot(cx, boxPx - cy),
        Math.hypot(boxPx - cx, boxPx - cy),
      );
      const avoid: Array<[number, number, number, number]> = [];
      if (display.showBeam) {
        avoid.push([boxPx - 64, 0, boxPx, 52]); // N/E compass
        avoid.push([0, boxPx - 64, 64, boxPx]); // beam ellipse
        avoid.push([0, boxPx - 40, Math.min(boxPx, 64 + boxPx * 0.45), boxPx]); // scale bar (beside the beam)
      }
      const averagingBadge = canvas.parentElement?.querySelector(".sky-badge");
      if (averagingBadge) {
        const badge = averagingBadge.getBoundingClientRect();
        const plot = canvas.getBoundingClientRect();
        avoid.push([badge.left - plot.left, badge.top - plot.top, badge.right - plot.left, badge.bottom - plot.top]);
      }
      avoid.push([boxPx - 196, boxPx - 50, boxPx, boxPx]); // zoom controls
      if (fovBox) {
        const fx = Math.max(0, fovBox[0]);
        const fy = Math.max(0, fovBox[1]);
        avoid.push([fx, fy, fx + 170, fy + 22]); // image "<tag>" label
      }
      const overlapsAvoid = (x1: number, y1: number, x2: number, y2: number) =>
        avoid.some(([ax1, ay1, ax2, ay2]) => x1 < ax2 && x2 > ax1 && y1 < ay2 && y2 > ay1);
      const sinHorizonDeg = 180 / Math.PI;

      ctx.save();
      ctx.font = "11px sans-serif";
      const th = 11;
      const rings: Array<{ radius: number; label: string; dash: number[]; width: number }> = [
        {
          radius: beam.fwhm_radius_deg,
          label: Math.abs(cutoff - 0.5) < 1e-9 ? "PB FWHM / cutoff · 50%" : "PB FWHM · 50%",
          dash: [6, 4],
          width: 1.2,
        },
      ];
      if (cutoff > 0 && Math.abs(cutoff - 0.5) >= 1e-9) {
        const cutRadius = beamCutoffRadius(beam, cutoff);
        if (cutRadius != null && cutRadius > 0) {
          rings.push({
            radius: cutRadius,
            label: `PB cutoff · ${fmtPbPct(cutoff)}`,
            dash: [2, 4],
            width: 1,
          });
        }
      }
      for (const { radius, label, dash, width } of rings) {
        const rSinDeg = sinRadiusDeg(radius);
        if (!(rSinDeg > 0) || rSinDeg >= sinHorizonDeg) continue;
        const rAz = rSinDeg / degPerPx;
        const rEl = rAz / beam.sin_elevation;
        if (rEl < minDist - 1 || rAz > maxDist + 1) continue;

        ctx.strokeStyle = "rgba(255,255,255,0.65)";
        ctx.setLineDash(dash);
        ctx.lineWidth = width;
        ctx.beginPath();
        ctx.ellipse(cx, cy, rAz, rEl, rotation, 0, 2 * Math.PI);
        ctx.stroke();

        // Place the label on a visible arc, clear of the HUD.
        const tw = ctx.measureText(label).width;
        const preferOutside = rEl < 64;
        const dirs = preferOutside ? [1, -1] : [-1, 1];
        const prefAngle = -Math.PI / 4; // upper-right when comfortably inside
        let best: { lx: number; ly: number; score: number } | null = null;
        for (let k = 0; k < 72; k++) {
          const theta = -Math.PI + (k * 2 * Math.PI) / 72;
          const az = rAz * Math.cos(theta);
          const el = rEl * Math.sin(theta);
          const dx = az * cr - el * sr;
          const dy = az * sr + el * cr;
          const r = Math.hypot(dx, dy);
          const px = cx + dx;
          const py = cy + dy;
          if (px < 3 || px > boxPx - 3 || py < 3 || py > boxPx - 3) continue;
          const angDist = Math.abs(Math.atan2(Math.sin(theta - prefAngle), Math.cos(theta - prefAngle)));
          for (let dIdx = 0; dIdx < dirs.length; dIdx++) {
            const dir = dirs[dIdx];
            const ox = dir * dx / r;
            const oy = dir * dy / r;
            const pad = 5;
            const ax = px + ox * pad;
            const ay = py + oy * pad;
            const lx = ox < -0.2 ? ax - tw : ox > 0.2 ? ax : ax - tw / 2;
            const ly = oy > 0.2 ? ay + th : oy < -0.2 ? ay : ay + th / 2;
            if (lx < 6 || lx + tw > boxPx - 6 || ly - th < 6 || ly > boxPx - 6) continue;
            const hitHud = overlapsAvoid(lx, ly - th, lx + tw, ly);
            const score = (hitHud ? 100 : 0) + dIdx * 10 + angDist;
            if (!best || score < best.score) best = { lx, ly, score };
          }
        }
        if (best) {
          ctx.setLineDash([]);
          ctx.lineJoin = "round";
          ctx.lineWidth = 3;
          ctx.strokeStyle = "rgba(0,0,0,0.65)";
          ctx.strokeText(label, best.lx, best.ly);
          ctx.fillStyle = "rgba(255,255,255,0.9)";
          ctx.fillText(label, best.lx, best.ly);
          avoid.push([best.lx - 2, best.ly - th - 2, best.lx + tw + 2, best.ly + 2]);
        }
      }
      ctx.restore();
    }

    // Active imaging pass FoV box
    if (fovBox) {
      const [x1, y1, x2, y2] = fovBox;
      ctx.save();
      ctx.strokeStyle = "rgba(147,197,253,0.85)";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.fillStyle = "rgba(147,197,253,0.95)";
      ctx.font = "bold 11px sans-serif";
      const polTag = m.stokes && (m.stokes !== "I" || imagingPasses.length > 1)
        ? ` · Stokes ${m.stokes}`
        : "";
      ctx.fillText(`image "${m.active_tag}"${polTag}`, x1 + 5, y1 + 14);
      ctx.restore();
    }

    // Model footprints
    if (display.showFootprints) {
      for (const fp of m.footprints) {
        ctx.save();
        ctx.strokeStyle = modelColor(fp.color_index);
        ctx.fillStyle = modelColor(fp.color_index);
        ctx.lineWidth = 1.1;
        ctx.setLineDash([3, 3]);
        let labelAt: [number, number] | null = null;
        if (fp.corners_lm && fp.corners_lm.length === 4) {
          ctx.beginPath();
          fp.corners_lm.forEach(([l, mc], idx) => {
            const [px, py] = lmToCanvas(l, mc);
            if (!labelAt || py < labelAt[1]) labelAt = [px, py];
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.closePath();
          ctx.stroke();
        } else {
          const [x1, y1] = lmToCanvas(fp.max_l_deg, fp.max_m_deg);
          const [x2, y2] = lmToCanvas(fp.min_l_deg, fp.min_m_deg);
          ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
          labelAt = [Math.min(x1, x2), Math.min(y1, y2)];
        }
        const at = fp.kind === "catalogue" ? null : (labelAt as [number, number] | null);
        if (at && at[0] > 2 && at[0] < boxPx - 60 && at[1] > 14 && at[1] < boxPx) {
          ctx.setLineDash([]);
          ctx.font = "10.5px sans-serif";
          ctx.fillText(fp.name.split(" (")[0], at[0], at[1] - 4);
        }
        ctx.restore();
      }
    }

    // Beam ellipse + scale bar + N/E compass
    if (display.showBeam) {
      ctx.save();
      const cx = boxPx - 26;
      const cy = 34;
      ctx.lineCap = "round";
      ctx.strokeStyle = "rgba(0,0,0,0.6)";
      ctx.lineWidth = 3.2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx, cy - 18);
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx - 18, cy);
      ctx.stroke();
      ctx.strokeStyle = "rgba(255,255,255,0.9)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx, cy - 18);
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx - 18, cy);
      ctx.stroke();
      ctx.font = "10px sans-serif";
      ctx.lineJoin = "round";
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(0,0,0,0.65)";
      ctx.strokeText("N", cx - 3, cy - 21);
      ctx.strokeText("E", cx - 28, cy + 3);
      ctx.fillStyle = "rgba(255,255,255,0.95)";
      ctx.fillText("N", cx - 3, cy - 21);
      ctx.fillText("E", cx - 28, cy + 3);

      // Synthesised beam ellipse (bottom-left); PA east of north
      const rx = Math.max(2, (m.psf_maj_arcsec / 3600 / 2) / degPerPx);
      const ry = Math.max(2, (m.psf_min_arcsec / 3600 / 2) / degPerPx);
      const bx = 22 + Math.max(rx, 8);
      const by = boxPx - 22 - Math.max(rx, 8);
      // The scale bar starts just right of the beam (bottom-left), clear of the zoom controls (bottom-right).
      const scaleX1 = Math.min(bx + Math.max(rx, 8) + 14, boxPx * 0.4);
      ctx.translate(bx, by);
      ctx.rotate((-m.psf_pa_deg * Math.PI) / 180);
      ctx.fillStyle = "rgba(255,255,255,0.22)";
      ctx.strokeStyle = "#fff";
      ctx.beginPath();
      ctx.ellipse(0, 0, ry, rx, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      // Scale bar (bottom-right)
      const targetArcsec = liveFovDeg * 3600 * 0.2;
      const nice = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200, 10800, 18000, 36000, 72000, 108000];
      const barArcsec = nice.reduce((a, b) => (Math.abs(b - targetArcsec) < Math.abs(a - targetArcsec) ? b : a));
      const barPx = (barArcsec / 3600) / degPerPx;
      if (barPx > 15 && barPx < boxPx * 0.45) {
        ctx.save();
        const x1 = scaleX1;
        const x2 = x1 + barPx;
        const y = boxPx - 16;
        ctx.lineCap = "round";
        ctx.strokeStyle = "rgba(0,0,0,0.6)";
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(x1, y);
        ctx.lineTo(x2, y);
        ctx.stroke();
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x1, y);
        ctx.lineTo(x2, y);
        ctx.stroke();
        ctx.font = `600 11px ${FONT_FAMILY}`;
        ctx.textAlign = "center";
        ctx.lineJoin = "round";
        ctx.lineWidth = 3;
        ctx.strokeStyle = "rgba(0,0,0,0.65)";
        ctx.strokeText(fmtAngleArcsec(barArcsec), (x1 + x2) / 2, y - 6);
        ctx.fillStyle = "#fff";
        ctx.fillText(fmtAngleArcsec(barArcsec), (x1 + x2) / 2, y - 6);
        ctx.restore();
      }
    }

    // Inward phase-centre-relative axis ticks on all four edges (major + minor)
    if (axisGeom) {
      const drawTick = (x1: number, y1: number, x2: number, y2: number) => {
        ctx.strokeStyle = "rgba(0,0,0,0.58)";
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
        ctx.strokeStyle = "rgba(255,255,255,0.88)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      };
      ctx.save();
      ctx.setLineDash([]);
      for (const tk of axisGeom.xMajor) {
        drawTick(tk.posPx, 0, tk.posPx, 6);
        drawTick(tk.posPx, boxPx, tk.posPx, boxPx - 6);
      }
      for (const px of axisGeom.xMinorPx) {
        drawTick(px, 0, px, 3);
        drawTick(px, boxPx, px, boxPx - 3);
      }
      for (const tk of axisGeom.yMajor) {
        drawTick(0, tk.posPx, 6, tk.posPx);
        drawTick(boxPx, tk.posPx, boxPx - 6, tk.posPx);
      }
      for (const py of axisGeom.yMinorPx) {
        drawTick(0, py, 3, py);
        drawTick(boxPx, py, boxPx - 3, py);
      }
      ctx.restore();
    }
  }, [
    preview,
    boxPx,
    dpr,
    liveView.l,
    liveView.m,
    liveFovDeg,
    liveTransform,
    tracedContours,
    axisGeom,
    imagingPasses.length,
    display.showPb,
    pbCutoff,
    display.showFov,
    display.showFootprints,
    display.showContours,
    display.showBeam,
  ]);

  // Colour bar: plain LUT gradient; ticks are placed with the exact same transfer t(v).
  useEffect(() => {
    const c = cbarRef.current;
    if (!c) return;
    paintColorbar(c, CBAR_W, boxPx, colormap);
  }, [boxPx, dpr, colormap]);

  const cbarTicks = useMemo(() => {
    const major = [
      { v: scale.vmax, t: 1, label: fmtJy(scale.vmax), cls: "major" },
      { v: unitToValue(0.5, scale), t: 0.5, label: fmtJy(unitToValue(0.5, scale)), cls: "major" },
      { v: scale.vmin, t: 0, label: fmtJy(scale.vmin), cls: "major" },
    ];
    const minor: typeof major = [];
    if (sigma > 0) {
      const ks = meta?.pb_corrected ? [0] : [0, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000];
      for (const k of ks) {
        const v = k * sigma;
        if (v <= scale.vmin || v >= scale.vmax) continue;
        minor.push({ v, t: valueToUnit(v, scale), label: k === 0 ? "0" : `${k}σ`, cls: "minor" });
      }
    }
    const minGap = 13 / Math.max(1, boxPx);
    const kept = [...major];
    for (const m of minor) if (kept.every((k) => Math.abs(k.t - m.t) > minGap)) kept.push(m);
    return kept;
  }, [scale.vmin, scale.vmax, scale.beta, scale.stretch, sigma, boxPx, meta?.pb_corrected]);

  // rAF-throttled cursor readout skipping redundant setCursorInfo updates.
  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!preview || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    hoverPendingRef.current = {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
      width: rect.width,
      height: rect.height,
    };
    if (hoverRafRef.current) return;
    hoverRafRef.current = requestAnimationFrame(() => {
      hoverRafRef.current = 0;
      const ev = hoverPendingRef.current;
      if (!ev || !preview) return;
      const { x, y, width, height } = ev;
      if (!(width > 0) || !(height > 0)) return;
      const { meta: m, data } = preview;
      const fovNow = m.fov_deg > 0 ? m.fov_deg * (renderedZoom / liveView.zoom) : 0;
      if (!(fovNow > 0)) return;

      const u = liveTransform.uvOffsetX + (x / width) * liveTransform.uvScale;
      const v = liveTransform.uvOffsetY + (y / height) * liveTransform.uvScale;
      const inTex = u >= 0 && u < 1 && v >= 0 && v < 1;
      const ix = inTex ? Math.min(m.size - 1, Math.max(0, Math.floor(u * m.size))) : -1;
      const iy = inTex ? Math.min(m.size - 1, Math.max(0, Math.floor(v * m.size))) : -1;
      const val = inTex ? data[iy * m.size + ix] : NaN;

      const centerX = (m.size / 2 + 0.5) * (width / m.size);
      const centerY = (m.size / 2 + 0.5) * (height / m.size);
      const lDeg = liveView.l - (x - centerX) * (fovNow / width);
      const mDeg = liveView.m - (y - centerY) * (fovNow / height);
      const coords = lmToRadec(lDeg, mDeg, m.center_ra_deg, m.center_dec_deg);
      if (!coords) {
        if (lastHoverKeyRef.current !== "outside") {
          lastHoverKeyRef.current = "outside";
          setCursorInfo({ coords: "Outside SIN projection", offset: "", flux: "", snr: null, pbPct: "", outside: true });
        }
        return;
      }
      const coordStr = fmtRaDec(...coords);
      const hoverKey = `${ix},${iy}|${coordStr}`;
      if (hoverKey === lastHoverKeyRef.current) return;
      lastHoverKeyRef.current = hoverKey;

      const pbGain = beamGainAt(m.pb_profile, lDeg, mDeg);
      const snrFlux = inTex ? significanceData?.[iy * m.size + ix] : undefined;
      const unit = chooseOffsetUnit(fovNow);
      const fmtOff = (deg: number) => {
        const offVal = deg * unit.scale;
        const abs = Math.abs(offVal);
        const dec = abs >= 100 ? 0 : abs >= 10 ? 1 : 2;
        return `${offVal >= 0 ? "+" : "−"}${abs.toFixed(dec)}`;
      };
      setCursorInfo({
        coords: coordStr,
        offset: `Δl ${fmtOff(lDeg)}, Δm ${fmtOff(mDeg)} ${unit.label}`,
        flux: Number.isFinite(val) ? fmtJy(val, m.unit === "Jy/beam" ? "/b" : "/px") : inTex && m.pb_corrected ? "Masked" : "—",
        snr: snrFlux != null && Number.isFinite(snrFlux) && sigma > 0 ? `${(snrFlux / sigma).toFixed(1)}σ` : null,
        pbPct: pbGain < 0.01 ? "<1%" : `${(pbGain * 100).toFixed(0)}%`,
      });
    });
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    // Wheel zoom never depends on a successful preview: after a failed request (e.g. an
    // invalid geometry that was just fixed) zooming must keep working immediately.
    const handleWheel = (e: WheelEvent) => {
      e.preventDefault();
      if (e.deltaY === 0) return;
      const now = performance.now();
      const w = wheelAccumRef.current;
      if (now - w.lastMs > 200) {
        w.accum = 0;
      }
      w.lastMs = now;

      let dir = 0;
      if (e.deltaMode !== 0 || Math.abs(e.deltaY) >= 40) {
        dir = e.deltaY < 0 ? 1 : -1;
        w.accum = 0;
      } else {
        if ((w.accum > 0 && e.deltaY < 0) || (w.accum < 0 && e.deltaY > 0)) {
          w.accum = 0;
        }
        w.accum += e.deltaY;
        if (Math.abs(w.accum) < 40) return;
        dir = w.accum < 0 ? 1 : -1;
        w.accum = 0;
      }

      const curZoom = liveView.zoom;
      const step = Math.round(Math.log2(curZoom)) + dir;
      const nextZoom = 2 ** Math.max(MIN_ZOOM_STEP, Math.min(MAX_ZOOM_STEP, step));
      if (nextZoom === curZoom) return;
      const m = preview?.meta;
      const rZoom = preview?.renderedZoom && preview.renderedZoom > 0 ? preview.renderedZoom : zoom;
      const baseFov = m ? (m.active_fov_deg > 0 ? m.active_fov_deg : m.fov_deg * rZoom) : 0;
      if (!(baseFov > 0)) {
        const cl = clampSkyPanDeg(liveView.l);
        const cm = clampSkyPanDeg(liveView.m);
        setLiveView({ zoom: nextZoom, l: cl, m: cm });
        onZoomPan(nextZoom, cl, cm);
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const fov = m && m.fov_deg > 0 ? m.fov_deg * (rZoom / curZoom) : baseFov / curZoom;
      const cxFrac = m && m.size > 0 ? (m.size / 2 + 0.5) / m.size : 0.5;
      const deltaL = (cxFrac - (e.clientX - rect.left) / rect.width) * fov;
      const deltaM = (cxFrac - (e.clientY - rect.top) / rect.height) * fov;
      const blend = 1 - curZoom / nextZoom;
      const nl = clampSkyPanDeg(liveView.l + deltaL * blend);
      const nm = clampSkyPanDeg(liveView.m + deltaM * blend);
      setLiveView({ zoom: nextZoom, l: nl, m: nm });
      onZoomPan(nextZoom, nl, nm);
    };
    canvas.addEventListener("wheel", handleWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", handleWheel);
  }, [preview, zoom, liveView.zoom, liveView.l, liveView.m, onZoomPan]);

  // Smooth 60 fps click-and-drag pan (< 4 px preserves click-to-recentre).
  const onCanvasPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0 || !preview) return;
    suppressClickRef.current = false;
    e.currentTarget.setPointerCapture(e.pointerId);
    panRef.current = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startL: liveView.l,
      startM: liveView.m,
      moved: false,
      rafId: 0,
      lastCommitMs: performance.now(),
      latestL: liveView.l,
      latestM: liveView.m,
    };
  };

  const onCanvasPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const p = panRef.current;
    if (!p || p.pointerId !== e.pointerId || !preview) return;
    const dx = e.clientX - p.startX;
    const dy = e.clientY - p.startY;
    if (!p.moved) {
      if (Math.hypot(dx, dy) < DRAG_THRESHOLD_PX) return;
      p.moved = true;
      suppressClickRef.current = true;
      setIsPanning(true);
    }
    const rect = e.currentTarget.getBoundingClientRect();
    if (!(rect.width > 0) || !(rect.height > 0) || !(liveFovDeg > 0)) return;
    const maxPan = Math.min(
      MAX_SKY_PAN_DEG,
      Math.max(
        preview.meta.active_fov_deg,
        preview.meta.pb_fwhm_deg,
        preview.meta.fov_deg * renderedZoom,
        Math.abs(p.startL) + liveFovDeg,
        Math.abs(p.startM) + liveFovDeg,
      ),
    );
    const clampPan = (v: number) =>
      maxPan > 0 ? Math.max(-maxPan, Math.min(maxPan, v)) : clampSkyPanDeg(v);
    p.latestL = clampPan(p.startL + dx * (liveFovDeg / rect.width));
    p.latestM = clampPan(p.startM + dy * (liveFovDeg / rect.height));

    if (!p.rafId) {
      p.rafId = requestAnimationFrame(() => {
        const cur = panRef.current;
        if (!cur) return;
        cur.rafId = 0;
        const nl = cur.latestL;
        const nm = cur.latestM;
        setLiveView((prev) => ({ zoom: prev.zoom, l: nl, m: nm }));
        const now = performance.now();
        if (now - cur.lastCommitMs >= PAN_COMMIT_THROTTLE_MS) {
          cur.lastCommitMs = now;
          onZoomPan(liveView.zoom, nl, nm);
        }
      });
    }
  };

  const onCanvasPointerEnd = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const p = panRef.current;
    if (!p || p.pointerId !== e.pointerId) return;
    if (p.rafId) cancelAnimationFrame(p.rafId);
    panRef.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    if (p.moved) {
      setIsPanning(false);
      commitZoomPan(liveView.zoom, p.latestL, p.latestM);
    }
  };

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (suppressClickRef.current) {
      suppressClickRef.current = false;
      return;
    }
    if (!preview || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const { meta: m } = preview;
    const fovNow = liveFovDeg > 0 ? liveFovDeg : m.fov_deg;
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const centerX = (m.size / 2 + 0.5) * (rect.width / m.size);
    const centerY = (m.size / 2 + 0.5) * (rect.height / m.size);
    const lDeg = clampSkyPanDeg(liveView.l - (x - centerX) * (fovNow / rect.width));
    const mDeg = clampSkyPanDeg(liveView.m - (y - centerY) * (fovNow / rect.height));
    commitZoomPan(liveView.zoom, lDeg, mDeg);
  };

  // Logarithmic colour-bar drag coalesced via requestAnimationFrame: < 0.2 ms GPU recolouring at 60–120 fps.
  const applyCbarDrag = (clientY: number) => {
    const d = dragRef.current;
    if (!d) return;
    const factor = 10 ** ((d.y - clientY) / 120);
    if (d.lockVmin != null && d.lockVmax != null) {
      const vmin = d.lockVmin;
      const span = Math.max(1e-30, (d.lockVmax - vmin) * Math.min(GAIN_MAX, Math.max(GAIN_MIN, factor)));
      const vmax = vmin + span;
      onDisplayChange((prev) => ({
        ...prev,
        lock: { vmin, vmax, beta: noiseAnchoredBeta(vmin, vmax, sigma) },
      }));
    } else {
      const nextGain = Math.min(GAIN_MAX, Math.max(GAIN_MIN, d.gain * factor));
      onDisplayChange((prev) => ({ ...prev, gain: nextGain }));
    }
  };

  const onCbarDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      y: e.clientY,
      gain,
      lockVmin: lock?.vmin ?? null,
      lockVmax: lock?.vmax ?? null,
    };
  };
  const onCbarMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragRef.current || !e.currentTarget.hasPointerCapture(e.pointerId)) return;
    cbarLatestYRef.current = e.clientY;
    if (cbarRafRef.current) return;
    cbarRafRef.current = requestAnimationFrame(() => {
      cbarRafRef.current = 0;
      applyCbarDrag(cbarLatestYRef.current);
    });
  };
  const onCbarUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (cbarRafRef.current) {
      cancelAnimationFrame(cbarRafRef.current);
      cbarRafRef.current = 0;
      applyCbarDrag(cbarLatestYRef.current);
    }
    dragRef.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
  };

  const pixelDilution = meta && meta.pixel_averaged && meta.psf_maj_arcsec > 0 && meta.psf_min_arcsec > 0
    ? (meta.cell_arcsec ** 2) / (1.1331 * meta.psf_maj_arcsec * meta.psf_min_arcsec)
    : null;
  const atPhaseCentre = Math.abs(liveView.l) < 1e-9 && Math.abs(liveView.m) < 1e-9;
  // Zoom needed for the display cell to sample the synthesised beam (≥ 2.5 px across
  // the PSF minor axis). The 1× FoV is the active pass FoV (= meta.fov_deg × renderedZoom).
  const baseFovDeg = meta ? (meta.active_fov_deg > 0 ? meta.active_fov_deg : meta.fov_deg * renderedZoom) : 0;
  const neededZoom = meta
    ? (() => {
        const rawNeeded = (baseFovDeg * 3600) / ((meta.size * Math.max(meta.psf_min_arcsec, 1e-4)) / 2.5);
        const target = Math.max(liveView.zoom * 2, Number.isFinite(rawNeeded) ? rawNeeded : 0);
        return Math.min(MAX_SKY_ZOOM, Math.max(MIN_SKY_ZOOM, 2 ** Math.ceil(Math.log2(target))));
      })()
    : liveView.zoom;
  const canZoomToBeam = neededZoom > liveView.zoom + 1e-9;
  /** Zoom at which the display cell samples the synthesised beam. */
  const beamZoom = neededZoom;
  const betaInSigma = sigma > 0 ? scale.beta / sigma : null;

  const inspectorVisible = canDock ? inspectorOpen : floatOpen;
  const toggleInspector = () => (canDock ? setInspectorOpen((o) => !o) : setFloatOpen((o) => !o));
  const plotW = AXIS_LEFT + boxPx + PLOT_GAP + CBAR_BLOCK;
  const contourLevelsShown = isSignedStokes ? contourLevels.filter((l) => l.k > 0) : contourLevels;
  const sqrtTop = sigma > 0 ? scale.vmax / sigma : 0;
  const customContourColor = display.contourColor !== null && !CONTOUR_SWATCHES.includes(display.contourColor);
  const contoursApplicable = !!meta && sigma > 0 && (meta.view === "restored" || meta.view === "dirty");

  return (
    <div className="sky-tab">
      {/* Toolbar: imaging pass, image product, spectral selection · go to model, display panel */}
      <div className="sky-toolbar">
        {imagingPasses.length > 1 && (
          <div className="seg" role="group" aria-label="Imaging pass">
            {imagingPasses.map((p) => {
              const pol = passStokesFromFlags(p, extraFlags[p.tag]);
              return (
                <button
                  key={p.tag}
                  className={activeTag === p.tag ? "active" : ""}
                  onClick={() => onSelectPass(p.tag)}
                  title={`Switch Sky preview to imaging pass "${p.tag}"${pol ? ` (Stokes ${pol})` : ""}`}
                >
                  {p.tag}{pol ? ` (${pol})` : ""}
                </button>
              );
            })}
          </div>
        )}
        <div className="seg" role="group" aria-label="Image product">
          {(
            [
              ["restored", "Restored"],
              ["dirty", "Dirty"],
              ["apparent", "Model × PB"],
              ["model", "Model"],
            ] as const
          ).map(([v, label]) => (
            <button key={v} className={view === v ? "active" : ""} onClick={() => onViewChange(v)}>
              {label}
            </button>
          ))}
        </div>

        {(view === "restored" || view === "dirty") && (
          <button
            type="button"
            className={`btn btn-sm ${pbCorrected ? "is-on" : ""}`}
            aria-pressed={pbCorrected}
            aria-label="PB-corrected view"
            title={
              pbCutoff > 0
                ? `Divide the full image, including noise and imaging effects, by primary-beam power. The PB cutoff in Overlays (${fmtPbPct(pbCutoff)}) sets the mask.`
                : "Divide the full image, including noise and imaging effects, by primary-beam power. The PB cutoff in Overlays is None: no cutoff (only P < 1e-6 is blanked)."
            }
            onClick={() => onPbCorrectedChange(!pbCorrected)}
          >
            PB corrected
          </button>
        )}

        <div className="seg" role="group" aria-label="Spectral selection">
          <button className={channel === null ? "active" : ""} onClick={() => onChannelChange(null)}>
            Continuum
          </button>
          <button className={channel !== null ? "active" : ""} onClick={() => onChannelChange(channel ?? Math.floor(nChannels / 2))}>
            Channel
          </button>
        </div>

        {channel !== null && (
          <div className="channel-scrub">
            <input
              type="range"
              min={0}
              max={Math.max(0, nChannels - 1)}
              value={channel}
              aria-label="Channel"
              onChange={(e) => onChannelChange(Number(e.target.value))}
            />
            <span className="mono">
              ch {channel + 1}/{nChannels}
              {preview?.meta.channel === channel && preview.meta.channel_freq_mhz != null && ` · ${fmtFreq(preview.meta.channel_freq_mhz)}`}
            </span>
          </div>
        )}

        <span className="toolbar-spacer" />

        <select
          className="select-sm"
          aria-label="Centre on model"
          value=""
          disabled={!preview?.meta.footprints.length}
          onChange={(e) => {
            const m = preview?.meta;
            const model = m?.footprints.find((fp) => fp.model_id === e.target.value);
            if (!m || !model) return;
            const extent = Math.max(model.max_l_deg - model.min_l_deg, model.max_m_deg - model.min_m_deg);
            const fit = extent > 0 ? m.active_fov_deg / (1.25 * extent) : MAX_SKY_ZOOM;
            const nextZoom = 2 ** Math.max(MIN_ZOOM_STEP, Math.min(MAX_ZOOM_STEP, Math.floor(Math.log2(fit))));
            commitZoomPan(nextZoom, (model.min_l_deg + model.max_l_deg) / 2, (model.min_m_deg + model.max_m_deg) / 2);
          }}
        >
          <option value="">Go to model…</option>
          {preview?.meta.footprints.map((fp) => (
            <option key={fp.model_id} value={fp.model_id}>{fp.name}</option>
          ))}
        </select>

        <button
          type="button"
          className={`btn btn-sm ${inspectorVisible ? "is-on" : ""}`}
          aria-pressed={inspectorVisible}
          onClick={toggleInspector}
          title={inspectorVisible ? "Hide the display panel" : "Show the display panel (colour scale, overlays, contours, export)"}
        >
          <Icon name="sliders" size={14} />
          Display
        </button>
      </div>

      <div className="sky-body" ref={stageRef}>
        <div className="sky-main">
          <div className="sky-plot-group">
            <div className="sky-axes-grid">
              {/* Left axis: ΔDec relative to phase centre (North up) */}
              <div
                className="sky-axis-y"
                style={{ width: AXIS_LEFT, height: boxPx }}
                title="Declination offset relative to phase centre (North up)"
              >
                {axisGeom?.yMajor.map((tk) =>
                  tk.posPx >= 8 && tk.posPx <= boxPx - 8 ? (
                    <span key={`y-${tk.label}-${tk.posPx.toFixed(1)}`} className="sky-tick-y" style={{ top: tk.posPx }}>
                      {tk.label}
                    </span>
                  ) : null,
                )}
              </div>

              {/* Square sky canvas: Layer 0 (WebGL2 raster) + Layer 1 (vector overlays) + zoom controls */}
              <div className="sky-canvas-wrap" style={{ width: boxPx, height: boxPx }}>
                <canvas
                  ref={rasterCanvasRef}
                  className="sky-raster-canvas"
                  style={{ width: boxPx, height: boxPx }}
                  aria-hidden="true"
                />
                <canvas
                  ref={canvasRef}
                  className="sky-overlay-canvas"
                  style={{
                    width: boxPx,
                    height: boxPx,
                    cursor: isPanning ? "grabbing" : preview ? "crosshair" : "default",
                  }}
                  onMouseMove={handleMouseMove}
                  onMouseLeave={() => {
                    if (hoverRafRef.current) {
                      cancelAnimationFrame(hoverRafRef.current);
                      hoverRafRef.current = 0;
                    }
                    lastHoverKeyRef.current = "";
                  }}
                  onPointerDown={onCanvasPointerDown}
                  onPointerMove={onCanvasPointerMove}
                  onPointerUp={onCanvasPointerEnd}
                  onPointerCancel={onCanvasPointerEnd}
                  onClick={handleClick}
                />
                {meta?.pixel_averaged && (
                  <button
                    type="button"
                    className="sky-badge"
                    style={{ zIndex: 5 }}
                    disabled={!canZoomToBeam}
                    onClick={(e) => {
                      e.stopPropagation();
                      if (canZoomToBeam) commitZoomPan(beamZoom, liveView.l, liveView.m);
                    }}
                    title={
                      `Each ${fmtAngleArcsec(meta.cell_arcsec)} display pixel averages the image over an area ` +
                      `${pixelDilution ? `${pixelDilution.toFixed(0)}× ` : ""}larger than the ${fmtAngleArcsec(meta.psf_maj_arcsec)} × ` +
                      `${fmtAngleArcsec(meta.psf_min_arcsec)} synthesised beam. Noise averages down by √N but compact sources are ` +
                      `diluted by N, so their S/N drops by ≈ √N. Zoom in until the beam spans ≥ 2 pixels to see faint ` +
                      `beam-scale sources and their σ contours at full sensitivity.`
                    }
                  >
                    Pixel-averaged{canZoomToBeam ? " · click to zoom" : ""}
                  </button>
                )}
                {busy && <span className="busy-pill">Rendering…</span>}

                <div className="sky-hud zoom-hud" role="group" aria-label="Zoom" title="Mouse wheel zooms about the cursor · drag to pan · click to recentre">
                  <button
                    type="button"
                    aria-label="Zoom out"
                    disabled={liveView.zoom <= MIN_SKY_ZOOM + 1e-9}
                    onClick={() =>
                      commitZoomPan(
                        Math.max(MIN_SKY_ZOOM, liveView.zoom / 2),
                        liveView.l,
                        liveView.m,
                      )
                    }
                  >
                    <Icon name="minus" size={15} />
                  </button>
                  <span className="zoom-readout">{formatZoomLabel(liveView.zoom)}</span>
                  <button
                    type="button"
                    aria-label="Zoom in"
                    disabled={liveView.zoom >= MAX_SKY_ZOOM}
                    onClick={() => commitZoomPan(Math.min(MAX_SKY_ZOOM, liveView.zoom * 2), liveView.l, liveView.m)}
                  >
                    <Icon name="plus" size={15} />
                  </button>
                  <span className="hud-sep" aria-hidden />
                  <button
                    type="button"
                    aria-label="Fit whole field"
                    title="Fit the whole field (1×, phase centre)"
                    disabled={Math.abs(liveView.zoom - 1) < 1e-9 && atPhaseCentre}
                    onClick={() => commitZoomPan(1, 0, 0)}
                  >
                    <Icon name="fit" size={15} />
                  </button>
                  <button
                    type="button"
                    aria-label="Recentre on phase centre"
                    title="Recentre on the phase centre (keeps zoom)"
                    disabled={atPhaseCentre}
                    onClick={() => commitZoomPan(liveView.zoom, 0, 0)}
                  >
                    <Icon name="target" size={15} />
                  </button>
                </div>
              </div>

              {/* Shared axis unit indicator in bottom-left dead corner */}
              <div
                className="sky-axis-corner"
                style={{ width: AXIS_LEFT, height: AXIS_BOTTOM }}
                title="Axis offsets relative to phase centre (ΔRA East-left, ΔDec North-up)"
              >
                {axisGeom ? `Δ ${axisGeom.unit.label}` : ""}
              </div>

              {/* Bottom axis: ΔRA relative to phase centre (East left) */}
              <div
                className="sky-axis-x"
                style={{ width: boxPx, height: AXIS_BOTTOM }}
                title="Right Ascension offset relative to phase centre (East left)"
              >
                {axisGeom?.xMajor.map((tk) =>
                  tk.posPx >= 16 && tk.posPx <= boxPx - 16 ? (
                    <span key={`x-${tk.label}-${tk.posPx.toFixed(1)}`} className="sky-tick-x" style={{ left: tk.posPx }}>
                      {tk.label}
                    </span>
                  ) : null,
                )}
              </div>
            </div>

            {/* Draggable vertical colour bar with transfer-exact ticks */}
            <div className="cbar-wrap" style={{ height: boxPx, width: CBAR_BLOCK, marginBottom: AXIS_BOTTOM }}>
              <canvas
                ref={cbarRef}
                title="Drag up/down to raise/lower vmax (logarithmic) · double-click to reset"
                style={{
                  width: CBAR_W,
                  height: boxPx,
                  borderRadius: 2,
                  outline: "1px solid var(--border)",
                  cursor: "ns-resize",
                  touchAction: "none",
                }}
                onPointerDown={onCbarDown}
                onPointerMove={onCbarMove}
                onPointerUp={onCbarUp}
                onPointerCancel={onCbarUp}
                onDoubleClick={resetScale}
              />
              <div className="cbar-ticks">
                {cbarTicks.map((tk) => (
                  <span key={`${tk.cls}-${tk.label}-${tk.t.toFixed(4)}`} className={`cbar-tick ${tk.cls}`} style={{ top: `${(1 - tk.t) * 100}%` }}>
                    {tk.label}
                  </span>
                ))}
              </div>
            </div>
          </div>

          {/* Fixed-height cursor readout under the image (keeps the last position on mouse leave) */}
          <div
            className="sky-readout mono"
            style={{ width: plotW, paddingLeft: AXIS_LEFT }}
            title="Hover the image for coordinates, flux & primary-beam response · drag to pan · wheel to zoom · click to recentre"
          >
            <span className="sky-readout-cursor">
              {cursorInfo ? (
                cursorInfo.outside ? (
                  <span className="sky-side-muted">Outside the SIN projection</span>
                ) : (
                  <>
                    <span>{cursorInfo.coords}</span>
                    <span className="sky-side-muted">{cursorInfo.offset}</span>
                    <span>
                      <strong>{cursorInfo.flux}</strong>
                      {cursorInfo.snr && <span className="sky-side-muted"> ({cursorInfo.snr})</span>}
                    </span>
                    <span className="sky-side-muted">PB {cursorInfo.pbPct}</span>
                  </>
                )
              ) : (
                <span className="sky-side-muted sky-readout-hint">Hover the image for coordinates and flux</span>
              )}
            </span>
            {meta && (
              <span className="sky-readout-stats">
                <span title="Display pixel size of the rendered preview">cell {fmtAngleArcsec(meta.cell_arcsec)}</span>
                <span
                  className={sigmaRefMode === "display" && sigma > 0 ? "sky-readout-ref" : undefined}
                  title={
                    "Displayed σ: thermal noise rms of the apparent preview pixels. Zoomed out, each display " +
                    "pixel averages many beams, so this falls below the image noise." +
                    (sigmaRefMode === "display" && sigma > 0 ? " Anchors the colour scale and σ contours." : "")
                  }
                >
                  σ<sub>disp</sub> {displaySigma > 0 ? fmtJy(displaySigma, "/b") : "—"}
                </span>
                {imageSigma > 0 && (
                  <span
                    className={sigmaRefMode === "image" ? "sky-readout-ref" : undefined}
                    title={
                      "Image σ: thermal noise of the full-resolution apparent image (the same at every zoom)" +
                      (meta.noise_drawn === false ? "; preview noise is off, so it is not drawn" : "") +
                      "." +
                      (sigmaRefMode === "image"
                        ? sigma > imageSigma * 1.0005
                          ? ` Combined in quadrature with the full-resolution artefact layer rms, σ = ${fmtJy(sigma, "/b")} anchors the colour scale and σ contours.`
                          : " Anchors the colour scale and σ contours."
                        : "")
                    }
                  >
                    σ<sub>img</sub> {fmtJy(imageSigma, "/b")}
                  </span>
                )}
                <span title={`UV gridding kernel: ${meta.gridding}`}>{meta.gridding === "kaiser_bessel" ? "KB" : meta.gridding}</span>
                {smearing && (meta.view === "restored" || meta.view === "dirty") && meta.smearing && (
                  <span
                    className="sky-readout-tag"
                    title="Realistic bandwidth and time-average smearing is enabled (Imaging effects in the setup panel)"
                  >
                    smearing
                  </span>
                )}
                {residuals && meta.view === "restored" && meta.residuals && (
                  <span
                    className="sky-readout-tag"
                    title="CLEAN residuals are drawn (Imaging effects in the setup panel)"
                  >
                    residuals
                  </span>
                )}
                {(meta.view === "restored" || meta.view === "dirty") &&
                  meta.calibration &&
                  (meta.calibration.amp_rms_pct > 0 || meta.calibration.phase_rms_deg > 0) && (
                    <span
                      className="sky-readout-tag"
                      title={
                        `Experimental calibration errors are active: ${meta.calibration.amp_rms_pct}% amp, ` +
                        `${meta.calibration.phase_rms_deg}° phase, ${meta.calibration.interval_s} s interval (Imaging effects in the setup panel)`
                      }
                    >
                      cal errors
                    </span>
                  )}
                {meta.view === "dirty" && (meta.residuals?.dropped_count ?? 0) > 0 && (
                  <span
                    className="sky-readout-tag"
                    title={
                      `${meta.residuals!.dropped_count.toLocaleString()} catalogue sources lie beyond 1.5 image widths ` +
                      `of the phase centre (${fmtJy(meta.residuals!.dropped_flux_jy ?? 0)} after the primary beam) ` +
                      "and are not drawn. Every source closer in is, including those outside the image."
                    }
                  >
                    {meta.residuals!.dropped_count.toLocaleString()} far src not drawn
                  </span>
                )}
              </span>
            )}
          </div>
        </div>

        {/* Inspector: docked column when there is room, otherwise a panel floating over the image */}
        {inspectorVisible && (
          <aside className={`sky-inspector ${canDock ? "docked" : "floating"}`} aria-label="Sky display controls">
            {!canDock && (
              <button type="button" className="btn btn-ghost btn-icon sky-inspector-close" aria-label="Close the display panel" onClick={() => setFloatOpen(false)}>
                <Icon name="x" size={14} />
              </button>
            )}
            <section className="insp-section">
              <h3>Colour scale</h3>
              <div className="insp-grid2">
                <label className="insp-field">
                  <span>Colour map</span>
                  <select
                    value={colormap}
                    onChange={(e) => set({ colormap: e.target.value as ColormapId })}
                    className="select-sm"
                    aria-label="Colour map"
                  >
                    {COLORMAP_OPTIONS.map((opt) => (
                      <option key={opt.id} value={opt.id}>{opt.label}</option>
                    ))}
                  </select>
                </label>
                <label className="insp-field">
                  <span>Stretch</span>
                  <select
                    value={stretch}
                    onChange={(e) => set({ stretch: e.target.value as StretchMode })}
                    className="select-sm"
                    aria-label="Display stretch"
                    title="Display stretch. asinh is noise-anchored: linear within ~3σ, logarithmic above."
                  >
                    <option value="asinh">asinh (3σ)</option>
                    <option value="sqrt">sqrt</option>
                    <option value="linear">linear</option>
                  </select>
                </label>
              </div>
              <div className="seg seg-full sky-clip-seg" role="group" aria-label="Scale clip preset">
                {SCALE_PRESETS.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    className={!lock && scaleMode === p.id && gain === 1 ? "active" : ""}
                    disabled={p.id === "faint" && !(sigma > 0)}
                    onClick={() => applyPreset(p.id)}
                    title={p.title}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
              <div className="insp-row sky-sigma-ref">
                <span
                  className="sky-sigma-ref-label"
                  title="The reference noise anchors the Auto scale and σ contours"
                >
                  {meta?.pb_corrected ? "σ₀ centre" : "σ ref"}
                </span>
                <div className="seg seg-sm" role="group" aria-label="Noise σ reference">
                  <button
                    type="button"
                    className={sigmaRefMode === "image" ? "active" : ""}
                    aria-pressed={sigmaRefMode === "image"}
                    onClick={() => set({ sigmaRef: "image" })}
                    title={
                      "Image (default, as in CARTA): σ of the full-resolution image, the same at every zoom. " +
                      "CLEAN residuals and calibration scatter add their full-resolution rms in quadrature when drawn."
                    }
                  >
                    Image
                  </button>
                  <button
                    type="button"
                    className={sigmaRefMode === "display" ? "active" : ""}
                    aria-pressed={sigmaRefMode === "display"}
                    onClick={() => set({ sigmaRef: "display" })}
                    title={
                      "Display: measured σ of the pixels as drawn. When zoomed out this is smaller than the image " +
                      "noise (each pixel averages many beams), so faint smooth emission looks brighter and crosses " +
                      "more σ contours; the scale changes with zoom."
                    }
                  >
                    Display
                  </button>
                </div>
                <span className="sky-side-meta mono" title={meta?.pb_corrected ? "Reference σ₀ at the pointing centre. Local σ = σ₀/P." : "σ used for the colour scale and σ contours (Jy/beam)"}>
                  {sigma > 0 ? fmtJy(sigma) : "—"}
                </span>
              </div>
              <div className="sky-bounds-grid">
                <label className="insp-field">
                  <span>Min</span>
                  <input
                    type="text"
                    inputMode="decimal"
                    className="mono sky-bound-input"
                    disabled={!meta}
                    aria-label="Minimum display flux"
                    value={editingBound === "min" ? minDraft : meta ? fmtEditableNumber(scale.vmin * activeUnit.factor) : ""}
                    onFocus={() => {
                      const init = meta ? fmtEditableNumber(scale.vmin * activeUnit.factor) : "";
                      skipBoundBlurRef.current = false;
                      initialBoundDraftRef.current = init;
                      setMinDraft(init);
                      setEditingBound("min");
                    }}
                    onChange={(e) => setMinDraft(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        skipBoundBlurRef.current = true;
                        commitManualBound("min", minDraft);
                        setEditingBound(null);
                        e.currentTarget.blur();
                      } else if (e.key === "Escape") {
                        e.preventDefault();
                        skipBoundBlurRef.current = true;
                        setEditingBound(null);
                        e.currentTarget.blur();
                      }
                    }}
                    onBlur={() => {
                      if (skipBoundBlurRef.current) {
                        skipBoundBlurRef.current = false;
                        return;
                      }
                      if (editingBound === "min") {
                        commitManualBound("min", minDraft);
                        setEditingBound(null);
                      }
                    }}
                  />
                </label>
                <label className="insp-field">
                  <span>Max</span>
                  <input
                    type="text"
                    inputMode="decimal"
                    className="mono sky-bound-input"
                    disabled={!meta}
                    aria-label="Maximum display flux"
                    value={editingBound === "max" ? maxDraft : meta ? fmtEditableNumber(scale.vmax * activeUnit.factor) : ""}
                    onFocus={() => {
                      const init = meta ? fmtEditableNumber(scale.vmax * activeUnit.factor) : "";
                      skipBoundBlurRef.current = false;
                      initialBoundDraftRef.current = init;
                      setMaxDraft(init);
                      setEditingBound("max");
                    }}
                    onChange={(e) => setMaxDraft(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        skipBoundBlurRef.current = true;
                        commitManualBound("max", maxDraft);
                        setEditingBound(null);
                        e.currentTarget.blur();
                      } else if (e.key === "Escape") {
                        e.preventDefault();
                        skipBoundBlurRef.current = true;
                        setEditingBound(null);
                        e.currentTarget.blur();
                      }
                    }}
                    onBlur={() => {
                      if (skipBoundBlurRef.current) {
                        skipBoundBlurRef.current = false;
                        return;
                      }
                      if (editingBound === "max") {
                        commitManualBound("max", maxDraft);
                        setEditingBound(null);
                      }
                    }}
                  />
                </label>
                <label className="insp-field">
                  <span>Unit</span>
                  <select
                    className="select-sm sky-unit-select"
                    aria-label="Display flux unit"
                    title={`Flux unit (${meta?.unit === "Jy/pixel" ? "per pixel" : "per beam"})`}
                    value={activeUnit.id}
                    onChange={(e) => setUserFluxUnit(e.target.value as FluxUnitId)}
                  >
                    {FLUX_UNITS.map((u) => (
                      <option key={u.id} value={u.id}>{u.label}</option>
                    ))}
                  </select>
                </label>
              </div>
              <div className="insp-row">
                <span className="sky-side-meta mono">
                  {meta && stretch === "asinh"
                    ? `β ${fmtJy(scale.beta)}${betaInSigma != null ? ` (${betaInSigma.toFixed(1)}σ)` : ""}`
                    : meta ? `${meta.unit}` : ""}
                </span>
                <Switch
                  on={!!lock}
                  onChange={toggleLock}
                  label="Lock scale"
                  title={lock
                    ? "Scale frozen in physical units across zooms, channels, views and edits. Click to unlock."
                    : "Freeze the current [min, max, β] in physical units"}
                />
              </div>
            </section>

            <section className="insp-section">
              <h3>Overlays</h3>
              <div className="chip-row overlay-chips" role="group" aria-label="Sky overlays">
                <button
                  type="button"
                  className={`chip ${display.showPb ? "active" : ""}`}
                  aria-pressed={display.showPb}
                  onClick={() => set({ showPb: !display.showPb })}
                  title={
                    pbCutoff > 0
                      ? `Primary-beam 50% and ${fmtPbPct(pbCutoff)} contours`
                      : "Primary-beam 50% contour"
                  }
                >
                  PB
                </button>
                <button
                  type="button"
                  className={`chip ${display.showFov ? "active" : ""}`}
                  aria-pressed={display.showFov}
                  onClick={() => set({ showFov: !display.showFov })}
                  title="Active imaging-pass field of view"
                >
                  FoV
                </button>
                <button
                  type="button"
                  className={`chip ${display.showFootprints ? "active" : ""}`}
                  aria-pressed={display.showFootprints}
                  onClick={() => set({ showFootprints: !display.showFootprints })}
                  title="Sky-model footprints"
                >
                  Footprints
                </button>
                <button
                  type="button"
                  className={`chip ${display.showBeam ? "active" : ""}`}
                  aria-pressed={display.showBeam}
                  onClick={() => set({ showBeam: !display.showBeam })}
                  title="Synthesised beam, scale bar & N/E compass"
                >
                  Beam
                </button>
                <button
                  type="button"
                  className={`chip ${display.showContours ? "active" : ""}`}
                  aria-pressed={display.showContours}
                  onClick={() => set({ showContours: !display.showContours })}
                  title="Contours in multiples of the selected noise reference, evaluated locally for PB-corrected images"
                >
                  σ contours
                </button>
              </div>
              {(() => {
                const matchedOpt = PB_CUTOFF_OPTIONS.find((o) => Math.abs(o.value - pbCutoff) < 1e-9);
                const selectedVal = matchedOpt ? matchedOpt.value : pbCutoff;
                const opts = matchedOpt
                  ? PB_CUTOFF_OPTIONS
                  : [
                      PB_CUTOFF_OPTIONS[0],
                      ...[...PB_CUTOFF_OPTIONS.slice(1), { value: pbCutoff, label: fmtPbPct(pbCutoff) }]
                        .sort((a, b) => b.value - a.value),
                    ];
                const pbCutoffTitle = pbCutoffFromFlag
                  ? "set by -primary-beam-limit in the WSClean parameters"
                  : "Minimum primary-beam power retained in the PB-corrected view. None: no cutoff (only P < 1e-6 is blanked).";
                return (
                  <label className="insp-row overlay-pb-cutoff" title={pbCutoffTitle}>
                    <span>PB cutoff</span>
                    <select
                      className="select-sm"
                      aria-label="PB cutoff"
                      value={selectedVal}
                      disabled={pbCutoffFromFlag}
                      onChange={(e) => onPbCutoffChange(Number(e.target.value))}
                      title={pbCutoffTitle}
                    >
                      {opts.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </label>
                );
              })()}
              {pbCorrected && pbCutoff > 0 && meta?.pb_profile && pbCutoff < meta.pb_profile.valid_down_to_power && (
                <small className="sky-side-meta">Cutoff below beam model validity</small>
              )}
              {display.showContours && (
                <div className="insp-sub">
                  <div className="seg seg-full" role="group" aria-label="Contour levels">
                    <button
                      type="button"
                      className={!sqrtMode ? "active" : ""}
                      onClick={() => set({ contourMode: "levels" })}
                      title="Automatic confusion-aware ladder, or your own list of σ levels"
                    >
                      Levels
                    </button>
                    <button
                      type="button"
                      className={sqrtMode ? "active" : ""}
                      onClick={() => set({ contourMode: "sqrt" })}
                      title="Geometric steps of √N from a base σ level up to the colour-scale maximum"
                    >
                      √N steps
                    </button>
                  </div>
                  {sqrtMode && (
                    <div className="insp-grid2">
                      <label className="insp-field">
                        <span>From</span>
                        <select
                          value={display.contourBase}
                          onChange={(e) => set({ contourBase: Number(e.target.value) })}
                          className="select-sm"
                          aria-label="Lowest contour level (σ)"
                        >
                          {SQRT_BASES.map((b) => (
                            <option key={b} value={b}>{b}σ</option>
                          ))}
                        </select>
                      </label>
                      <div className="insp-field">
                        <span>Step ×</span>
                        <div className="seg seg-full seg-tight" role="group" aria-label="Contour step factor">
                          {SQRT_STEPS.map((n) => (
                            <button
                              key={n}
                              type="button"
                              className={display.contourStepN === n ? "active" : ""}
                              onClick={() => set({ contourStepN: n })}
                              title={`Each level is ${sqrtLabel(n)} = ${Math.sqrt(n).toFixed(3)} × the previous one`}
                            >
                              {sqrtLabel(n)}
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}
                  <Switch
                    on={(isSignedStokes || display.showNegContour) && display.showContours}
                    disabled={isSignedStokes}
                    onChange={() => set({ showNegContour: !display.showNegContour })}
                    label={isSignedStokes ? "Symmetric ±σ" : "Negative −σ (dashed)"}
                    title={
                      isSignedStokes
                        ? "Symmetric negative dashed contours are enabled automatically for Stokes Q/U/V"
                        : "Dashed negative contour"
                    }
                  />
                  {contoursApplicable ? (
                    <>
                      {contourLevelsShown.length > 0 ? (
                        <>
                          <div className="sky-side-meta">
                            {sqrtMode ? (
                              <>
                                {fmtSigmaK(display.contourBase)}σ × ({sqrtLabel(display.contourStepN)})<sup>n</sup> ·{" "}
                                {activeContourSigmas.length} {activeContourSigmas.length === 1 ? "level" : "levels"} up to the
                                colour max ({fmtSigmaK(sqrtTop)}σ){isSignedStokes || display.showNegContour ? ", ± dashed" : ""} ={" "}
                                <b className="mono">
                                  {activeContourSigmas.length > 1
                                    ? `${fmtJy(activeContourSigmas[0] * sigma)} … ${fmtJy(activeContourSigmas[activeContourSigmas.length - 1] * sigma, "/b")}`
                                    : fmtJy(activeContourSigmas[0] * sigma, "/b")}
                                </b>
                                {activeContourSigmas.length >= MAX_SQRT_LEVELS && " (capped)"}
                              </>
                            ) : (
                              <>
                                {isSignedStokes
                                  ? `±(${contourLevelsShown.map((l) => fmtSigmaK(l.k)).join(", ")})σ = ±`
                                  : `${contourLevels.map((l) => l.label.replace("σ", "")).join(", ")}σ = `}
                                <b className="mono">{fmtJyList(contourLevelsShown.map((l) => l.k * sigma))}</b>
                              </>
                            )}
                            {meta?.pb_corrected && " at pointing centre. Local σ = σ₀/P."}
                          </div>
                          {sqrtMode && contourLevelsShown.length > 8 ? (
                            <div className="contour-strip" aria-label="Contour levels">
                              {contourLevelsShown.map((l) => (
                                <i
                                  key={l.label}
                                  className={l.dash.length ? "dashed" : ""}
                                  style={{ background: l.dash.length ? undefined : l.color, borderColor: l.color }}
                                  title={l.label}
                                />
                              ))}
                            </div>
                          ) : (
                            <div className="sky-contour-keys">
                              {contourLevelsShown.map((l) => (
                                <span key={l.label} className="contour-key sky-contour-chip">
                                  <i
                                    className={`${l.dash.length ? "dashed" : ""}${isDarkColor(l.color) || l.color === "#ffffff" ? " outlined" : ""}`}
                                    style={{ borderTopColor: l.color }}
                                  />
                                  <span>{isSignedStokes ? `±${l.label}` : l.label}</span>
                                  {l.k > 0 && !sqrtMode && (
                                    <button
                                      type="button"
                                      className="sky-contour-rm"
                                      aria-label={`Remove ${l.label} contour`}
                                      title={`Remove ${l.label} contour`}
                                      onClick={() => removeContourLevel(l.k)}
                                    >
                                      ×
                                    </button>
                                  )}
                                </span>
                              ))}
                            </div>
                          )}
                        </>
                      ) : (
                        <div className="sky-side-meta">No contour levels set.</div>
                      )}
                      {!sqrtMode && (
                        <div className="sky-contour-add">
                          <input
                            type="text"
                            inputMode="decimal"
                            className="mono sky-bound-input"
                            placeholder="Add σ (e.g. 20)"
                            aria-label="Add contour sigma level"
                            value={contourInput}
                            onChange={(e) => setContourInput(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") {
                                e.preventDefault();
                                addContourLevels();
                              }
                            }}
                          />
                          <button
                            type="button"
                            className="btn btn-sm"
                            disabled={!contourInput.trim()}
                            onClick={addContourLevels}
                            title="Add one or more σ levels (e.g. 20 or 5, 15, 50)"
                          >
                            Add
                          </button>
                          {display.customContours !== null && (
                            <button
                              type="button"
                              className="btn btn-sm btn-ghost"
                              onClick={() => set({ customContours: null })}
                              title="Restore automatic σ contour levels"
                            >
                              Auto
                            </button>
                          )}
                        </div>
                      )}
                    </>
                  ) : (
                    <div className="sky-side-meta">
                      {meta && !(sigma > 0)
                        ? "Contours need thermal noise."
                        : "Contours are drawn on Restored and Dirty."}
                    </div>
                  )}
                  <div className="contour-colors" role="group" aria-label="Contour colour">
                    <span className="contour-colors-label">Colour</span>
                    <button
                      type="button"
                      className={`contour-auto ${display.contourColor === null ? "active" : ""}`}
                      onClick={() => set({ contourColor: null })}
                      title={sqrtMode ? "Automatic: cyan → yellow → white ramp by level" : "Automatic: a distinct colour per level"}
                      aria-pressed={display.contourColor === null}
                    >
                      Auto
                    </button>
                    {CONTOUR_SWATCHES.map((c) => (
                      <button
                        key={c}
                        type="button"
                        className={`contour-swatch ${display.contourColor === c ? "active" : ""}`}
                        style={{ background: c }}
                        onClick={() => set({ contourColor: c })}
                        aria-label={`All contours in ${c}`}
                        aria-pressed={display.contourColor === c}
                        title={`All contours in ${c}`}
                      />
                    ))}
                    <label
                      className={`contour-swatch contour-picker ${customContourColor ? "active" : ""}`}
                      style={customContourColor ? { background: display.contourColor ?? undefined } : undefined}
                      title="Pick any colour"
                    >
                      <input
                        type="color"
                        value={display.contourColor ?? "#22d3ee"}
                        onChange={(e) => set({ contourColor: e.target.value })}
                        aria-label="Custom contour colour"
                      />
                    </label>
                  </div>
                </div>
              )}
            </section>

            <section className="insp-section">
              <h3>Preview &amp; export</h3>
              <div className="insp-row">
                <label className="insp-inline">
                  <span>Grid</span>
                  <select
                    value={size}
                    onChange={(e) => onSizeChange(Number(e.target.value))}
                    className="select-sm"
                    aria-label="Preview resolution"
                    title="Preview grid size (pixels)"
                  >
                    <option value={256}>256 px</option>
                    <option value={512}>512 px</option>
                  </select>
                </label>
                <button className="btn btn-sm btn-ghost" onClick={onNewNoise} title="Generate a new thermal-noise realisation">
                  <Icon name="refresh" size={14} />
                  New noise
                </button>
              </div>
              <div className="insp-grid2">
                <button
                  className="btn btn-sm"
                  disabled={!preview}
                  onClick={() => downloadCanvasPng([rasterCanvasRef.current, canvasRef.current], `skasim-sky-${view}.png`)}
                  title="Download the displayed sky image as PNG"
                >
                  <Icon name="download" size={14} />
                  PNG
                </button>
                <button
                  className="btn btn-sm"
                  disabled={!preview || fitsBusy}
                  onClick={onDownloadFits}
                  title={
                    isCubePass && nChannels > 1
                      ? `Download displayed screen region as a 3D FITS spectral cube (${nChannels} ch, ${size}×${size})`
                      : `Download displayed screen region as a 2D FITS image (${size}×${size})`
                  }
                >
                  <Icon name="download" size={14} />
                  {fitsBusy ? "FITS…" : isCubePass && nChannels > 1 ? "FITS cube" : "FITS"}
                </button>
              </div>
            </section>
          </aside>
        )}
      </div>
    </div>
  );
}
