import { useEffect, useMemo, useRef, useState } from "react";
import type { ImagingPassConfig, PreviewResult, PreviewView } from "../../api/client";
import { downloadCanvasPng } from "../../utils/canvasExport";
import {
  COLORMAP_OPTIONS,
  noiseAnchoredBeta,
  paintColorbar,
  unitToValue,
  valueToUnit,
  type ColormapId,
  type DisplayScale,
  type StretchMode,
} from "../../utils/colormaps";
import { contourPath, strokeWithHalo } from "../../utils/contours";
import { lmToRadec, sinRadiusDeg } from "../../utils/skyProjection";
import { fmtAngleArcsec, fmtFreq, fmtJy, fmtRaDec, modelColor } from "../../utils/format";
import { SkyRasterRenderer } from "../../utils/webglRaster";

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
    title: "asinh: noise-anchored to peak (β = 3σ); sqrt/linear: 99.97th percentile",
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
  showBeam: boolean;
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
  showBeam: true,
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

const AXIS_LEFT = 56;
const AXIS_BOTTOM = 26;
const CBAR_W = 14;
const CBAR_BLOCK = 84;
const SIDE_W = 238;

const CONTOUR_LADDERS: number[][] = [
  [3, 5, 10],
  [10, 30, 100],
  [30, 100, 300],
  [100, 300, 1000],
];
const CONTOUR_COLORS = ["#22d3ee", "#facc15", "#ffffff", "#fb923c", "#f472b6", "#a3e635"];
const NEG_CONTOUR_COLORS = ["#67e8f9", "#fde047", "#e2e8f0", "#fdba74", "#f9a8d4", "#bef264"];

const HIST_BINS = 2048;
const HIST_SCRATCH = new Uint32Array(HIST_BINS);
const HIST_BIN_MIN = new Float32Array(HIST_BINS);
const HIST_BIN_MAX = new Float32Array(HIST_BINS);
const HIST_SLOT_OF_BIN = new Int8Array(HIST_BINS);
const MAX_ZOOM_SLOTS = 7;
const HIST_SLOT_MIN = new Float64Array(MAX_ZOOM_SLOTS);
const HIST_SLOT_SCALE = new Float64Array(MAX_ZOOM_SLOTS);
const HIST_FINE = new Uint32Array(MAX_ZOOM_SLOTS * HIST_BINS);
const HIST_FINE_MIN = new Float32Array(MAX_ZOOM_SLOTS * HIST_BINS);
const HIST_FINE_MAX = new Float32Array(MAX_ZOOM_SLOTS * HIST_BINS);
const QUANTILE_FRACS = [0.0025, 0.005, 0.025, 0.975, 0.995, 0.9975, 0.9997] as const;
const PAN_COMMIT_THROTTLE_MS = 90;
const DRAG_THRESHOLD_PX = 4;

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

/** Maximum sky-preview zoom (backend /api/preview accepts zoom ≤ 256). */
export const MAX_SKY_ZOOM = 256;
const MAX_ZOOM_STEP = Math.log2(MAX_SKY_ZOOM);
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

export function SkyPreviewTab({
  preview,
  busy,
  imagingPasses,
  activeTag,
  extraFlags,
  onSelectPass,
  view,
  onViewChange,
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

  const [boxPx, setBoxPx] = useState(520);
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
    const cz = Number.isFinite(nz) ? Math.min(MAX_SKY_ZOOM, Math.max(1, nz)) : 1;
    const cl = Number.isFinite(nl) ? nl : 0;
    const cm = Number.isFinite(nm) ? nm : 0;
    setLiveView({ zoom: cz, l: cl, m: cm });
    onZoomPan(cz, cl, cm);
  };

  // Keep the sky canvas strictly square at any viewport size (room for axes, colour bar & right panel).
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        const wide = width >= 660;
        const availW = wide
          ? width - AXIS_LEFT - CBAR_BLOCK - SIDE_W - 24
          : width - AXIS_LEFT - CBAR_BLOCK - 14;
        const availH = wide
          ? height - AXIS_BOTTOM - 4
          : Math.max(240, height - AXIS_BOTTOM - 210);
        const side = Math.max(220, Math.floor(Math.min(availW, availH)));
        setBoxPx(side);
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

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

  const sigma = meta?.sigma_jy ?? 0;
  const stokes = meta?.stokes ?? "I";
  const isSignedStokes = stokes === "Q" || stokes === "U" || stokes === "V";

  // Zero-allocation O(N) 2048-bin histogram for CARTA/DS9 clip percentiles & O(1) autoLadder.
  const histStats = useMemo(() => {
    if (!preview) return null;
    const { data, meta: pm } = preview;
    const sig = pm.sigma_jy;
    const signed = pm.stokes === "Q" || pm.stokes === "U" || pm.stokes === "V";

    let min = Infinity;
    let peak = -Infinity;
    let nValid = 0;
    for (let i = 0; i < data.length; i++) {
      const v = data[i];
      if (v !== v || v === Infinity || v === -Infinity) continue;
      if (v < min) min = v;
      if (v > peak) peak = v;
      nValid++;
    }

    if (nValid === 0) {
      return {
        peak: 1e-6,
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

    const canCountContours = sig > 0 && (pm.view === "restored" || pm.view === "dirty");
    if (!(peak > min)) {
      let ladder = CONTOUR_LADDERS[0];
      if (canCountContours) {
        const tv = signed ? Math.abs(min) : min;
        for (const cand of CONTOUR_LADDERS) {
          ladder = cand;
          if (tv < cand[0] * sig) break;
        }
      }
      return {
        peak,
        min,
        p01: min,
        p05: min,
        p50: min,
        p95: min,
        p99: min,
        p995: min,
        p9997: min,
        q0025: min,
        q9975: min,
        q005: min,
        q995: min,
        q025: min,
        q975: min,
        ladder,
      };
    }

    HIST_SCRATCH.fill(0);
    HIST_BIN_MIN.fill(Infinity);
    HIST_BIN_MAX.fill(-Infinity);
    const span = peak - min;
    const binScale = (HIST_BINS - 1e-7) / span;
    let c0 = 0;
    let c1 = 0;
    let c2 = 0;
    let c3 = 0;

    if (canCountContours) {
      const t0 = CONTOUR_LADDERS[0][0] * sig;
      const t1 = CONTOUR_LADDERS[1][0] * sig;
      const t2 = CONTOUR_LADDERS[2][0] * sig;
      const t3 = CONTOUR_LADDERS[3][0] * sig;
      for (let i = 0; i < data.length; i++) {
        const v = data[i];
        if (v !== v || v === Infinity || v === -Infinity) continue;
        let b = ((v - min) * binScale) | 0;
        if (b < 0) b = 0;
        else if (b >= HIST_BINS) b = HIST_BINS - 1;
        HIST_SCRATCH[b]++;
        if (v < HIST_BIN_MIN[b]) HIST_BIN_MIN[b] = v;
        if (v > HIST_BIN_MAX[b]) HIST_BIN_MAX[b] = v;
        const tv = signed ? (v < 0 ? -v : v) : v;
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
    } else {
      for (let i = 0; i < data.length; i++) {
        const v = data[i];
        if (v !== v || v === Infinity || v === -Infinity) continue;
        let b = ((v - min) * binScale) | 0;
        if (b < 0) b = 0;
        else if (b >= HIST_BINS) b = HIST_BINS - 1;
        HIST_SCRATCH[b]++;
        if (v < HIST_BIN_MIN[b]) HIST_BIN_MIN[b] = v;
        if (v > HIST_BIN_MAX[b]) HIST_BIN_MAX[b] = v;
      }
    }

    // Two-pass O(N) adaptive zoom histogram: refine only the <= 7 coarse bins hit by our
    // display quantiles into 2048 sub-bins each (4.19M effective bins + exact [min, max] per bin),
    // preventing quantile smearing on 100,000:1 HDR maps and zero-inflated noiseless models.
    HIST_SLOT_OF_BIN.fill(-1);
    const qBins = [0, 0, 0, 0, 0, 0, 0];
    const qCumBefore = [0, 0, 0, 0, 0, 0, 0];
    let nSlots = 0;

    for (let qi = 0; qi < QUANTILE_FRACS.length; qi++) {
      const pos = QUANTILE_FRACS[qi] * Math.max(0, nValid - 1);
      const targetK = Math.floor(pos);
      let cum = 0;
      let hitBin = HIST_BINS - 1;
      for (let b = 0; b < HIST_BINS; b++) {
        const count = HIST_SCRATCH[b];
        if (count > 0 && cum + count > targetK) {
          hitBin = b;
          break;
        }
        cum += count;
      }
      qBins[qi] = hitBin;
      qCumBefore[qi] = cum;
      if (
        HIST_SCRATCH[hitBin] > 1 &&
        HIST_BIN_MAX[hitBin] > HIST_BIN_MIN[hitBin] &&
        HIST_SLOT_OF_BIN[hitBin] < 0 &&
        nSlots < MAX_ZOOM_SLOTS
      ) {
        const slot = nSlots++;
        HIST_SLOT_OF_BIN[hitBin] = slot;
        const bMin = HIST_BIN_MIN[hitBin];
        const bMax = HIST_BIN_MAX[hitBin];
        HIST_SLOT_MIN[slot] = bMin;
        HIST_SLOT_SCALE[slot] = (HIST_BINS - 1e-7) / (bMax - bMin);
      }
    }

    if (nSlots > 0) {
      const fineLen = nSlots * HIST_BINS;
      HIST_FINE.fill(0, 0, fineLen);
      HIST_FINE_MIN.fill(Infinity, 0, fineLen);
      HIST_FINE_MAX.fill(-Infinity, 0, fineLen);
      for (let i = 0; i < data.length; i++) {
        const v = data[i];
        if (v !== v || v === Infinity || v === -Infinity) continue;
        let b = ((v - min) * binScale) | 0;
        if (b < 0) b = 0;
        else if (b >= HIST_BINS) b = HIST_BINS - 1;
        const slot = HIST_SLOT_OF_BIN[b];
        if (slot < 0) continue;
        let fb = ((v - HIST_SLOT_MIN[slot]) * HIST_SLOT_SCALE[slot]) | 0;
        if (fb < 0) fb = 0;
        else if (fb >= HIST_BINS) fb = HIST_BINS - 1;
        const idx = slot * HIST_BINS + fb;
        HIST_FINE[idx]++;
        if (v < HIST_FINE_MIN[idx]) HIST_FINE_MIN[idx] = v;
        if (v > HIST_FINE_MAX[idx]) HIST_FINE_MAX[idx] = v;
      }
    }

    const resolveQuantile = (qi: number): number => {
      const b = qBins[qi];
      const bCount = HIST_SCRATCH[b];
      const bMin = HIST_BIN_MIN[b];
      const bMax = HIST_BIN_MAX[b];
      if (bCount <= 1 || !(bMax > bMin)) return Number.isFinite(bMin) ? bMin : min;
      const pos = QUANTILE_FRACS[qi] * Math.max(0, nValid - 1);
      const localPos = Math.max(0, Math.min(bCount - 1, pos - qCumBefore[qi]));
      const slot = HIST_SLOT_OF_BIN[b];
      if (slot < 0) {
        return bMin + (localPos / Math.max(1, bCount - 1)) * (bMax - bMin);
      }
      const targetLocalK = Math.floor(localPos);
      const baseOff = slot * HIST_BINS;
      let fCum = 0;
      for (let fb = 0; fb < HIST_BINS; fb++) {
        const idx = baseOff + fb;
        const fCount = HIST_FINE[idx];
        if (fCount > 0 && fCum + fCount > targetLocalK) {
          const fMin = HIST_FINE_MIN[idx];
          const fMax = HIST_FINE_MAX[idx];
          if (fCount <= 1 || !(fMax > fMin)) return fMin;
          const within = Math.max(0, Math.min(1, (localPos - fCum) / fCount));
          return fMin + within * (fMax - fMin);
        }
        fCum += fCount;
      }
      return bMax;
    };

    let ladder = CONTOUR_LADDERS[0];
    if (canCountContours) {
      const counts = [c0, c1, c2, c3];
      for (let k = 0; k < CONTOUR_LADDERS.length; k++) {
        ladder = CONTOUR_LADDERS[k];
        if (counts[k] / nValid <= 0.12) break;
      }
    }

    const q0025 = resolveQuantile(0);
    const q005 = resolveQuantile(1);
    const q025 = resolveQuantile(2);
    const q975 = resolveQuantile(3);
    const q995 = resolveQuantile(4);
    const q9975 = resolveQuantile(5);
    const p9997 = resolveQuantile(6);

    return {
      peak,
      min,
      p01: q005,
      p05: q025,
      p50: 0.5 * (q025 + q975),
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
  }, [preview]);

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
      const absPeak = Math.max(Math.abs(stats.peak), Math.abs(stats.min), 5 * sigma, 1e-9);
      const half = (mode === "faint" && sigma > 0 ? 25 * sigma : absPeak) * g;
      return { vmin: -half, vmax: half, beta: noiseAnchoredBeta(-half, half, sigma) };
    }
    const vmin = sigma > 0 ? -2.5 * sigma : Math.min(0, stats.min);
    let base: number;
    const robust = sigma > 0 ? Math.min(stats.peak, Math.max(10 * sigma, stats.p9997)) : (stats.p9997 > vmin ? stats.p9997 : stats.peak);
    if (mode === "faint" && sigma > 0) base = 25 * sigma;
    // Auto: the noise-anchored asinh already compresses bright cores, so it can
    // span to the peak; sqrt/linear need a robust (99.97th percentile) clip.
    else base = stretch === "asinh" ? stats.peak : robust;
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
  const activeContourSigmas = display.customContours !== null ? display.customContours : autoLadder;

  const contourLevels = useMemo(() => {
    if (!(sigma > 0) || !preview || (preview.meta.view !== "restored" && preview.meta.view !== "dirty")) {
      return [] as Array<{ k: number; color: string; dash: number[]; label: string }>;
    }
    const ladder = activeContourSigmas;
    if (!ladder.length) return [] as Array<{ k: number; color: string; dash: number[]; label: string }>;
    const pos = ladder.map((k, idx) => ({
      k,
      color: CONTOUR_COLORS[idx % CONTOUR_COLORS.length],
      dash: [] as number[],
      label: `${k}σ`,
    }));
    if (isSignedStokes) {
      const neg = ladder.map((k, idx) => ({
        k: -k,
        color: NEG_CONTOUR_COLORS[idx % NEG_CONTOUR_COLORS.length],
        dash: [4, 3],
        label: `−${k}σ`,
      }));
      return [...pos, ...neg];
    }
    if (display.showNegContour) {
      return [
        ...pos,
        { k: -ladder[0], color: NEG_CONTOUR_COLORS[0], dash: [4, 3], label: `−${ladder[0]}σ` },
      ];
    }
    return pos;
  }, [preview, sigma, isSignedStokes, display.showNegContour, activeContourSigmas]);

  // Memoized pixel-space contours (scale = 1 image pixel): never re-traced on colourbar, resize, or live zoom/pan.
  const tracedContours = useMemo(() => {
    if (!preview || !display.showContours || !contourLevels.length) {
      return [] as Array<{ k: number; color: string; dash: number[]; label: string; path: Path2D }>;
    }
    const { data, meta: m } = preview;
    return contourLevels.map((lv) => ({
      ...lv,
      path: contourPath(data, m.size, 1, lv.k * m.sigma_jy),
    }));
  }, [preview, display.showContours, contourLevels]);

  const addContourLevels = () => {
    const tokens = contourInput.split(/[\s,;]+/).filter(Boolean);
    const nums = tokens
      .map((t) => Number(t.replace(/σ$/i, "")))
      .filter((n) => Number.isFinite(n) && n > 0);
    if (!nums.length) return;
    const merged = Array.from(new Set([...activeContourSigmas, ...nums])).sort((a, b) => a - b);
    set({ customContours: merged, showContours: true });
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

    if (display.showPb && m.pb_fwhm_deg > 0) {
      const [cx, cy] = lmToCanvas(0, 0);
      const halfPowerRadius = sinRadiusDeg(m.pb_fwhm_deg / 2);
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
        avoid.push([boxPx - 145, boxPx - 36, boxPx, boxPx]); // scale bar
      }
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
      for (const power of [0.5, 0.1]) {
        const rSinDeg = halfPowerRadius * Math.sqrt(Math.log2(1 / power));
        if (!(rSinDeg > 0) || rSinDeg >= sinHorizonDeg) continue;
        const rPx = rSinDeg / degPerPx;
        if (rPx < minDist - 1 || rPx > maxDist + 1) continue;

        ctx.strokeStyle = "rgba(255,255,255,0.65)";
        ctx.setLineDash(power === 0.5 ? [6, 4] : [1, 3]);
        ctx.lineWidth = power === 0.5 ? 1.2 : 0.8;
        ctx.beginPath();
        ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
        ctx.stroke();

        // Place the ring label on a visible arc segment, inside the canvas and clear of HUD overlays.
        const label = `PB ${Math.round(power * 100)}%`;
        const tw = ctx.measureText(label).width;
        const preferOutside = rPx < 64;
        const dirs = preferOutside ? [1, -1] : [-1, 1];
        const prefAngle = -Math.PI / 4; // upper-right when comfortably inside
        let best: { lx: number; ly: number; score: number } | null = null;
        for (let k = 0; k < 72; k++) {
          const theta = -Math.PI + (k * 2 * Math.PI) / 72;
          const cos = Math.cos(theta);
          const sin = Math.sin(theta);
          const px = cx + rPx * cos;
          const py = cy + rPx * sin;
          if (px < 3 || px > boxPx - 3 || py < 3 || py > boxPx - 3) continue;
          const angDist = Math.abs(Math.atan2(Math.sin(theta - prefAngle), Math.cos(theta - prefAngle)));
          for (let dIdx = 0; dIdx < dirs.length; dIdx++) {
            const dir = dirs[dIdx];
            const ox = dir * cos;
            const oy = dir * sin;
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
      const nice = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200, 10800];
      const barArcsec = nice.reduce((a, b) => (Math.abs(b - targetArcsec) < Math.abs(a - targetArcsec) ? b : a));
      const barPx = (barArcsec / 3600) / degPerPx;
      if (barPx > 15 && barPx < boxPx * 0.45) {
        ctx.save();
        const x2 = boxPx - 14;
        const y = boxPx - 16;
        ctx.lineCap = "round";
        ctx.strokeStyle = "rgba(0,0,0,0.6)";
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(x2 - barPx, y);
        ctx.lineTo(x2, y);
        ctx.stroke();
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x2 - barPx, y);
        ctx.lineTo(x2, y);
        ctx.stroke();
        ctx.font = "11px sans-serif";
        ctx.textAlign = "right";
        ctx.lineJoin = "round";
        ctx.lineWidth = 3;
        ctx.strokeStyle = "rgba(0,0,0,0.65)";
        ctx.strokeText(fmtAngleArcsec(barArcsec), x2, y - 5);
        ctx.fillStyle = "#fff";
        ctx.fillText(fmtAngleArcsec(barArcsec), x2, y - 5);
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
      const ks = [0, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000];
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
  }, [scale.vmin, scale.vmax, scale.beta, scale.stretch, sigma, boxPx]);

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

      const halfPowerRadius = sinRadiusDeg(m.pb_fwhm_deg / 2);
      const pbGain = halfPowerRadius > 0 ? 2 ** (-((Math.hypot(lDeg, mDeg) / halfPowerRadius) ** 2)) : 1;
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
        flux: Number.isFinite(val) ? fmtJy(val, m.unit === "Jy/beam" ? "/b" : "/px") : "—",
        snr: Number.isFinite(val) && m.sigma_jy > 0 ? `${(val / m.sigma_jy).toFixed(1)}σ` : null,
        pbPct: `${(pbGain * 100).toFixed(0)}%`,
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
      const nextZoom = 2 ** Math.max(0, Math.min(MAX_ZOOM_STEP, step));
      if (nextZoom === curZoom) return;
      const m = preview?.meta;
      const rZoom = preview?.renderedZoom && preview.renderedZoom > 0 ? preview.renderedZoom : zoom;
      const baseFov = m ? (m.active_fov_deg > 0 ? m.active_fov_deg : m.fov_deg * rZoom) : 0;
      if (!(baseFov > 0)) {
        const nl = nextZoom <= 1 ? 0 : liveView.l;
        const nm = nextZoom <= 1 ? 0 : liveView.m;
        setLiveView({ zoom: nextZoom, l: nl, m: nm });
        onZoomPan(nextZoom, nl, nm);
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const fov = m && m.fov_deg > 0 ? m.fov_deg * (rZoom / curZoom) : baseFov / curZoom;
      const cxFrac = m && m.size > 0 ? (m.size / 2 + 0.5) / m.size : 0.5;
      const deltaL = (cxFrac - (e.clientX - rect.left) / rect.width) * fov;
      const deltaM = (cxFrac - (e.clientY - rect.top) / rect.height) * fov;
      const blend = 1 - curZoom / nextZoom;
      const nl = liveView.l + deltaL * blend;
      const nm = liveView.m + deltaM * blend;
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
      55,
      Math.max(
        preview.meta.active_fov_deg,
        preview.meta.pb_fwhm_deg,
        preview.meta.fov_deg * renderedZoom,
        Math.abs(p.startL) + liveFovDeg,
        Math.abs(p.startM) + liveFovDeg,
      ),
    );
    const clampPan = (v: number) => (maxPan > 0 ? Math.max(-maxPan, Math.min(maxPan, v)) : v);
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
    const lDeg = liveView.l - (x - centerX) * (fovNow / rect.width);
    const mDeg = liveView.m - (y - centerY) * (fovNow / rect.height);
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
        return Math.min(MAX_SKY_ZOOM, Math.max(1, 2 ** Math.ceil(Math.log2(target))));
      })()
    : liveView.zoom;
  const canZoomToBeam = neededZoom > liveView.zoom + 1e-9;
  /** Zoom at which the display cell samples the synthesised beam. */
  const beamZoom = neededZoom;
  const betaInSigma = sigma > 0 ? scale.beta / sigma : null;

  return (
    <div className="sky-tab">
      {/* Single compact top bar: product, spectral selection, overlays & export */}
      <div className="sky-toolbar">
        <div className="toolbar-row">
          <div className="toolbar-cluster">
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
          </div>

          <div className="toolbar-cluster">
            <div className="pill-group" role="group" aria-label="Overlays">
              <TogglePill on={display.showPb} onClick={() => set({ showPb: !display.showPb })} label="PB" title="Primary-beam 50% / 10% rings" />
              <TogglePill on={display.showFov} onClick={() => set({ showFov: !display.showFov })} label="FoV" title="Active imaging-pass field of view" />
              <TogglePill on={display.showFootprints} onClick={() => set({ showFootprints: !display.showFootprints })} label="Models" title="Sky-model footprints" />
              <TogglePill on={display.showContours} onClick={() => set({ showContours: !display.showContours })} label="Contours" title="3σ / 5σ / 10σ contours" />
              <TogglePill
                on={(isSignedStokes || display.showNegContour) && display.showContours}
                disabled={!display.showContours || isSignedStokes}
                onClick={() => set({ showNegContour: !display.showNegContour })}
                label={isSignedStokes ? "±σ" : "−σ"}
                title={
                  isSignedStokes
                    ? "Symmetric negative dashed contours are enabled automatically for Stokes Q/U/V"
                    : "Dashed negative contour (needs contours on)"
                }
              />
              <TogglePill on={display.showBeam} onClick={() => set({ showBeam: !display.showBeam })} label="Beam" title="Synthesised beam, scale bar & N/E compass" />
            </div>
          </div>
        </div>
      </div>

      {/* Main viewport: sky plot with phase-centre axes + colour bar + right vertical control/readout panel */}
      <div className="sky-stage" ref={stageRef}>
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

            {/* Square sky canvas: Layer 0 (WebGL2 raster) + Layer 1 (vector overlays) */}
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

        {/* Right vertical inspector panel: colour/stretch, view/zoom, cursor & contours */}
        <aside className="sky-side" aria-label="Sky display controls and readouts">
          <div className="sky-side-section">
            <div className="sky-side-head">View &amp; zoom</div>
            <div className="sky-side-row sky-side-nowrap">
              <div className="seg" role="group" aria-label="Zoom" title="Zoom (mouse wheel zooms about cursor)">
                <button
                  aria-label="Zoom out"
                  disabled={liveView.zoom <= 1}
                  onClick={() =>
                    commitZoomPan(
                      Math.max(1, liveView.zoom / 2),
                      liveView.zoom <= 2 ? 0 : liveView.l,
                      liveView.zoom <= 2 ? 0 : liveView.m,
                    )
                  }
                >
                  −
                </button>
                <button className="seg-readout" onClick={() => commitZoomPan(1, liveView.l, liveView.m)} title="Back to 1× (keeps centre)">
                  {liveView.zoom.toFixed(0)}×
                </button>
                <button
                  aria-label="Zoom in"
                  disabled={liveView.zoom >= MAX_SKY_ZOOM}
                  onClick={() => commitZoomPan(Math.min(MAX_SKY_ZOOM, liveView.zoom * 2), liveView.l, liveView.m)}
                >
                  +
                </button>
              </div>
              <button
                className="btn btn-sm btn-ghost"
                disabled={atPhaseCentre}
                onClick={() => commitZoomPan(liveView.zoom, 0, 0)}
                title="Recentre on phase centre (keeps zoom)"
              >
                ◎ Centre
              </button>
            </div>
            <select
              className="select-sm sky-side-full"
              aria-label="Centre on model"
              value=""
              disabled={!preview?.meta.footprints.length}
              onChange={(e) => {
                const m = preview?.meta;
                const model = m?.footprints.find((fp) => fp.model_id === e.target.value);
                if (!m || !model) return;
                const extent = Math.max(model.max_l_deg - model.min_l_deg, model.max_m_deg - model.min_m_deg);
                const fit = extent > 0 ? m.active_fov_deg / (1.25 * extent) : MAX_SKY_ZOOM;
                const nextZoom = 2 ** Math.max(0, Math.min(MAX_ZOOM_STEP, Math.floor(Math.log2(fit))));
                commitZoomPan(nextZoom, (model.min_l_deg + model.max_l_deg) / 2, (model.min_m_deg + model.max_m_deg) / 2);
              }}
            >
              <option value="">Go to model…</option>
              {preview?.meta.footprints.map((fp) => (
                <option key={fp.model_id} value={fp.model_id}>{fp.name}</option>
              ))}
            </select>
          </div>

          <div className="sky-side-section">
            <div className="sky-side-head">Display &amp; colour</div>
            <div className="sky-side-grid2">
              <label className="sky-side-field">
                <span>Colour</span>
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
              <label className="sky-side-field">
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
            <div className="sky-clip-grid" role="group" aria-label="Scale clip preset">
              {SCALE_PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className={`sky-clip-btn ${!lock && scaleMode === p.id && gain === 1 ? "active" : ""}`}
                  disabled={p.id === "faint" && !(sigma > 0)}
                  onClick={() => applyPreset(p.id)}
                  title={p.title}
                >
                  {p.label}
                </button>
              ))}
            </div>
            <div className="sky-bounds-grid">
              <label className="sky-side-field">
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
              <label className="sky-side-field">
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
              <label className="sky-side-field">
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
            <div className="sky-side-row sky-side-nowrap">
              <span className="sky-side-meta mono">
                {meta && stretch === "asinh"
                  ? `β ${fmtJy(scale.beta)}${betaInSigma != null ? ` (${betaInSigma.toFixed(1)}σ)` : ""}`
                  : meta ? `${meta.unit}` : ""}
              </span>
              <TogglePill
                on={!!lock}
                onClick={toggleLock}
                label={lock ? "Locked" : "Lock"}
                title={lock
                  ? "Scale frozen in physical units across zooms, channels, views and edits. Click to unlock."
                  : "Freeze the current [min, max, β] in physical units"}
              />
            </div>
          </div>

          <div
            className="sky-side-section"
            title="Hover image for coordinates, flux & PB · drag to pan · wheel zoom · click to recentre"
          >
            <div className="sky-side-head">Cursor</div>
            <div className="sky-cursor-grid mono">
              {cursorInfo ? (
                cursorInfo.outside ? (
                  <>
                    <div className="sky-side-muted">Outside SIN projection</div>
                    <div className="sky-side-muted">—</div>
                    <div className="sky-side-muted">—</div>
                  </>
                ) : (
                  <>
                    <div>{cursorInfo.coords}</div>
                    <div className="sky-side-muted">{cursorInfo.offset}</div>
                    <div>
                      <strong>{cursorInfo.flux}</strong>
                      {cursorInfo.snr && <span className="sky-side-muted"> ({cursorInfo.snr})</span>}
                      <span className="sky-side-muted"> · PB {cursorInfo.pbPct}</span>
                    </div>
                  </>
                )
              ) : (
                <>
                  <div className="sky-side-muted">—</div>
                  <div className="sky-side-muted">Δl —, Δm —</div>
                  <div className="sky-side-muted">— · PB —</div>
                </>
              )}
            </div>
          </div>

          <div className="sky-side-section">
            <div className="sky-side-head">Contours</div>
            {meta && meta.sigma_jy > 0 && (meta.view === "restored" || meta.view === "dirty") ? (
              <div className="sky-contours-box">
                {display.showContours && contourLevels.length > 0 ? (
                  <>
                    <div className="sky-side-meta">
                      {isSignedStokes
                        ? `±(${contourLevels.filter((l) => l.k > 0).map((l) => l.k).join(", ")})σ = ±`
                        : `${contourLevels.map((l) => l.label.replace("σ", "")).join(", ")}σ = `}
                      <b className="mono">
                        {fmtJyList(
                          (isSignedStokes ? contourLevels.filter((l) => l.k > 0) : contourLevels).map(
                            (l) => l.k * meta.sigma_jy,
                          ),
                        )}
                      </b>
                    </div>
                    <div className="sky-contour-keys">
                      {(isSignedStokes ? contourLevels.filter((l) => l.k > 0) : contourLevels).map((l) => (
                        <span
                          key={l.label}
                          className="contour-key sky-contour-chip"
                          style={{ color: l.color === "#ffffff" ? "var(--ink)" : l.color }}
                        >
                          <i className={l.dash.length ? "dashed" : ""} style={{ borderTopColor: l.color === "#ffffff" ? "var(--ink-muted)" : l.color }} />
                          <span>{isSignedStokes ? `±${l.label}` : l.label}</span>
                          {l.k > 0 && (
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
                  </>
                ) : (
                  <div className="sky-side-meta">
                    {display.showContours ? "No contour levels set." : "Contours off."}
                  </div>
                )}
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
              </div>
            ) : (
              <div className="sky-side-meta">
                {meta && meta.sigma_jy <= 0
                  ? "Contours need thermal noise."
                  : meta && (meta.view === "model" || meta.view === "apparent")
                    ? "Contours shown on Restored / Dirty."
                    : "Contours off."}
              </div>
            )}
          </div>

          <div className="sky-side-section">
            <div className="sky-side-head">Preview &amp; export</div>
            <div className="sky-side-row sky-side-nowrap">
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
              <button className="btn btn-sm btn-ghost" onClick={onNewNoise} title="Generate a new thermal-noise realisation">
                New noise
              </button>
            </div>
            <div className="sky-side-grid2">
              <button
                className="btn btn-sm"
                disabled={!preview}
                onClick={() => downloadCanvasPng([rasterCanvasRef.current, canvasRef.current], `skasim-sky-${view}.png`)}
                title="Download the displayed sky image as PNG"
              >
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
                {fitsBusy ? "FITS…" : isCubePass && nChannels > 1 ? "FITS cube" : "FITS"}
              </button>
            </div>
            {meta && (
              <div className="sky-preview-stats">
                <div className="sky-stat-cell" title="Display pixel size of the rendered preview">
                  <span>Cell</span>
                  <strong className="mono">{fmtAngleArcsec(meta.cell_arcsec)}</strong>
                </div>
                <div className="sky-stat-cell" title="Measured thermal noise rms in the displayed preview">
                  <span>Image σ</span>
                  <strong className="mono">{meta.sigma_jy > 0 ? fmtJy(meta.sigma_jy, "/b") : "—"}</strong>
                </div>
                <div className="sky-stat-cell" title={`UV gridding kernel: ${meta.gridding}`}>
                  <span>Kernel</span>
                  <strong className="mono">{meta.gridding === "kaiser_bessel" ? "KB" : meta.gridding}</strong>
                </div>
              </div>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}

interface TogglePillProps {
  on: boolean;
  onClick: () => void;
  label: string;
  title?: string;
  disabled?: boolean;
}

/** Compact on/off pill for secondary display toggles. */
function TogglePill({ on, onClick, label, title, disabled = false }: TogglePillProps) {
  return (
    <button
      type="button"
      className={`toggle-pill ${on ? "on" : ""}`}
      aria-pressed={on}
      disabled={disabled}
      onClick={onClick}
      title={title}
    >
      <i className="tp-dot" aria-hidden />
      {label}
    </button>
  );
}
