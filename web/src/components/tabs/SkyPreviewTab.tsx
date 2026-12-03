import { useEffect, useMemo, useRef, useState } from "react";
import type { ImagingPassConfig, PreviewResult, PreviewView } from "../../api/client";
import { downloadCanvasPng } from "../../utils/canvasExport";
import {
  noiseAnchoredBeta,
  paintColorbar,
  renderFloat32ToImageData,
  unitToValue,
  valueToUnit,
  type DisplayScale,
  type StretchMode,
} from "../../utils/colormaps";
import { contourPath, strokeWithHalo } from "../../utils/contours";
import { lmToRadec, sinRadiusDeg } from "../../utils/skyProjection";
import { fmtAngleArcsec, fmtFreq, fmtJy, fmtRaDec, modelColor } from "../../utils/format";

export type ScaleMode = "auto" | "faint" | "peak";

/** Display state lifted to App so it survives tab switches and re-renders. */
export interface SkyDisplay {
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
  showBeam: boolean;
}

export const DEFAULT_SKY_DISPLAY: SkyDisplay = {
  stretch: "asinh",
  scaleMode: "auto",
  gain: 1,
  lock: null,
  showPb: true,
  showFov: true,
  showFootprints: true,
  showContours: true,
  showNegContour: false,
  showBeam: true,
};

const CONTOUR_LADDERS: number[][] = [
  [3, 5, 10],
  [10, 30, 100],
  [30, 100, 300],
  [100, 300, 1000],
];
const CONTOUR_COLORS = ["#22d3ee", "#facc15", "#ffffff"];
const NEG_CONTOUR_COLORS = ["#67e8f9", "#fde047", "#e2e8f0"];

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

const CBAR_W = 16;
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
  display: SkyDisplay;
  onDisplayChange: (updater: (d: SkyDisplay) => SkyDisplay) => void;
  onResetView: () => void;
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
  display,
  onDisplayChange,
  onResetView,
}: Props) {
  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const cbarRef = useRef<HTMLCanvasElement>(null);
  const dragRef = useRef<{ y: number; gain: number; lockVmax: number | null } | null>(null);

  const [boxPx, setBoxPx] = useState(520);
  const [hoverInfo, setHoverInfo] = useState<string>("Hover over the sky image for coordinates & flux · wheel to zoom · click to recentre");
  const set = (patch: Partial<SkyDisplay>) => onDisplayChange((d) => ({ ...d, ...patch }));
  const { stretch, scaleMode, gain, lock } = display;

  // Keep the sky canvas strictly square at any viewport size (room for the colour bar + ticks).
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        const side = Math.max(260, Math.floor(Math.min(width - 140, height - 8)));
        setBoxPx(side);
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Robust image statistics (peak, 99.97th percentile, min) for the scale presets.
  const stats = useMemo(() => {
    if (!preview) return null;
    const { data } = preview;
    const finite: number[] = [];
    const stride = Math.max(1, Math.floor(data.length / 131072));
    let peak = -Infinity;
    let min = Infinity;
    for (let i = 0; i < data.length; i++) {
      const v = data[i];
      if (!Number.isFinite(v)) continue;
      if (v > peak) peak = v;
      if (v < min) min = v;
      if (i % stride === 0) finite.push(v);
    }
    if (!finite.length) return { peak: 1e-6, p9997: 1e-6, min: 0 };
    const sorted = Float32Array.from(finite).sort();
    const p9997 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.9997))];
    return { peak, p9997, min };
  }, [preview]);

  const sigma = preview?.meta.sigma_jy ?? 0;
  const stokes = preview?.meta.stokes ?? "I";
  const isSignedStokes = stokes === "Q" || stokes === "U" || stokes === "V";

  /** Unlocked scale for a given preset mode and gain. */
  const presetScale = (mode: ScaleMode, g: number): { vmin: number; vmax: number; beta: number } => {
    if (!stats) return { vmin: 0, vmax: 1, beta: 1 / 300 };
    if (isSignedStokes) {
      const absPeak = Math.max(Math.abs(stats.peak), Math.abs(stats.min), 5 * sigma, 1e-9);
      const half = (mode === "faint" && sigma > 0 ? 25 * sigma : absPeak) * g;
      return { vmin: -half, vmax: half, beta: noiseAnchoredBeta(-half, half, sigma) };
    }
    const vmin = sigma > 0 ? -2.5 * sigma : Math.min(0, stats.min);
    let base: number;
    const robust = sigma > 0 ? Math.min(stats.peak, Math.max(10 * sigma, stats.p9997)) : (stats.p9997 > vmin ? stats.p9997 : stats.peak);
    if (mode === "peak") base = stats.peak;
    else if (mode === "faint" && sigma > 0) base = 25 * sigma;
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

  const applyPreset = (mode: ScaleMode) => {
    onDisplayChange((d) => ({ ...d, scaleMode: mode, gain: 1, lock: d.lock ? presetScale(mode, 1) : null }));
  };
  const resetScale = () => applyPreset("auto");
  const toggleLock = () => onDisplayChange((d) => ({ ...d, lock: d.lock ? null : { ...phys } }));

  // Adapt contour ladder in confusion-limited fields (avoid solid contour spaghetti when >12%
  // of pixels exceed 3σ), and include symmetric negative dashed contours for signed Stokes Q/U/V.
  const contourLevels = useMemo(() => {
    if (!(sigma > 0) || !preview || (preview.meta.view !== "restored" && preview.meta.view !== "dirty")) {
      return [] as Array<{ k: number; color: string; dash: number[]; label: string }>;
    }
    const { data } = preview;
    const step = Math.max(1, Math.floor(data.length / 16384));
    let nValid = 0;
    for (let i = 0; i < data.length; i += step) {
      if (Number.isFinite(data[i])) nValid++;
    }
    let ladder = CONTOUR_LADDERS[0];
    if (nValid > 0) {
      for (const cand of CONTOUR_LADDERS) {
        const thresh = cand[0] * sigma;
        let above = 0;
        for (let i = 0; i < data.length; i += step) {
          const v = data[i];
          if (Number.isFinite(v) && (isSignedStokes ? Math.abs(v) >= thresh : v >= thresh)) {
            above++;
          }
        }
        ladder = cand;
        if (above / nValid <= 0.12) break;
      }
    }
    const pos = ladder.map((k, idx) => ({
      k,
      color: CONTOUR_COLORS[idx] ?? "#ffffff",
      dash: [] as number[],
      label: `${k}σ`,
    }));
    if (isSignedStokes) {
      const neg = ladder.map((k, idx) => ({
        k: -k,
        color: NEG_CONTOUR_COLORS[idx] ?? "#e2e8f0",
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
  }, [preview, sigma, isSignedStokes, display.showNegContour]);

  // Draw sky image + vector overlays at native DPR.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !preview) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(boxPx * dpr);
    canvas.height = Math.round(boxPx * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const { data, meta } = preview;
    const imgSize = meta.size;
    const off = document.createElement("canvas");
    off.width = imgSize;
    off.height = imgSize;
    const octx = off.getContext("2d");
    if (!octx) return;
    octx.putImageData(renderFloat32ToImageData(data, imgSize, scale), 0, 0);

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, boxPx, boxPx);

    const degPerPx = meta.fov_deg / boxPx;
    const lmToCanvas = (lDeg: number, mDeg: number): [number, number] => [
      boxPx / 2 - (lDeg - meta.center_l_deg) / degPerPx,
      boxPx / 2 - (mDeg - meta.center_m_deg) / degPerPx,
    ];

    // σ contours, aligned to pixel centres (see utils/contours.ts)
    if (display.showContours && contourLevels.length) {
      for (const lv of contourLevels) {
        const path = contourPath(data, imgSize, boxPx / imgSize, lv.k * meta.sigma_jy);
        strokeWithHalo(ctx, path, lv.color, 1.2, lv.dash);
      }
    }

    // Active imaging pass FoV box coordinates (computed early so PB labels avoid the FoV tag)
    let fovBox: [number, number, number, number] | null = null;
    if (display.showFov && meta.active_fov_deg > 0) {
      const half = meta.active_fov_deg / 2;
      const [x1, y1] = lmToCanvas(half, half);
      const [x2, y2] = lmToCanvas(-half, -half);
      fovBox = [x1, y1, x2, y2];
    }

    if (display.showPb && meta.pb_fwhm_deg > 0) {
      const [cx, cy] = lmToCanvas(0, 0);
      const halfPowerRadius = sinRadiusDeg(meta.pb_fwhm_deg / 2);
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
      const polTag = meta.stokes && (meta.stokes !== "I" || imagingPasses.length > 1)
        ? ` · Stokes ${meta.stokes}`
        : "";
      ctx.fillText(`image "${meta.active_tag}"${polTag}`, x1 + 5, y1 + 14);
      ctx.restore();
    }

    // Model footprints
    if (display.showFootprints) {
      for (const fp of meta.footprints) {
        ctx.save();
        ctx.strokeStyle = modelColor(fp.color_index);
        ctx.fillStyle = modelColor(fp.color_index);
        ctx.lineWidth = 1.1;
        ctx.setLineDash([3, 3]);
        let labelAt: [number, number] | null = null;
        if (fp.corners_lm && fp.corners_lm.length === 4) {
          ctx.beginPath();
          fp.corners_lm.forEach(([l, m], idx) => {
            const [px, py] = lmToCanvas(l, m);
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
      ctx.strokeStyle = "rgba(255,255,255,0.85)";
      ctx.fillStyle = "rgba(255,255,255,0.9)";
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx, cy - 18);
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx - 18, cy);
      ctx.stroke();
      ctx.font = "10px sans-serif";
      ctx.fillText("N", cx - 3, cy - 21);
      ctx.fillText("E", cx - 28, cy + 3);

      // Synthesised beam ellipse (bottom-left); PA east of north
      const rx = Math.max(2, (meta.psf_maj_arcsec / 3600 / 2) / degPerPx);
      const ry = Math.max(2, (meta.psf_min_arcsec / 3600 / 2) / degPerPx);
      const bx = 22 + Math.max(rx, 8);
      const by = boxPx - 22 - Math.max(rx, 8);
      ctx.translate(bx, by);
      ctx.rotate((-meta.psf_pa_deg * Math.PI) / 180);
      ctx.fillStyle = "rgba(255,255,255,0.22)";
      ctx.strokeStyle = "#fff";
      ctx.beginPath();
      ctx.ellipse(0, 0, ry, rx, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      // Scale bar (bottom-right)
      const targetArcsec = meta.fov_deg * 3600 * 0.2;
      const nice = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200, 10800];
      const barArcsec = nice.reduce((a, b) => (Math.abs(b - targetArcsec) < Math.abs(a - targetArcsec) ? b : a));
      const barPx = (barArcsec / 3600) / degPerPx;
      if (barPx > 15 && barPx < boxPx * 0.45) {
        ctx.save();
        ctx.strokeStyle = "#fff";
        ctx.fillStyle = "#fff";
        ctx.lineWidth = 2;
        const x2 = boxPx - 14;
        const y = boxPx - 16;
        ctx.beginPath();
        ctx.moveTo(x2 - barPx, y);
        ctx.lineTo(x2, y);
        ctx.stroke();
        ctx.font = "11px sans-serif";
        ctx.textAlign = "right";
        ctx.fillText(fmtAngleArcsec(barArcsec), x2, y - 5);
        ctx.restore();
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [preview, boxPx, stretch, scale.vmin, scale.vmax, scale.beta, contourLevels, imagingPasses.length,
    display.showPb, display.showFov, display.showFootprints, display.showContours, display.showNegContour, display.showBeam]);

  // Colour bar: plain LUT gradient; ticks are placed with the exact same transfer t(v).
  useEffect(() => {
    const c = cbarRef.current;
    if (!c) return;
    paintColorbar(c, CBAR_W, boxPx);
  }, [boxPx]);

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

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!preview || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const { meta, data } = preview;
    const ix = Math.min(meta.size - 1, Math.max(0, Math.floor((x / rect.width) * meta.size)));
    const iy = Math.min(meta.size - 1, Math.max(0, Math.floor((y / rect.height) * meta.size)));
    const val = data[iy * meta.size + ix];
    const degPerPx = meta.fov_deg / rect.width;
    const lDeg = meta.center_l_deg - (x - rect.width / 2) * degPerPx;
    const mDeg = meta.center_m_deg - (y - rect.height / 2) * degPerPx;
    const coords = lmToRadec(lDeg, mDeg, meta.center_ra_deg, meta.center_dec_deg);
    if (!coords) {
      setHoverInfo("Outside the SIN projection");
      return;
    }
    const halfPowerRadius = sinRadiusDeg(meta.pb_fwhm_deg / 2);
    const pbGain = halfPowerRadius > 0 ? 2 ** (-((Math.hypot(lDeg, mDeg) / halfPowerRadius) ** 2)) : 1;
    const snr = meta.sigma_jy > 0 ? ` (${(val / meta.sigma_jy).toFixed(1)}σ)` : "";
    setHoverInfo(
      `${fmtRaDec(...coords)} · ${fmtJy(val, meta.unit === "Jy/beam" ? "/b" : "/px")}${snr} · PB ${(pbGain * 100).toFixed(0)}%`,
    );
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    // Wheel zoom never depends on a successful preview: after a failed request (e.g. an
    // invalid geometry that was just fixed) zooming must keep working immediately.
    const handleWheel = (e: WheelEvent) => {
      e.preventDefault();
      if (e.deltaY === 0) return;
      const step = Math.round(Math.log2(zoom)) + (e.deltaY < 0 ? 1 : -1);
      const nextZoom = 2 ** Math.max(0, Math.min(MAX_ZOOM_STEP, step));
      if (nextZoom === zoom) return;
      const meta = preview?.meta;
      const baseFov = meta ? (meta.active_fov_deg > 0 ? meta.active_fov_deg : meta.fov_deg * zoom) : 0;
      if (!(baseFov > 0)) {
        onZoomPan(nextZoom, nextZoom <= 1 ? 0 : centerL, nextZoom <= 1 ? 0 : centerM);
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const fov = baseFov / zoom;
      const deltaL = (0.5 - (e.clientX - rect.left) / rect.width) * fov;
      const deltaM = (0.5 - (e.clientY - rect.top) / rect.height) * fov;
      const blend = 1 - zoom / nextZoom;
      onZoomPan(nextZoom, centerL + deltaL * blend, centerM + deltaM * blend);
    };
    canvas.addEventListener("wheel", handleWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", handleWheel);
  }, [preview, zoom, centerL, centerM, onZoomPan]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!preview || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const degPerPx = preview.meta.fov_deg / rect.width;
    const lDeg = preview.meta.center_l_deg - (e.clientX - rect.left - rect.width / 2) * degPerPx;
    const mDeg = preview.meta.center_m_deg - (e.clientY - rect.top - rect.height / 2) * degPerPx;
    onZoomPan(zoom, lDeg, mDeg);
  };

  // Logarithmic colour-bar drag: up raises vmax, down lowers it (more contrast).
  const onCbarDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = { y: e.clientY, gain, lockVmax: lock?.vmax ?? null };
  };
  const onCbarMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = dragRef.current;
    if (!d || !e.currentTarget.hasPointerCapture(e.pointerId)) return;
    const factor = 10 ** ((d.y - e.clientY) / 120);
    if (lock && d.lockVmax != null) {
      const span = Math.max(1e-30, (d.lockVmax - lock.vmin) * Math.min(GAIN_MAX, Math.max(GAIN_MIN, factor)));
      set({ lock: { ...lock, vmax: lock.vmin + span } });
    } else {
      set({ gain: Math.min(GAIN_MAX, Math.max(GAIN_MIN, d.gain * factor)) });
    }
  };
  const onCbarUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    dragRef.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
  };

  const meta = preview?.meta;
  const pixelDilution = meta && meta.pixel_averaged && meta.psf_maj_arcsec > 0 && meta.psf_min_arcsec > 0
    ? (meta.cell_arcsec ** 2) / (1.1331 * meta.psf_maj_arcsec * meta.psf_min_arcsec)
    : null;
  const atPhaseCentre = Math.abs(centerL) < 1e-9 && Math.abs(centerM) < 1e-9;
  // Zoom needed for the display cell to sample the synthesised beam (≥ 2.5 px across
  // the PSF minor axis). The 1× FoV is the active pass FoV (= meta.fov_deg × zoom of
  // the rendered preview); using active_fov_deg stays correct while a new preview loads.
  const baseFovDeg = meta ? (meta.active_fov_deg > 0 ? meta.active_fov_deg : meta.fov_deg * zoom) : 0;
  const neededZoom = meta
    ? Math.min(
        MAX_SKY_ZOOM,
        Math.max(zoom * 2, Math.ceil((baseFovDeg * 3600) / ((meta.size * Math.max(meta.psf_min_arcsec, 1e-4)) / 2.5))),
      )
    : zoom;
  const canZoomToBeam = neededZoom > zoom + 1e-9;
  /** Zoom at which the display cell samples the synthesised beam. */
  const beamZoom = neededZoom;
  const betaInSigma = sigma > 0 ? scale.beta / sigma : null;

  return (
    <div className="sky-tab">
      <div className="sky-toolbar">
        {/* Row 1 — left: image product & spectral selection · right: overlays & output */}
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
            <span className="toolbar-label">Overlays</span>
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
            <span className="toolbar-sep" />
            <select
              value={size}
              onChange={(e) => onSizeChange(Number(e.target.value))}
              className="select-sm"
              aria-label="Preview resolution"
              title="Preview grid size"
            >
              <option value={256}>256 px</option>
              <option value={512}>512 px</option>
            </select>
            <button className="btn btn-sm btn-ghost" onClick={onNewNoise} title="Generate a new thermal-noise realisation">
              New noise
            </button>
            <button className="btn btn-sm btn-ghost" onClick={() => downloadCanvasPng(canvasRef.current, `skasim-sky-${view}.png`)} title="Download the sky image as PNG">
              PNG
            </button>
          </div>
        </div>

        {/* Row 2 — left: display stretch & scale · right: zoom & centring */}
        <div className="toolbar-row">
          <div className="toolbar-cluster">
            <span className="toolbar-label">Stretch</span>
            <select
              value={stretch}
              onChange={(e) => set({ stretch: e.target.value as StretchMode })}
              className="select-sm"
              aria-label="Display stretch"
              title="Display stretch. asinh is noise-anchored: linear within ~3σ, logarithmic above."
            >
              <option value="asinh">asinh (β = 3σ)</option>
              <option value="sqrt">sqrt</option>
              <option value="linear">linear</option>
            </select>
            <div className="seg" role="group" aria-label="Scale preset">
              <button className={scaleMode === "auto" && gain === 1 ? "active" : ""} onClick={() => applyPreset("auto")}
                title="asinh: vmax = peak (β = 3σ keeps noise visible); sqrt/linear: vmax = 99.97th percentile (≥ 10σ). vmin = −2.5σ">
                Auto
              </button>
              <button className={scaleMode === "faint" && gain === 1 ? "active" : ""} onClick={() => applyPreset("faint")}
                disabled={!(sigma > 0)} title="vmax = 25σ: emphasises faint emission and noise texture">
                Faint
              </button>
              <button className={scaleMode === "peak" && gain === 1 ? "active" : ""} onClick={() => applyPreset("peak")}
                title="vmax = image peak">
                Peak
              </button>
            </div>
            <TogglePill
              on={!!lock}
              onClick={toggleLock}
              label={lock ? "Scale locked" : "Lock scale"}
              title={lock
                ? "Scale frozen in physical Jy/beam across zooms, channels, views and parameter changes. Click to return to auto scaling."
                : "Freeze the current [vmin, vmax, β] in physical Jy/beam"}
            />
          </div>

          <div className="toolbar-cluster">
            <div className="seg" role="group" aria-label="Zoom" title="Zoom (the mouse wheel also zooms about the cursor)">
              <button
                aria-label="Zoom out"
                disabled={zoom <= 1}
                onClick={() => onZoomPan(Math.max(1, zoom / 2), zoom <= 2 ? 0 : centerL, zoom <= 2 ? 0 : centerM)}
              >
                −
              </button>
              <button className="seg-readout" onClick={() => onZoomPan(1, centerL, centerM)} title="Back to 1× (keeps the centre)">
                {zoom.toFixed(0)}×
              </button>
              <button
                aria-label="Zoom in"
                disabled={zoom >= MAX_SKY_ZOOM}
                onClick={() => onZoomPan(Math.min(MAX_SKY_ZOOM, zoom * 2), centerL, centerM)}
              >
                +
              </button>
            </div>
            <button
              className="btn btn-sm btn-ghost"
              disabled={atPhaseCentre}
              onClick={() => onZoomPan(zoom, 0, 0)}
              title="Recentre on the phase centre (keeps the current zoom)"
            >
              ◎ Centre
            </button>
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
                const nextZoom = 2 ** Math.max(0, Math.min(MAX_ZOOM_STEP, Math.floor(Math.log2(fit))));
                onZoomPan(nextZoom, (model.min_l_deg + model.max_l_deg) / 2, (model.min_m_deg + model.max_m_deg) / 2);
              }}
            >
              <option value="">Go to model…</option>
              {preview?.meta.footprints.map((fp) => (
                <option key={fp.model_id} value={fp.model_id}>{fp.name}</option>
              ))}
            </select>
            <button className="btn btn-sm btn-ghost" onClick={onResetView} title="Zoom 1×, phase centre, unlock and reset the colour scale">
              ↺ Reset view
            </button>
          </div>
        </div>
      </div>

      <div className="sky-stage" ref={stageRef}>
        <div className="sky-canvas-wrap" style={{ width: boxPx, height: boxPx }}>
          <canvas
            ref={canvasRef}
            style={{ width: boxPx, height: boxPx, display: "block", cursor: preview ? "crosshair" : "default" }}
            onMouseMove={handleMouseMove}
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
                if (canZoomToBeam) onZoomPan(beamZoom, centerL, centerM);
              }}
              title={
                `Each ${fmtAngleArcsec(meta.cell_arcsec)} display pixel averages the image over an area ` +
                `${pixelDilution ? `${pixelDilution.toFixed(0)}× ` : ""}larger than the ${fmtAngleArcsec(meta.psf_maj_arcsec)} × ` +
                `${fmtAngleArcsec(meta.psf_min_arcsec)} synthesised beam. Noise averages down by √N but compact sources are ` +
                `diluted by N, so their S/N drops by ≈ √N. Zoom in until the beam spans ≥ 2 pixels to see faint ` +
                `beam-scale sources and their σ contours at full sensitivity.`
              }
            >
              Pixel-averaged ({fmtAngleArcsec(meta.cell_arcsec)}/pix){canZoomToBeam ? " · click here to zoom" : ""}
            </button>
          )}
          {busy && <span className="busy-pill">Rendering…</span>}
        </div>

        {/* Draggable vertical colour bar with transfer-exact ticks */}
        <div className="cbar-wrap" style={{ height: boxPx, width: 116 }}>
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

      <div className="sky-readouts">
      <div className="readout-bar">
        <span className="mono">{hoverInfo}</span>
        {meta && (
          <span>
            Scale {fmtJy(scale.vmin)} … {fmtJy(scale.vmax, "/b")}
            {stretch === "asinh" && ` · β = ${fmtJy(scale.beta)}${betaInSigma != null ? ` (${betaInSigma.toFixed(1)}σ)` : ""}`}
            {lock ? " · 🔒 locked" : ""}
          </span>
        )}
      </div>
      <div className="readout-bar">
        {meta && display.showContours && contourLevels.length > 0 ? (
          <span className="contour-legend">
            <span>
              Contours:{" "}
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
            </span>
            {(isSignedStokes ? contourLevels.filter((l) => l.k > 0) : contourLevels).map((l) => (
              <span key={l.label} className="contour-key" style={{ color: l.color === "#ffffff" ? "var(--ink)" : l.color }}>
                <i className={l.dash.length ? "dashed" : ""} style={{ borderTopColor: l.color === "#ffffff" ? "var(--ink-muted)" : l.color }} />
                {isSignedStokes ? `±${l.label}` : l.label}
              </span>
            ))}
          </span>
        ) : (
          <span>
            {meta && meta.sigma_jy <= 0
              ? "Contours need a noisy image (Restored/Dirty with thermal noise enabled)."
              : meta && (meta.view === "model" || meta.view === "apparent")
                ? "Contours are drawn on Restored and Dirty images."
                : "Contours off."}
          </span>
        )}
        <span>
          {meta
            ? `Display cell ${fmtAngleArcsec(meta.cell_arcsec)} · image σ ${fmtJy(meta.sigma_jy, "/b")} · kernel ${meta.gridding}`
            : "Loading preview…"}
        </span>
      </div>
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
