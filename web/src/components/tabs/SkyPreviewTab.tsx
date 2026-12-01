import { useEffect, useRef, useState } from "react";
import type { PreviewResult, PreviewView } from "../../api/client";
import { downloadCanvasPng } from "../../utils/canvasExport";
import {
  INFERNO_LUT,
  mapValueToUnit,
  renderFloat32ToImageData,
  type StretchMode,
} from "../../utils/colormaps";
import { fmtAngleArcsec, fmtJy, fmtRaDec, modelColor } from "../../utils/format";

interface Props {
  preview: PreviewResult | null;
  busy: boolean;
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
}

export function SkyPreviewTab({
  preview,
  busy,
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
}: Props) {
  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const cbarRef = useRef<HTMLCanvasElement>(null);

  const [boxPx, setBoxPx] = useState(520);
  const [stretch, setStretch] = useState<StretchMode>("asinh");
  const [vmaxScale, setVmaxScale] = useState(1.0);
  const [showPb, setShowPb] = useState(true);
  const [showFov, setShowFov] = useState(true);
  const [showFootprints, setShowFootprints] = useState(true);
  const [showContours, setShowContours] = useState(true);
  const [showBeam, setShowBeam] = useState(true);
  const [hoverInfo, setHoverInfo] = useState<string>("Hover over sky image for coordinates & flux");
  const draggingBar = useRef(false);

  // Keep sky canvas strictly square at any viewport size.
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        const side = Math.max(260, Math.floor(Math.min(width - 68, height - 8)));
        setBoxPx(side);
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Compute display range from image data + draggable vmaxScale.
  const range = (() => {
    if (!preview) return { vmin: 0, vmax: 1 };
    const { meta, data } = preview;
    const sigma = meta.sigma_jy;
    const baseMin = sigma > 0 ? -2.5 * sigma : Math.min(0, meta.vmin);
    let baseMax = meta.vmax;
    if (sigma > 0 && baseMax < 5 * sigma) baseMax = 5 * sigma;
    if (!Number.isFinite(baseMax) || baseMax <= baseMin) {
      let mx = 1e-6;
      for (let i = 0; i < data.length; i++) if (data[i] > mx) mx = data[i];
      baseMax = mx;
    }
    const vmax = baseMin + Math.max(1e-12, (baseMax - baseMin) * vmaxScale);
    return { vmin: baseMin, vmax };
  })();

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
    octx.putImageData(renderFloat32ToImageData(data, imgSize, range.vmin, range.vmax, stretch), 0, 0);

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, boxPx, boxPx);

    const degPerPx = meta.fov_deg / boxPx;
    const lmToCanvas = (lDeg: number, mDeg: number): [number, number] => [
      boxPx / 2 - (lDeg - meta.center_l_deg) / degPerPx,
      boxPx / 2 - (mDeg - meta.center_m_deg) / degPerPx,
    ];

    // 3/5/10 sigma contours (restored view only, fast marching threshold dots/segments)
    if (showContours && view === "restored" && meta.sigma_jy > 0) {
      const levels = [3, 5, 10].map((k) => k * meta.sigma_jy);
      const scale = boxPx / imgSize;
      ctx.lineWidth = 1;
      for (let li = 0; li < levels.length; li++) {
        const thr = levels[li];
        ctx.strokeStyle = li === 0 ? "rgba(56,189,248,0.65)" : li === 1 ? "rgba(251,191,36,0.75)" : "rgba(255,255,255,0.9)";
        ctx.beginPath();
        for (let y = 0; y < imgSize - 1; y++) {
          const row = y * imgSize;
          const nextRow = (y + 1) * imgSize;
          const cy = (imgSize - 1 - y) * scale;
          for (let x = 0; x < imgSize - 1; x++) {
            const v00 = data[row + x];
            const v10 = data[row + x + 1];
            const v01 = data[nextRow + x];
            if ((v00 >= thr) !== (v10 >= thr)) {
              const t = (thr - v00) / (v10 - v00);
              const px = (x + t) * scale;
              ctx.moveTo(px, cy);
              ctx.lineTo(px, cy - scale);
            }
            if ((v00 >= thr) !== (v01 >= thr)) {
              const t = (thr - v00) / (v01 - v00);
              const py = (imgSize - 1 - (y + t)) * scale;
              ctx.moveTo(x * scale, py);
              ctx.lineTo((x + 1) * scale, py);
            }
          }
        }
        ctx.stroke();
      }
    }

    // Primary beam FWHM ring
    if (showPb && meta.pb_fwhm_deg > 0) {
      const [cx, cy] = lmToCanvas(0, 0);
      const rPx = (meta.pb_fwhm_deg / 2) / degPerPx;
      ctx.save();
      ctx.strokeStyle = "rgba(255,255,255,0.65)";
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = "rgba(255,255,255,0.85)";
      ctx.font = "11px sans-serif";
      ctx.fillText("PB 50%", cx + rPx * 0.72, cy - rPx * 0.72);
      ctx.restore();
    }

    // Active imaging pass FoV box
    if (showFov && meta.active_fov_deg > 0) {
      const half = meta.active_fov_deg / 2;
      const [x1, y1] = lmToCanvas(half, half);
      const [x2, y2] = lmToCanvas(-half, -half);
      ctx.save();
      ctx.strokeStyle = "rgba(147,197,253,0.85)";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.fillStyle = "rgba(147,197,253,0.95)";
      ctx.font = "bold 11px sans-serif";
      ctx.fillText(meta.active_tag, x1 + 5, y1 + 14);
      ctx.restore();
    }

    // Model footprints
    if (showFootprints) {
      for (const fp of meta.footprints) {
        ctx.save();
        ctx.strokeStyle = modelColor(fp.color_index);
        ctx.lineWidth = 1.1;
        ctx.setLineDash([3, 3]);
        if (fp.corners_lm && fp.corners_lm.length === 4) {
          ctx.beginPath();
          fp.corners_lm.forEach(([l, m], idx) => {
            const [px, py] = lmToCanvas(l, m);
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.closePath();
          ctx.stroke();
        } else {
          const [x1, y1] = lmToCanvas(fp.max_l_deg, fp.max_m_deg);
          const [x2, y2] = lmToCanvas(fp.min_l_deg, fp.min_m_deg);
          ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        }
        ctx.restore();
      }
    }

    // Beam ellipse + scale bar + N/E compass
    if (showBeam) {
      ctx.save();
      // Compass (top-right)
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

      // Synthesised beam ellipse (bottom-left)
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
      const nice = [1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1800, 3600, 7200];
      const barArcsec = nice.reduce((a, b) =>
        Math.abs(b - targetArcsec) < Math.abs(a - targetArcsec) ? b : a,
      );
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
  }, [preview, boxPx, stretch, range.vmin, range.vmax, showPb, showFov, showFootprints, showContours, showBeam, view]);

  // Draw vertical colour bar
  useEffect(() => {
    const c = cbarRef.current;
    if (!c) return;
    const h = boxPx;
    c.width = 18;
    c.height = h;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(18, h);
    for (let y = 0; y < h; y++) {
      const t = 1 - y / Math.max(1, h - 1);
      const idx = Math.round(mapValueToUnit(t, 0, 1, stretch) * 255);
      const r = INFERNO_LUT[idx * 3];
      const g = INFERNO_LUT[idx * 3 + 1];
      const b = INFERNO_LUT[idx * 3 + 2];
      for (let x = 0; x < 18; x++) {
        const p = (y * 18 + x) * 4;
        img.data[p] = r;
        img.data[p + 1] = g;
        img.data[p + 2] = b;
        img.data[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [boxPx, stretch]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!preview || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const { meta, data } = preview;
    const ix = Math.min(meta.size - 1, Math.max(0, Math.floor((x / rect.width) * meta.size)));
    const iy = Math.min(
      meta.size - 1,
      Math.max(0, meta.size - 1 - Math.floor((y / rect.height) * meta.size)),
    );
    const val = data[iy * meta.size + ix];
    const degPerPx = meta.fov_deg / rect.width;
    const lDeg = meta.center_l_deg - (x - rect.width / 2) * degPerPx;
    const mDeg = meta.center_m_deg - (y - rect.height / 2) * degPerPx;
    const dec = meta.center_dec_deg + mDeg;
    const ra = meta.center_ra_deg + lDeg / Math.max(0.05, Math.cos((meta.center_dec_deg * Math.PI) / 180));
    const sepDeg = Math.hypot(lDeg, mDeg);
    const pbSigma = meta.pb_fwhm_deg / (2 * Math.sqrt(Math.LN2));
    const pbGain = pbSigma > 0 ? Math.exp(-(sepDeg * sepDeg) / (pbSigma * pbSigma)) : 1;
    const snr = meta.sigma_jy > 0 ? ` (${(val / meta.sigma_jy).toFixed(1)}σ)` : "";
    setHoverInfo(
      `${fmtRaDec(ra, dec)} · ${fmtJy(val, meta.unit === "Jy/beam" ? "/b" : "/px")}${snr} · PB ${(pbGain * 100).toFixed(0)}%`,
    );
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    if (!preview || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const factor = e.deltaY < 0 ? 1.5 : 1 / 1.5;
    const nextZoom = Math.max(1, Math.min(32, zoom * factor));
    if (nextZoom <= 1.01) {
      onZoomPan(1, 0, 0);
      return;
    }
    const degPerPx = preview.meta.fov_deg / rect.width;
    const cursorL = preview.meta.center_l_deg - (e.clientX - rect.left - rect.width / 2) * degPerPx;
    const cursorM = preview.meta.center_m_deg - (e.clientY - rect.top - rect.height / 2) * degPerPx;
    const blend = 1 - zoom / nextZoom;
    onZoomPan(
      Number(nextZoom.toFixed(2)),
      centerL + (cursorL - centerL) * blend,
      centerM + (cursorM - centerM) * blend,
    );
  };

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!preview || !canvasRef.current || zoom <= 1.01) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const degPerPx = preview.meta.fov_deg / rect.width;
    const lDeg = preview.meta.center_l_deg - (e.clientX - rect.left - rect.width / 2) * degPerPx;
    const mDeg = preview.meta.center_m_deg - (e.clientY - rect.top - rect.height / 2) * degPerPx;
    onZoomPan(zoom, lDeg, mDeg);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8, height: "100%" }}>
      <div className="toolbar">
        <div className="seg">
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

        <div className="seg">
          <button
            className={channel === null ? "active" : ""}
            onClick={() => onChannelChange(null)}
          >
            Continuum
          </button>
          <button
            className={channel !== null ? "active" : ""}
            onClick={() => onChannelChange(Math.floor(nChannels / 2))}
          >
            Channel
          </button>
        </div>

        {channel !== null && (
          <div style={{ display: "flex", alignItems: "center", gap: 5 }}>
            <input
              type="range"
              min={0}
              max={Math.max(0, nChannels - 1)}
              value={channel}
              onChange={(e) => onChannelChange(Number(e.target.value))}
              style={{ width: 100 }}
            />
            <span className="mono" style={{ fontSize: 11 }}>
              ch {channel}/{nChannels}
            </span>
          </div>
        )}

        <div className="seg">
          <button onClick={() => onZoomPan(Math.max(1, zoom / 2), zoom <= 2 ? 0 : centerL, zoom <= 2 ? 0 : centerM)}>
            −
          </button>
          <button onClick={() => onZoomPan(1, 0, 0)}>{zoom.toFixed(1)}×</button>
          <button onClick={() => onZoomPan(Math.min(32, zoom * 2), centerL, centerM)}>+</button>
        </div>

        <select
          value={stretch}
          onChange={(e) => setStretch(e.target.value as StretchMode)}
          className="btn"
          title="Display stretch (instant client-side)"
        >
          <option value="asinh">asinh</option>
          <option value="sqrt">sqrt</option>
          <option value="linear">linear</option>
        </select>

        <select
          value={size}
          onChange={(e) => onSizeChange(Number(e.target.value))}
          className="btn"
          title="Preview grid size"
        >
          <option value={256}>256 px</option>
          <option value={512}>512 px</option>
        </select>

        <button className="btn btn-sm" onClick={onNewNoise} title="Generate new sky noise seed">
          New noise
        </button>
        <button
          className="btn btn-sm"
          onClick={() => downloadCanvasPng(canvasRef.current, `skasim-sky-${view}.png`)}
        >
          PNG
        </button>
      </div>

      {/* Overlay toggles */}
      <div className="toolbar" style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
        <label><input type="checkbox" checked={showPb} onChange={(e) => setShowPb(e.target.checked)} /> PB ring</label>
        <label><input type="checkbox" checked={showFov} onChange={(e) => setShowFov(e.target.checked)} /> Active FoV</label>
        <label><input type="checkbox" checked={showFootprints} onChange={(e) => setShowFootprints(e.target.checked)} /> Models</label>
        <label><input type="checkbox" checked={showContours} onChange={(e) => setShowContours(e.target.checked)} /> 3/5/10σ contours</label>
        <label><input type="checkbox" checked={showBeam} onChange={(e) => setShowBeam(e.target.checked)} /> Beam &amp; scale</label>
        {vmaxScale !== 1 && (
          <button className="btn btn-sm" onClick={() => setVmaxScale(1)}>
            Reset contrast
          </button>
        )}
      </div>

      <div className="sky-stage" ref={stageRef}>
        <div className="sky-canvas-wrap" style={{ width: boxPx, height: boxPx }}>
          <canvas
            ref={canvasRef}
            style={{ width: boxPx, height: boxPx, display: "block", cursor: zoom > 1 ? "crosshair" : "default" }}
            onMouseMove={handleMouseMove}
            onWheel={handleWheel}
            onClick={handleClick}
          />
          {preview?.meta.pixel_averaged && (
            <button
              className="sky-badge"
              onClick={() => onZoomPan(Math.min(32, zoom * 4), centerL, centerM)}
              title="PSF minor axis is smaller than 2 display pixels — click to zoom in"
            >
              pixel-averaged · click to zoom
            </button>
          )}
          {busy && <span className="busy-pill">Rendering…</span>}
        </div>

        {/* Draggable vertical colour bar */}
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            height: boxPx,
            justifyContent: "space-between",
            userSelect: "none",
          }}
        >
          <span className="mono" style={{ fontSize: 10 }}>
            {fmtJy(range.vmax)}
          </span>
          <canvas
            ref={cbarRef}
            title="Drag vertically to adjust maximum contrast"
            style={{
              width: 18,
              flex: 1,
              margin: "4px 0",
              borderRadius: 3,
              border: "1px solid var(--border)",
              cursor: "ns-resize",
            }}
            onMouseDown={() => {
              draggingBar.current = true;
            }}
            onMouseMove={(e) => {
              if (!draggingBar.current) return;
              const rect = e.currentTarget.getBoundingClientRect();
              const frac = Math.max(0.05, Math.min(2.5, (rect.bottom - e.clientY) / rect.height * 1.6));
              setVmaxScale(frac);
            }}
            onMouseUp={() => {
              draggingBar.current = false;
            }}
            onMouseLeave={() => {
              draggingBar.current = false;
            }}
          />
          <span className="mono" style={{ fontSize: 10 }}>
            {fmtJy(range.vmin)}
          </span>
        </div>
      </div>

      <div className="readout-bar">
        <span className="mono">{hoverInfo}</span>
        <span>
          {preview
            ? `Display cell: ${fmtAngleArcsec(preview.meta.cell_arcsec)} · Image σ: ${fmtJy(preview.meta.sigma_jy, "/b")} · Kernel: ${preview.meta.gridding}`
            : "Loading preview…"}
        </span>
      </div>
    </div>
  );
}
