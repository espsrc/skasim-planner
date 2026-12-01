import { useEffect, useRef } from "react";
import type { EstimateResponse, TrackMode } from "../../api/client";
import { downloadCanvasPng } from "../../utils/canvasExport";
import { fmtDeg } from "../../utils/format";

interface Props {
  estimate: EstimateResponse | null;
  trackMode: TrackMode;
  minElDeg: number;
  onTrackModeChange: (m: TrackMode) => void;
  onMinElChange: (deg: number) => void;
}

export function BeamTrackTab({
  estimate,
  trackMode,
  minElDeg,
  onTrackModeChange,
  onMinElChange,
}: Props) {
  const pbCanvas = useRef<HTMLCanvasElement>(null);
  const elCanvas = useRef<HTMLCanvasElement>(null);

  // Primary beam power curve
  useEffect(() => {
    const c = pbCanvas.current;
    if (!c || !estimate) return;
    const W = 420;
    const H = 250;
    const dpr = window.devicePixelRatio || 1;
    c.width = W * dpr;
    c.height = H * dpr;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0e1320";
    ctx.fillRect(0, 0, W, H);

    const padL = 42;
    const padR = 16;
    const padT = 16;
    const padB = 30;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const xs = estimate.primary_beam_curve.theta_deg;
    const ys = estimate.primary_beam_curve.power;
    const maxX = Math.max(...xs, 0.01);

    ctx.strokeStyle = "rgba(152,164,188,0.25)";
    ctx.strokeRect(padL, padT, pw, ph);

    // 50% power line
    const y50 = padT + ph * 0.5;
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "rgba(251,191,36,0.5)";
    ctx.beginPath();
    ctx.moveTo(padL, y50);
    ctx.lineTo(padL + pw, y50);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    xs.forEach((x, i) => {
      const px = padL + (x / maxX) * pw;
      const py = padT + (1 - ys[i]) * ph;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();

    ctx.fillStyle = "#e7ecf5";
    ctx.font = "11px monospace";
    ctx.fillText(`PB FWHM: ${fmtDeg(estimate.kpis.pb_fwhm_deg.value)}`, padL + 8, padT + 16);
    ctx.fillStyle = "#98a4bc";
    ctx.fillText("0°", padL, H - 10);
    ctx.fillText(`${maxX.toFixed(2)}°`, W - 46, H - 10);
  }, [estimate]);

  // Elevation vs hour angle
  useEffect(() => {
    const c = elCanvas.current;
    if (!c || !estimate) return;
    const W = 420;
    const H = 250;
    const dpr = window.devicePixelRatio || 1;
    c.width = W * dpr;
    c.height = H * dpr;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0e1320";
    ctx.fillRect(0, 0, W, H);

    const padL = 42;
    const padR = 16;
    const padT = 16;
    const padB = 30;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const ha = estimate.track.ha_hours;
    const el = estimate.track.elevation_deg;
    const minH = Math.min(...ha, -1);
    const maxH = Math.max(...ha, 1);
    const yOf = (deg: number) => padT + (1 - Math.max(0, Math.min(90, deg)) / 90) * ph;

    // Shade below min elevation
    const limY = yOf(minElDeg);
    ctx.fillStyle = "rgba(156,51,51,0.22)";
    ctx.fillRect(padL, limY, pw, padT + ph - limY);
    ctx.strokeStyle = "rgba(248,113,113,0.7)";
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, limY);
    ctx.lineTo(padL + pw, limY);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = "rgba(152,164,188,0.25)";
    ctx.strokeRect(padL, padT, pw, ph);

    ctx.strokeStyle = "#4ade80";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ha.forEach((h, i) => {
      const px = padL + ((h - minH) / Math.max(0.01, maxH - minH)) * pw;
      const py = yOf(el[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();

    ctx.fillStyle = "#e7ecf5";
    ctx.font = "11px monospace";
    ctx.fillText(`Transit: ${estimate.track.transit_deg.toFixed(1)}°`, padL + 8, padT + 16);
    ctx.fillStyle = "#98a4bc";
    ctx.fillText(`${minH.toFixed(1)}h`, padL, H - 10);
    ctx.fillText(`${maxH.toFixed(1)}h`, W - 44, H - 10);
  }, [estimate, minElDeg]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div className="toolbar">
        <div className="seg">
          <button
            className={trackMode === "centred" ? "active" : ""}
            onClick={() => onTrackModeChange("centred")}
          >
            Centred on culmination (default)
          </button>
          <button
            className={trackMode === "skasim_culmination_start" ? "active" : ""}
            onClick={() => onTrackModeChange("skasim_culmination_start")}
          >
            From culmination (SKASim 0.5)
          </button>
        </div>

        <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
          Min elevation (°):
          <input
            type="number"
            min={0}
            max={60}
            step={5}
            value={minElDeg}
            onChange={(e) => onMinElChange(Math.max(0, Math.min(85, Number(e.target.value))))}
            style={{ width: 58 }}
          />
        </label>
      </div>

      <div className="plot-grid-2">
        <div className="plot-card">
          <div className="plot-card-head">
            <span>Primary beam power P(θ)</span>
            <button className="btn btn-sm" onClick={() => downloadCanvasPng(pbCanvas.current, "skasim-primary-beam.png")}>
              PNG
            </button>
          </div>
          <canvas ref={pbCanvas} style={{ width: "100%", height: "auto", borderRadius: 4 }} />
        </div>

        <div className="plot-card">
          <div className="plot-card-head">
            <span>Elevation vs Hour Angle</span>
            <button className="btn btn-sm" onClick={() => downloadCanvasPng(elCanvas.current, "skasim-elevation.png")}>
              PNG
            </button>
          </div>
          <canvas ref={elCanvas} style={{ width: "100%", height: "auto", borderRadius: 4 }} />
        </div>
      </div>

      {estimate && (
        <div className="plot-card">
          <div className="plot-card-head">
            <span>Bandwidth &amp; Time Smearing (Bridle &amp; Schwab 1999)</span>
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Location</th>
                <th>Bandwidth peak retention</th>
                <th>Time-averaging peak retention</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(estimate.smearing).map(([loc, v]) => (
                <tr key={loc}>
                  <td className="mono">{loc}</td>
                  <td className={v.bandwidth_peak < 0.95 ? "badge-warn" : ""}>
                    {(v.bandwidth_peak * 100).toFixed(1)}%
                  </td>
                  <td className={v.time_peak < 0.95 ? "badge-warn" : ""}>
                    {(v.time_peak * 100).toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
