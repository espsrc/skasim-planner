import { useEffect, useRef } from "react";
import type { EstimateResponse, TrackMode } from "../../api/client";
import { downloadCanvasPng } from "../../utils/canvasExport";
import { fmtDeg } from "../../utils/format";

interface Props {
  estimate: EstimateResponse | null;
  trackMode: TrackMode;
  startTime?: string | null;
  focusStartTime: boolean;
  onStartTimeChange: (utc: string | null) => void;
  minElDeg: number;
  onTrackModeChange: (m: TrackMode) => void;
  onMinElChange: (deg: number) => void;
}

export function BeamTrackTab({
  estimate,
  trackMode,
  startTime,
  focusStartTime,
  onStartTimeChange,
  minElDeg,
  onTrackModeChange,
  onMinElChange,
}: Props) {
  const pbCanvas = useRef<HTMLCanvasElement>(null);
  const elCanvas = useRef<HTMLCanvasElement>(null);

  const startTimeRef = useRef<HTMLInputElement>(null);
  const utcDate = startTime
    ? new Date(/(?:Z|[+-]\d{2}:?\d{2})$/i.test(startTime) ? startTime : `${startTime}Z`)
    : null;
  const utcInput = utcDate && Number.isFinite(utcDate.getTime()) ? utcDate.toISOString().slice(0, 19) : "";
  useEffect(() => {
    if (focusStartTime) startTimeRef.current?.focus();
  }, [focusStartTime]);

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
    const padT = 46;
    const padB = 31;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const { theta_deg: xs, power, dish_ref_power: dishPower } = estimate.primary_beam_curve;
    const halfPower = estimate.kpis.pb_fwhm_deg.value / 2;
    const passEdge = estimate.geometry.effective_fov_deg / 2;
    const maxX = Math.max(xs[xs.length - 1] ?? 0, halfPower * 1.05, passEdge * 1.05, 0.01);
    const xOf = (theta: number) => padL + theta / maxX * pw;
    const yOf = (p: number) => padT + (1 - p) * ph;
    const stroke = (x1: number, y1: number, x2: number, y2: number) => {
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    };
    ctx.fillStyle = "rgba(56,189,248,0.14)";
    const [low, high] = estimate.grid.band_edges_mhz;
    const center = (low + high) / 2;
    const rad = Math.PI / 180;
    const bandEdgePower = (theta: number, freq: number) => {
      const field = Math.min(90, estimate.geometry.simulation_fov_deg * center / freq) * rad;
      return Math.exp(-8 * Math.LN2 * (Math.sin(theta * rad) / Math.sin(field)) ** 2);
    };
    if (low > 0 && high > low && xs.length) {
      ctx.beginPath();
      xs.forEach((theta, i) => {
        const y = yOf(bandEdgePower(theta, low));
        if (i === 0) ctx.moveTo(xOf(theta), y);
        else ctx.lineTo(xOf(theta), y);
      });
      for (let i = xs.length - 1; i >= 0; i--) {
        ctx.lineTo(xOf(xs[i]), yOf(bandEdgePower(xs[i], high)));
      }
      ctx.closePath();
      ctx.fill();
    }

    ctx.font = "10px sans-serif";
    ctx.fillStyle = "#98a4bc";
    ctx.textAlign = "right";
    for (const p of [0, 0.5, 1]) {
      const py = yOf(p);
      ctx.strokeStyle = "rgba(152,164,188,0.25)";
      stroke(padL, py, padL + pw, py);
      ctx.fillText(`${p * 100}%`, padL - 5, py + 4);
    }
    const drawCurve = (ys: number[], color: string, dash: number[]) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.setLineDash(dash);
      ctx.beginPath();
      xs.forEach((theta, i) => {
        if (i === 0) ctx.moveTo(xOf(theta), yOf(ys[i]));
        else ctx.lineTo(xOf(theta), yOf(ys[i]));
      });
      ctx.stroke();
    };
    drawCurve(power, "#38bdf8", []);
    if (dishPower?.length === xs.length) drawCurve(dishPower, "#fbbf24", [6, 4]);

    ctx.textAlign = "left";
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 3]);
    const markers = [
      { radius: halfPower, color: "#7dd3fc", label: "Half-power radius", x: padL },
      { radius: passEdge, color: "#c4b5fd", label: `${estimate.active_tag} pass edge`, x: padL + 156 },
    ];
    markers.forEach(({ radius, color, label, x }) => {
      ctx.strokeStyle = color;
      stroke(xOf(radius), padT, xOf(radius), padT + ph);
      ctx.fillStyle = color;
      ctx.fillText(`┆ ${label} ${fmtDeg(radius)}`, x, 34);
    });
    ctx.setLineDash([]);
    ctx.fillStyle = "#38bdf8";
    ctx.fillText("― SKASim Gaussian", padL, 17);
    if (dishPower?.length) {
      ctx.fillStyle = "#fbbf24";
      ctx.fillText("┄ 1.2 λ/D reference", padL + 116, 17);
    }
    ctx.fillStyle = "#98a4bc";
    ctx.fillText("■ Band-edge range", padL + 240, 17);
    ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      const theta = maxX * i / 4;
      ctx.fillText(theta === 0 ? "0°" : fmtDeg(theta), xOf(theta), H - 11);
    }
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
            className={!startTime && trackMode !== "skasim_culmination_start" ? "active" : ""}
            onClick={() => onTrackModeChange("centred")}
          >
            Centred on culmination (default)
          </button>
          <button
            className={!startTime && trackMode === "skasim_culmination_start" ? "active" : ""}
            onClick={() => onTrackModeChange("skasim_culmination_start")}
          >
            From culmination (SKASim 0.5)
          </button>
        </div>

        <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
          Start time (UTC)
          <input ref={startTimeRef} type="datetime-local" step={1} value={utcInput}
            onChange={(e) => onStartTimeChange(e.target.value ? `${e.target.value}Z` : null)} />
        </label>
        {startTime && <button className="btn btn-sm" onClick={() => onStartTimeChange(null)}>Clear start time</button>}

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
