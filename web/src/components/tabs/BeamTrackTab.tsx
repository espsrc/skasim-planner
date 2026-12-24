import { useEffect, useRef, useState } from "react";
import type { EstimateResponse, TelescopeInfo } from "../../api/client";
import { downloadCanvasPng } from "../../utils/canvasExport";
import { BufferedNumberInput, BufferedTextInput } from "../BufferedNumberInput";
import { fmtDeg, fmtDuration } from "../../utils/format";
import { PlotEmpty } from "../PlotEmpty";
import { ProvenanceBadge } from "../ProvenanceBadge";
import {
  crisp,
  drawFrame,
  drawLegend,
  drawLegendRows,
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
  type LegendItem,
  type Theme,
} from "../../utils/plot";

/** SKASim 0.5 pipeline correlator dump time (s), used when the estimate omits it. */
const DEFAULT_DUMP_S = 8;

interface Props {
  estimate: EstimateResponse | null;
  /** Why there is no estimate (shown when `estimate` is null). */
  missing: string;
  telescope: TelescopeInfo | null;
  startTime?: string | null;
  focusStartTime: boolean;
  onStartTimeChange: (utc: string | null) => void;
  minElDeg: number;
  onMinElChange: (deg: number) => void;
  theme: Theme;
}

const RAD = Math.PI / 180;

/** Name of a row of the smearing table: `primary_beam_half_power` or `image_edge_<tag>`. */
function locationLabel(key: string): string {
  return key === "primary_beam_half_power" ? "Primary-beam half power"
    : key.startsWith("image_edge_") ? `Edge of image “${key.slice("image_edge_".length)}”` : key;
}

/** "YYYY-MM-DD HH:MM[:SS]" (UTC, with a T or a Z if you like) as ISO text, or null. */
function parseUtc(text: string): string | null {
  const m = text.trim().match(/^(\d{4}-\d{2}-\d{2})[ T]+(\d{2}:\d{2})(:\d{2})?\s*(?:Z|UTC)?$/i);
  if (!m) return null;
  const date = new Date(`${m[1]}T${m[2]}${m[3] ?? ":00"}Z`);
  // The round trip refuses days that do not exist, such as 30 February.
  if (!Number.isFinite(date.getTime()) || !date.toISOString().startsWith(m[1])) return null;
  return `${date.toISOString().slice(0, 19)}Z`;
}

export function BeamTrackTab({
  estimate,
  missing,
  telescope,
  startTime,
  focusStartTime,
  onStartTimeChange,
  minElDeg,
  onMinElChange,
  theme,
}: Props) {
  const pbCanvas = useRef<HTMLCanvasElement>(null);
  const elCanvas = useRef<HTMLCanvasElement>(null);
  const pbWrap = useRef<HTMLDivElement>(null);
  const elWrap = useRef<HTMLDivElement>(null);
  const pbW = useElementWidth(pbWrap, 460);
  const elW = useElementWidth(elWrap, 460);
  const th = plotTheme(theme);

  const startTimeRef = useRef<HTMLLabelElement>(null);
  const [startTimeError, setStartTimeError] = useState(false);
  const utcDate = startTime
    ? new Date(/(?:Z|[+-]\d{2}:?\d{2})$/i.test(startTime) ? startTime : `${startTime}Z`)
    : null;
  const utcInput = utcDate && Number.isFinite(utcDate.getTime()) ? utcDate.toISOString().slice(0, 19).replace("T", " ") : "";
  useEffect(() => {
    if (focusStartTime) startTimeRef.current?.querySelector("input")?.focus();
  }, [focusStartTime]);

  // Primary beam power curve
  useEffect(() => {
    const c = pbCanvas.current;
    if (!c || !estimate) return;
    const W = pbW;
    const H = Math.round(Math.max(260, W * 0.68));
    const ctx = setupCanvas(c, W, H, th.bg);
    if (!ctx) return;
    const box: Box = { x: 60, y: 12, w: W - 60 - 16, h: H - 12 - 48 };

    const { theta_deg: xs, power, physical_power, skasim_power } = estimate.primary_beam_curve;
    const parity = estimate.beam_model === "skasim";
    const comparison = parity ? physical_power : skasim_power;
    const halfPower = estimate.kpis.pb_fwhm_deg.value / 2;
    const passEdge = estimate.geometry.effective_fov_deg / 2;
    const maxX = Math.max(xs[xs.length - 1] ?? 0, halfPower * 1.05, passEdge * 1.05, 0.01);
    const arcmin = maxX * 60 < 150;
    const u = arcmin ? 60 : 1;
    const xOf = (theta: number) => box.x + (theta / maxX) * box.w;
    const yOf = (p: number) => box.y + (1 - p / 1.05) * box.h;

    const xStep = niceStep(maxX * u, 5);
    drawXAxis(ctx, box, niceTicks(0, maxX * u, 5).map((v) => ({ pos: xOf(v / u), label: fmtTick(v, xStep) })), th, {
      title: `Offset from pointing centre (${arcmin ? "arcmin" : "deg"})`,
    });
    drawYAxis(ctx, box, [0, 0.2, 0.4, 0.6, 0.8, 1].map((p) => ({ pos: yOf(p), label: fmtTick(p, 0.2) })), th, {
      title: "Relative power response",
    });

    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x, box.y, box.w, box.h);
    ctx.clip();
    // 50% level
    ctx.strokeStyle = th.green;
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 3]);
    line(ctx, box.x, crisp(yOf(0.5)), box.x + box.w, crisp(yOf(0.5)));
    ctx.setLineDash([1.5, 2.5]);
    line(ctx, crisp(xOf(halfPower)), yOf(0.5), crisp(xOf(halfPower)), box.y + box.h);
    // active pass FoV edge
    ctx.strokeStyle = th.tertiary;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([6, 3]);
    line(ctx, crisp(xOf(passEdge)), box.y, crisp(xOf(passEdge)), box.y + box.h);
    ctx.setLineDash([]);

    const drawCurve = (ys: number[], color: string, width: number, dash: number[]) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      xs.forEach((theta, i) => (i ? ctx.lineTo(xOf(theta), yOf(ys[i])) : ctx.moveTo(xOf(theta), yOf(ys[i]))));
      ctx.stroke();
      ctx.setLineDash([]);
    };
    drawCurve(comparison, th.amber, 1.6, [6, 4]);
    drawCurve(power, th.primary, 2.2, []);

    // HWHM dot + annotations
    ctx.fillStyle = th.green;
    ctx.beginPath();
    ctx.arc(xOf(halfPower), yOf(0.5), 3.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = font(10.5, 600);
    ctx.textBaseline = "bottom";
    ctx.textAlign = "left";
    const hLabel = `HWHM ${fmtDeg(halfPower)}`;
    ctx.fillText(hLabel, Math.min(xOf(halfPower) + 6, box.x + box.w - ctx.measureText(hLabel).width - 4), yOf(0.5) - 4);
    ctx.fillStyle = th.tertiary;
    const pLabel = `image "${estimate.active_tag}" edge ${fmtDeg(passEdge)}`;
    const pw = ctx.measureText(pLabel).width;
    const px = xOf(passEdge) + 6 + pw < box.x + box.w ? xOf(passEdge) + 6 : xOf(passEdge) - 6 - pw;
    ctx.fillText(pLabel, px, box.y + box.h - 6);
    ctx.restore();
    drawFrame(ctx, box, th);
    drawLegend(
      ctx,
      box,
      [
        { label: parity ? "SKASim 0.5 parity" : "Physical primary beam", color: th.primary, kind: "line" },
        { label: parity ? "Physical primary beam" : "SKASim 0.5 parity", color: th.amber, kind: "dash" },
        { label: "50% (FWHM)", color: th.green, kind: "dash" },
        { label: "Active pass FoV edge", color: th.tertiary, kind: "dash" },
      ],
      th,
      "tr",
    );
  }, [estimate, pbW, th]);

  // Elevation vs hour angle
  useEffect(() => {
    const c = elCanvas.current;
    if (!c || !estimate) return;
    const W = elW;
    const H = Math.round(Math.max(260, W * 0.68));
    const ctx = setupCanvas(c, W, H, th.bg);
    if (!ctx) return;
    const ha = estimate.track.ha_hours;
    const spanH = ha.length ? ha[ha.length - 1] - ha[0] : 0;
    // Above the plot: the track can pass through every corner.
    const legend: LegendItem[] = [
      { label: "Target, full sidereal day", color: th.muted, kind: "line" },
      { label: `Observed track (${spanH.toFixed(1)} h${spanH > 24 ? ", wraps" : ""})`, color: th.primary, kind: "line" },
      ...(estimate.track.fraction_below_limit > 0 ? [{ label: "Excluded: below the limit", color: th.red, kind: "dash" as const }] : []),
      { label: "Transit", color: th.secondary, kind: "marker" },
      { label: "Below elevation limit", color: th.red, kind: "fill", fill: th.redFill },
    ];
    const plotW = W - 60 - 16;
    const top = 8 + drawLegendRows(ctx, 60, 4, plotW, legend, th);
    const box: Box = { x: 60, y: top, w: plotW, h: H - top - 48 };
    const elLo = -10;
    const elHi = 92;
    const xOf = (h: number) => box.x + ((h + 12) / 24) * box.w;
    const yOf = (el: number) => box.y + (1 - (el - elLo) / (elHi - elLo)) * box.h;

    drawXAxis(ctx, box, [-12, -9, -6, -3, 0, 3, 6, 9, 12].map((h) => ({ pos: xOf(h), label: `${h > 0 ? "+" : h < 0 ? "−" : ""}${Math.abs(h)} h` })), th, {
      title: "Hour angle (h)",
    });
    drawYAxis(ctx, box, [0, 15, 30, 45, 60, 75, 90].map((e) => ({ pos: yOf(e), label: `${e}°` })), th, { title: "Elevation (°)" });

    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x, box.y, box.w, box.h);
    ctx.clip();
    // shaded elevation limit
    ctx.fillStyle = th.redFill;
    ctx.fillRect(box.x, yOf(minElDeg), box.w, box.y + box.h - yOf(minElDeg));
    ctx.strokeStyle = th.red;
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 3]);
    line(ctx, box.x, crisp(yOf(minElDeg)), box.x + box.w, crisp(yOf(minElDeg)));
    ctx.setLineDash([]);
    ctx.strokeStyle = th.muted;
    line(ctx, box.x, crisp(yOf(0)), box.x + box.w, crisp(yOf(0)));
    ctx.fillStyle = th.red;
    ctx.font = font(10.5, 600);
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText(`min elevation ${minElDeg}°`, box.x + box.w - 6, yOf(minElDeg) - 3);

    // full-day curve from site latitude and target declination
    const lat = (telescope?.lat_deg ?? -30.71) * RAD;
    const dec = estimate.center_dec_deg * RAD;
    const elAt = (h: number) =>
      Math.asin(Math.max(-1, Math.min(1, Math.sin(lat) * Math.sin(dec) + Math.cos(lat) * Math.cos(dec) * Math.cos(h * 15 * RAD)))) / RAD;
    ctx.strokeStyle = th.muted;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    for (let i = 0; i <= 240; i++) {
      const h = -12 + (i / 240) * 24;
      if (i) ctx.lineTo(xOf(h), yOf(elAt(h)));
      else ctx.moveTo(xOf(h), yOf(elAt(h)));
    }
    ctx.stroke();

    // observed track (wrapped into −12…+12 h); time below the limit is excluded from the
    // estimates and drawn dashed
    const el = estimate.track.elevation_deg;
    const limit = estimate.track.min_el_deg ?? minElDeg;
    const drawTrack = (up: boolean) => {
      ctx.strokeStyle = up ? th.primary : th.red;
      ctx.lineWidth = up ? 3.2 : 2;
      ctx.lineCap = "round";
      ctx.setLineDash(up ? [] : [5, 4]);
      ctx.beginPath();
      let prev: number | null = null;
      ha.forEach((h, i) => {
        const w = ((((h + 12) % 24) + 24) % 24) - 12;
        // a sample belongs to this pass if it or its predecessor is on this side of the limit
        const on = (el[i] >= limit) === up || (i > 0 && (el[i - 1] >= limit) === up);
        if (!on) {
          prev = null;
          return;
        }
        if (prev == null || Math.abs(w - prev) > 6) ctx.moveTo(xOf(w), yOf(el[i]));
        else ctx.lineTo(xOf(w), yOf(el[i]));
        prev = w;
      });
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.lineCap = "butt";
    };
    drawTrack(false);
    drawTrack(true);

    // transit peak
    const transit = estimate.track.transit_deg;
    if (transit > elLo) {
      ctx.fillStyle = th.secondary;
      ctx.strokeStyle = th.bg;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(xOf(0), yOf(transit), 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = th.ink;
      ctx.font = font(10.5, 600);
      ctx.textAlign = "left";
      ctx.textBaseline = transit > 80 ? "top" : "bottom";
      ctx.fillText(`transit ${transit.toFixed(1)}°`, xOf(0) + 8, yOf(transit) + (transit > 80 ? 4 : -4));
    }
    ctx.restore();
    drawFrame(ctx, box, th);
  }, [estimate, elW, th, minElDeg, telescope]);

  const below = estimate?.track.fraction_below_limit ?? 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div className="toolbar" style={{ justifyContent: "space-between" }}>
        <div className="toolbar-group" style={{ gap: 12, flexWrap: "wrap" }}>
          <label ref={startTimeRef} style={{ display: "flex", alignItems: "center", gap: 6 }} title="Optional: leave empty to centre the track on transit (default)">
            Start time (UTC, optional)
            <BufferedTextInput
              className="mono"
              data-field="start_time"
              placeholder="YYYY-MM-DD HH:MM"
              style={{ width: 168 }}
              value={utcInput}
              aria-invalid={startTimeError}
              onFocus={() => setStartTimeError(false)}
              onCommit={(text) => {
                const utc = text.trim() ? parseUtc(text) : null;
                setStartTimeError(!!text.trim() && !utc);
                if (utc || !text.trim()) onStartTimeChange(utc);
              }}
            />
          </label>
          {startTimeError && <span className="badge-warn" role="alert">Not changed: write the start as YYYY-MM-DD HH:MM</span>}
          {startTime && <button className="btn btn-sm" onClick={() => onStartTimeChange(null)}>Clear (centre on transit)</button>}
          <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
            Min elevation (°)
            <BufferedNumberInput
              min={0}
              max={85}
              step={5}
              value={minElDeg}
              data-field="min_el_deg"
              onCommit={onMinElChange}
              style={{ width: 58 }}
            />
          </label>
        </div>
        <span className="stats-line">
          {telescope && <span>site lat <b className="mono">{telescope.lat_deg.toFixed(2)}°</b></span>}
          {estimate && <span>{startTime ? "explicit UTC start" : "track centred on transit"}</span>}
          {estimate && below > 0 && (
            <span
              className="badge-warn"
              title="The estimates (uv coverage, PSF, noise, preview) use only the time above the minimum elevation. SKASim 0.5 simulates the whole track."
            >
              {(below * 100).toFixed(0)}% of track below {minElDeg}°
              {estimate.track.on_source_time_s != null && ` · ${fmtDuration(estimate.track.on_source_time_s)} on source`}
            </span>
          )}
        </span>
      </div>

      <div className="plot-grid-2">
        <div className="plot-card">
          <div className="plot-card-head">
            <span>
              Primary beam power{" "}
              {estimate && (
                <span className="section-summary">
                  FWHM {fmtDeg(estimate.kpis.pb_fwhm_deg.value)} at {estimate.grid.mean_freq_mhz.toFixed(1)} MHz{" "}
                  <ProvenanceBadge provenance={estimate.primary_beam_curve.provenance} showText />
                </span>
              )}
            </span>
            <button className="btn btn-sm" disabled={!estimate} onClick={() => downloadCanvasPng(pbCanvas.current, "skasim-primary-beam.png")}>PNG</button>
          </div>
          <div className="plot-canvas-wrap" ref={pbWrap}>
            <canvas ref={pbCanvas} aria-label="Primary beam power versus offset" />
            {!estimate && <PlotEmpty note={missing} />}
          </div>
        </div>

        <div className="plot-card">
          <div className="plot-card-head">
            <span>
              Elevation{" "}
              {estimate && <span className="section-summary">Dec {estimate.center_dec_deg.toFixed(2)}° · transit {estimate.track.transit_deg.toFixed(1)}°</span>}
            </span>
            <button className="btn btn-sm" disabled={!estimate} onClick={() => downloadCanvasPng(elCanvas.current, "skasim-elevation.png")}>PNG</button>
          </div>
          <div className="plot-canvas-wrap" ref={elWrap}>
            <canvas ref={elCanvas} aria-label="Elevation versus hour angle" />
            {!estimate && <PlotEmpty note={missing} />}
          </div>
        </div>
      </div>

      {estimate && (
        <div className="plot-card">
          <div className="plot-card-head">
            <span>
              Bandwidth &amp; time smearing{" "}
              <span className="section-summary">
                Δν {(estimate.grid.channel_width_mhz * 1000).toPrecision(4)} kHz · τ {estimate.sampling.dump_time_s ?? DEFAULT_DUMP_S} s{" "}
                <ProvenanceBadge provenance="estimate" showText />
              </span>
            </span>
          </div>
          <table className="data-table">
            <thead>
              <tr>
                <th>Location</th>
                <th title="Closed-form Bridle & Schwab (1999) erf peak retention for a square channel bandpass (Estimate)">
                  Bandwidth peak retention (Bridle &amp; Schwab)
                </th>
                <th title="Azimuthal mean over position angle of the per-sample UV-track model's time-only peak retention, whitened by the elliptical PSF (Estimate)">
                  Time-averaging peak retention (per-sample model, azimuthal mean)
                </th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(estimate.smearing).map(([loc, v]) => (
                <tr key={loc}>
                  <td>{locationLabel(loc)}</td>
                  <td className={v.bandwidth_peak < 0.95 ? "badge-warn" : ""}>{(v.bandwidth_peak * 100).toFixed(1)}%</td>
                  <td className={v.time_peak < 0.95 ? "badge-warn" : ""}>{(v.time_peak * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
