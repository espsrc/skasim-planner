import { useEffect, useRef } from "react";
import type { EstimateResponse, PresetsResponse, ReceiverBand } from "../../api/client";
import { downloadCanvasPng } from "../../utils/canvasExport";
import { fmtFreq, fmtJy, modelColor } from "../../utils/format";

interface Props {
  estimate: EstimateResponse | null;
  bands: ReceiverBand[];
  freqRange: [number, number];
  presets: PresetsResponse | null;
  frequencyMhz: number;
  lineName: string;
  onRetuneFreq: (freqMhz: number) => void;
}

export function SpectrumTab({ estimate, bands, freqRange, presets, frequencyMhz, lineName, onRetuneFreq }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const zoomRef = useRef<HTMLCanvasElement>(null);

  const [fMin, fMax] = freqRange;
  const logMin = Math.log10(fMin);
  const logMax = Math.log10(fMax);

  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const W = 880;
    const H = 300;
    const dpr = window.devicePixelRatio || 1;
    c.width = W * dpr;
    c.height = H * dpr;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const padL = 62;
    const padR = 20;
    const plotW = W - padL - padR;
    const xOf = (f: number) => padL + ((Math.log10(Math.max(fMin, Math.min(fMax, f))) - logMin) / (logMax - logMin)) * plotW;

    ctx.fillStyle = "#111622";
    ctx.fillRect(0, 0, W, H);

    // Lane 1: Receiver bands
    ctx.fillStyle = "#98a4bc";
    ctx.font = "11px sans-serif";
    ctx.fillText("Bands", 8, 30);
    bands.forEach((b, i) => {
      const x1 = xOf(b.lo_mhz);
      const x2 = xOf(b.hi_mhz);
      ctx.fillStyle = i % 2 === 0 ? "rgba(91,124,250,0.22)" : "rgba(56,189,248,0.18)";
      ctx.fillRect(x1, 14, Math.max(2, x2 - x1), 24);
      ctx.strokeStyle = "rgba(147,197,253,0.45)";
      ctx.strokeRect(x1, 14, Math.max(2, x2 - x1), 24);
      ctx.fillStyle = "#e7ecf5";
      ctx.fillText(`B${b.id}`, x1 + 5, 30);
    });

    // Lane 2: Observed band (draggable strip)
    ctx.fillStyle = "#98a4bc";
    ctx.fillText("Obs band", 8, 68);
    ctx.fillStyle = "rgba(255,255,255,0.04)";
    ctx.fillRect(padL, 48, plotW, 30);
    if (estimate) {
      const [lo, hi] = estimate.grid.band_edges_mhz;
      const x1 = xOf(lo);
      const x2 = xOf(hi);
      ctx.fillStyle = "rgba(251,191,36,0.35)";
      ctx.fillRect(x1, 50, Math.max(4, x2 - x1), 26);
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 1.6;
      ctx.strokeRect(x1, 50, Math.max(4, x2 - x1), 26);
      ctx.fillStyle = "#fde68a";
      ctx.fillText(`${fmtFreq(estimate.grid.mean_freq_mhz)} (${estimate.grid.n_channels} ch)`, Math.min(x1 + 6, W - 180), 67);
    }

    // Lane 3: Spectral lines
    ctx.fillStyle = "#98a4bc";
    ctx.fillText("Lines", 8, 106);
    if (presets) {
      for (const line of presets.lines) {
        if (line.freq_mhz < fMin || line.freq_mhz > fMax) continue;
        const lx = xOf(line.freq_mhz);
        ctx.strokeStyle = "rgba(74,222,128,0.65)";
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(lx, 90);
        ctx.lineTo(lx, H - 36);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#86efac";
        ctx.font = "10px sans-serif";
        ctx.fillText(line.name, lx + 3, 104);
      }
    }

    // Lane 4: Apparent model spectra (log flux)
    const topY = 122;
    const botY = H - 36;
    ctx.strokeStyle = "rgba(152,164,188,0.28)";
    ctx.strokeRect(padL, topY, plotW, botY - topY);

    const spectra = estimate?.model_spectra ?? [];
    let minLogS = Infinity;
    let maxLogS = -Infinity;
    for (const { flux_jy } of spectra) {
      for (const flux of flux_jy) {
        if (flux <= 0 || !Number.isFinite(flux)) continue;
        const log = Math.log10(flux);
        minLogS = Math.min(minLogS, Math.floor(log - 0.3));
        maxLogS = Math.max(maxLogS, Math.ceil(log + 0.3));
      }
    }
    if (minLogS === Infinity) [minLogS, maxLogS] = [-5, 1];
    const yOf = (flux: number) => {
      const lv = Math.log10(Math.max(10 ** minLogS, flux));
      return botY - ((lv - minLogS) / Math.max(0.5, maxLogS - minLogS)) * (botY - topY);
    };

    // Y grid ticks
    ctx.fillStyle = "#98a4bc";
    ctx.font = "10px monospace";
    for (let p = minLogS; p <= maxLogS; p += Math.max(1, Math.ceil((maxLogS - minLogS) / 7))) {
      const y = yOf(10 ** p);
      ctx.strokeStyle = "rgba(152,164,188,0.12)";
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillText(`1e${p} Jy`, 6, y + 3);
    }

    // Plot each model curve
    spectra.forEach((s, idx) => {
      ctx.strokeStyle = modelColor(s.color_index);
      ctx.lineWidth = 2;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < s.freq_mhz.length; i++) {
        const f = s.freq_mhz[i];
        const fl = s.flux_jy[i];
        if (!Number.isFinite(fl) || fl <= 0 || f < fMin || f > fMax) {
          started = false;
          continue;
        }
        const x = xOf(f);
        const y = yOf(fl);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      ctx.fillStyle = modelColor(s.color_index);
      ctx.font = "11px sans-serif";
      ctx.fillText(s.name, padL + 10 + idx * 145, topY + 15);
    });

    // X log frequency ticks
    const ticks = fMax > 1000 ? [350, 500, 700, 1000, 1400, 2000, 3000, 5000, 8000, 12000, 15400] : [50, 75, 100, 150, 200, 250, 300, 350];
    ctx.fillStyle = "#98a4bc";
    ctx.font = "10.5px monospace";
    for (const t of ticks) {
      if (t < fMin || t > fMax) continue;
      const x = xOf(t);
      ctx.strokeStyle = "rgba(152,164,188,0.2)";
      ctx.beginPath();
      ctx.moveTo(x, botY);
      ctx.lineTo(x, botY + 5);
      ctx.stroke();
      ctx.fillText(t >= 1000 ? `${t / 1000}G` : `${t}M`, x - 14, botY + 18);
    }
  }, [estimate, bands, fMin, fMax, logMin, logMax, presets]);

  const restFreq = presets?.lines.find((line) => line.name === lineName)?.freq_mhz ?? 1420.405752;
  const redshift = Math.max(0, restFreq / frequencyMhz - 1);

  useEffect(() => {
    const canvas = zoomRef.current;
    if (!canvas || !estimate) return;
    drawObservingBand(canvas, estimate, presets?.lines ?? [], redshift);
  }, [estimate, presets, redshift]);

  const retuneFromClientX = (clientX: number) => {
    const c = canvasRef.current;
    if (!c) return;
    const rect = c.getBoundingClientRect();
    const padL = (62 / 880) * rect.width;
    const padR = (20 / 880) * rect.width;
    const frac = Math.max(0, Math.min(1, (clientX - rect.left - padL) / (rect.width - padL - padR)));
    const freq = 10 ** (logMin + frac * (logMax - logMin));
    onRetuneFreq(Number(freq.toFixed(4)));
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <div className="toolbar" style={{ justifyContent: "space-between" }}>
        <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
          Drag horizontally on the spectrum strip to retune the observed centre frequency.
        </span>
        <button
          className="btn btn-sm"
          onClick={() => downloadCanvasPng(canvasRef.current, "skasim-spectrum.png")}
        >
          Export PNG
        </button>
      </div>
      <div className="plot-card">
        <canvas
          ref={canvasRef}
          aria-label="Full-band spectrum"
          style={{ width: "100%", maxWidth: 960, height: "auto", cursor: "ew-resize", borderRadius: 4, touchAction: "pan-y" }}
          onPointerDown={(e) => {
            if (e.button !== 0) return;
            e.currentTarget.setPointerCapture(e.pointerId);
            retuneFromClientX(e.clientX);
          }}
          onPointerMove={(e) => {
            if (e.currentTarget.hasPointerCapture(e.pointerId)) retuneFromClientX(e.clientX);
          }}
        />
      </div>
      <div className="plot-card">
        <div className="plot-card-head">
          <span>Zoomed observing band</span>
          {estimate && <span className="section-summary">{estimate.grid.n_channels} channels · z = {redshift.toFixed(4)}</span>}
          <button className="btn btn-sm" disabled={!estimate}
            onClick={() => downloadCanvasPng(zoomRef.current, "skasim-observing-band.png")}>
            PNG
          </button>
        </div>
        {estimate ? (
          <canvas ref={zoomRef} aria-label="Linear observing band with channel centres, line frequencies, radio velocity and apparent flux"
            style={{ width: "100%", maxWidth: 960, height: "auto", borderRadius: 4 }} />
        ) : <span className="section-summary">Computing observing band…</span>}
      </div>
    </div>
  );
}

type SpectralLine = PresetsResponse["lines"][number];

function drawObservingBand(
  canvas: HTMLCanvasElement,
  estimate: EstimateResponse,
  lines: SpectralLine[],
  redshift: number,
) {
  const { grid, model_spectra } = estimate;
  const [lo, hi] = grid.band_edges_mhz;
  if (!(hi > lo)) return;
  const width = 880;
  const height = 320;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#111622";
  ctx.fillRect(0, 0, width, height);

  const left = 78;
  const right = width - 49;
  const top = 53;
  const bottom = height - 52;
  const x = (freq: number) => left + (freq - lo) / (hi - lo) * (right - left);
  const threshold = 5 * (estimate.kpis.channel_rms_jy.value ?? 0);
  let maxFlux = 0;
  let minFlux = Infinity;
  const include = (flux: number) => {
    if (flux <= 0 || !Number.isFinite(flux)) return;
    maxFlux = Math.max(maxFlux, flux);
    minFlux = Math.min(minFlux, flux);
  };
  include(threshold);
  for (const spectrum of model_spectra) {
    spectrum.freq_mhz.forEach((freq, i) => {
      if (freq >= lo && freq <= hi) include(spectrum.flux_jy[i]);
      const next = spectrum.freq_mhz[i + 1];
      if (next == null || next === freq) return;
      // Include interpolated values at the plot edges for a band narrower than the sampling.
      for (const edge of [lo, hi]) {
        const fraction = (edge - freq) / (next - freq);
        if (fraction <= 0 || fraction >= 1) continue;
        const a = spectrum.flux_jy[i];
        const b = spectrum.flux_jy[i + 1];
        if (a > 0 && b > 0) include(Math.exp(Math.log(a) * (1 - fraction) + Math.log(b) * fraction));
        else include(a * (1 - fraction) + b * fraction);
      }
    });
  }
  const minLog = minFlux < Infinity ? Math.floor(Math.log10(minFlux) - 0.2) : -6;
  const maxLog = maxFlux > 0 ? Math.ceil(Math.log10(maxFlux) + 0.15) : 0;
  const y = (flux: number) => bottom - (Math.log10(Math.max(10 ** minLog, flux)) - minLog) / (maxLog - minLog) * (bottom - top);
  const line = (x1: number, y1: number, x2: number, y2: number) => {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  };

  ctx.font = "11px monospace";
  ctx.fillStyle = "#98a4bc";
  ctx.textAlign = "center";
  ctx.fillText("Radio velocity relative to band centre (km/s)", (left + right) / 2, 15);
  ctx.fillText("Frequency (MHz)", (left + right) / 2, height - 12);
  const centre = (lo + hi) / 2;
  const frequencyDigits = Math.max(2, Math.min(9, Math.ceil(-Math.log10((hi - lo) / 5)) + 1));
  for (let i = 0; i <= 5; i++) {
    const freq = lo + (hi - lo) * i / 5;
    const px = x(freq);
    const velocity = 299792.458 * (centre - freq) / centre;
    ctx.strokeStyle = "rgba(152,164,188,0.22)";
    line(px, top - 4, px, bottom + 4);
    ctx.fillText(freq.toFixed(frequencyDigits), px, bottom + 26);
    ctx.fillText(velocity.toFixed(Math.abs(velocity) < 1 ? 3 : 1), px, top - 12);
  }
  ctx.textAlign = "right";
  for (let p = minLog; p <= maxLog; p += Math.max(1, Math.ceil((maxLog - minLog) / 6))) {
    const py = y(10 ** p);
    ctx.strokeStyle = "rgba(152,164,188,0.16)";
    line(left, py, right, py);
    ctx.fillText(`1e${p} Jy`, left - 6, py + 4);
  }

  const stride = Math.max(1, Math.ceil(grid.n_channels / ((right - left) / 2)));
  ctx.strokeStyle = "rgba(152,164,188,0.58)";
  for (let i = 0; i < grid.n_channels; i += stride) {
    const px = x(grid.mean_freq_mhz + (i - (grid.n_channels - 1) / 2) * grid.channel_width_mhz);
    if (px >= left && px <= right) line(px, bottom, px, bottom + 7);
  }

  const markers = lines.flatMap(({ freq_mhz, name }) => [
    { freq: freq_mhz, name, redshifted: false },
    ...(redshift > 1e-6 ? [{ freq: freq_mhz / (1 + redshift), name, redshifted: true }] : []),
  ]).filter(({ freq }) => freq >= lo && freq <= hi);
  ctx.textAlign = "left";
  ctx.font = "11px sans-serif";
  markers.forEach(({ freq, name, redshifted }, index) => {
    const px = x(freq);
    const color = redshifted ? "#c4b5fd" : "#86efac";
    ctx.strokeStyle = color;
    ctx.setLineDash(redshifted ? [5, 3] : [2, 4]);
    line(px, top, px, bottom);
    const label = `${name} (${redshifted ? "shifted" : "rest"})`;
    ctx.fillStyle = color;
    ctx.fillText(label, Math.min(px + 4, right - ctx.measureText(label).width), top + 14 + (index % 3) * 13);
  });

  if (threshold > 0 && Number.isFinite(threshold)) {
    const py = y(threshold);
    ctx.strokeStyle = "#fbbf24";
    ctx.setLineDash([6, 4]);
    line(left, py, right, py);
    ctx.fillStyle = "#fbbf24";
    ctx.fillText(`5σ per channel · ${fmtJy(threshold, "/beam")}`, left + 6, py - 5);
  }
  ctx.setLineDash([]);

  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, right - left, bottom - top);
  ctx.clip();
  for (const spectrum of model_spectra) {
    ctx.strokeStyle = modelColor(spectrum.color_index);
    ctx.fillStyle = ctx.strokeStyle;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    let drawing = false;
    spectrum.freq_mhz.forEach((freq, i) => {
      const flux = spectrum.flux_jy[i];
      if (!Number.isFinite(flux)) {
        drawing = false;
        return;
      }
      if (drawing) ctx.lineTo(x(freq), y(flux));
      else ctx.moveTo(x(freq), y(flux));
      drawing = true;
    });
    ctx.stroke();
    if (spectrum.freq_mhz.length === 1 && spectrum.flux_jy[0] > 0) {
      ctx.fillRect(x(spectrum.freq_mhz[0]) - 2, y(spectrum.flux_jy[0]) - 2, 4, 4);
    }
  }
  ctx.restore();
}
