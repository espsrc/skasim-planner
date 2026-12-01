import { useEffect, useRef } from "react";
import type { EstimateResponse, PresetsResponse, ReceiverBand } from "../../api/client";
import { downloadCanvasPng } from "../../utils/canvasExport";
import { fmtFreq, modelColor } from "../../utils/format";

interface Props {
  estimate: EstimateResponse | null;
  bands: ReceiverBand[];
  freqRange: [number, number];
  presets: PresetsResponse | null;
  onRetuneFreq: (freqMhz: number) => void;
}

export function SpectrumTab({ estimate, bands, freqRange, presets, onRetuneFreq }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const dragging = useRef(false);

  const [fMin, fMax] = freqRange;
  const logMin = Math.log10(fMin);
  const logMax = Math.log10(fMax);

  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const W = 880;
    const H = 420;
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
    const positiveFluxes = spectra.flatMap((s) => s.flux_jy).filter((v) => v > 0);
    const minLogS = positiveFluxes.length ? Math.floor(Math.log10(Math.min(...positiveFluxes)) - 0.3) : -5;
    const maxLogS = positiveFluxes.length ? Math.ceil(Math.log10(Math.max(...positiveFluxes)) + 0.3) : 1;
    const yOf = (flux: number) => {
      const lv = Math.log10(Math.max(10 ** minLogS, flux));
      return botY - ((lv - minLogS) / Math.max(0.5, maxLogS - minLogS)) * (botY - topY);
    };

    // Y grid ticks
    ctx.fillStyle = "#98a4bc";
    ctx.font = "10px monospace";
    for (let p = minLogS; p <= maxLogS; p++) {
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
        if (fl <= 0 || f < fMin || f > fMax) continue;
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

  const retuneFromClientX = (clientX: number) => {
    const c = canvasRef.current;
    if (!c) return;
    const rect = c.getBoundingClientRect();
    const padL = (62 / 880) * rect.width;
    const padR = (20 / 880) * rect.width;
    const frac = Math.max(0, Math.min(1, (clientX - rect.left - padL) / (rect.width - padL - padR)));
    const freq = 10 ** (logMin + frac * (logMax - logMin));
    onRetuneFreq(Number(freq.toFixed(2)));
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
          style={{ width: "100%", maxWidth: 960, height: "auto", cursor: "ew-resize", borderRadius: 4 }}
          onMouseDown={(e) => {
            dragging.current = true;
            retuneFromClientX(e.clientX);
          }}
          onMouseMove={(e) => {
            if (dragging.current) retuneFromClientX(e.clientX);
          }}
          onMouseUp={() => {
            dragging.current = false;
          }}
          onMouseLeave={() => {
            dragging.current = false;
          }}
        />
      </div>
    </div>
  );
}
