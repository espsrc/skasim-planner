import { useState } from "react";
import type { EstimateResponse, Provenance } from "../api/client";
import { fmtAngleArcsec, fmtBytes, fmtDeg, fmtJy, fmtKelvin } from "../utils/format";
import { ProvenanceBadge } from "./ProvenanceBadge";

interface KpiProps {
  label: string;
  value: string;
  metric?: { provenance: Provenance; formula?: string };
  hint?: string;
  tone?: "warn" | "err" | null;
  showProvText: boolean;
}

/** One compact KPI cell of the header strip: label + provenance badge over a bold value. */
function Kpi({ label, value, metric, hint, tone = null, showProvText }: KpiProps) {
  const tooltip = [hint, metric?.formula ? `Formula: ${metric.formula}` : null].filter(Boolean).join("\n");
  return (
    <div className={`kpi-item ${tone ? `kpi-${tone}` : ""}`} title={tooltip || undefined}>
      <span className="kpi-label">
        {label}
        {metric && <ProvenanceBadge provenance={metric.provenance} formula={metric.formula} showText={showProvText} />}
      </span>
      <span className="kpi-val">{value}</span>
    </div>
  );
}

interface Props {
  title: string;
  onTitleChange: (t: string) => void;
  estimate: EstimateResponse | null;
  busy: boolean;
  drawerOpen: boolean;
  onToggleDrawer: () => void;
  theme: "light" | "dark";
  onToggleTheme: () => void;
  showProvText: boolean;
  onToggleProvText: () => void;
  onExportConfig: () => void;
  onExportSummaryMd: () => void;
  onExportSummaryJson: () => void;
  onExportSession: () => void;
  onImportSessionFile: (file: File) => void;
  onResetAll: () => void;
}

export function Header({
  title,
  onTitleChange,
  estimate,
  busy,
  drawerOpen,
  onToggleDrawer,
  theme,
  onToggleTheme,
  showProvText,
  onToggleProvText,
  onExportConfig,
  onExportSummaryMd,
  onExportSummaryJson,
  onExportSession,
  onImportSessionFile,
  onResetAll,
}: Props) {
  const [helpOpen, setHelpOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);

  const kpis = estimate?.kpis;
  const track = estimate?.track;
  const transitTone = !track ? null : track.transit_deg <= 0 ? "err" : track.fraction_below_limit > 0 ? "warn" : null;
  const checks = estimate?.checks ?? [];
  const nErr = checks.filter((c) => c.severity === "error").length;
  const nWarn = checks.filter((c) => c.severity === "warning").length;

  return (
    <header className="app-header">
      <div className="brand">
        <span className="brand-mark">S</span>
        <span>SKASim Planner</span>
      </div>

      <input
        className="title-input"
        value={title}
        onChange={(e) => onTitleChange(e.target.value)}
        aria-label="Observation plan title"
      />

      <div className="kpi-strip">
        <Kpi
          label="Cont. rms"
          metric={kpis?.continuum_rms_jy}
          value={kpis ? fmtJy(kpis.continuum_rms_jy.value, "/b") : "—"}
          hint="Weighted continuum image rms over the full band (pass weighting included)"
          showProvText={showProvText}
        />
        <Kpi
          label="Chan. rms"
          metric={kpis?.channel_rms_jy}
          value={kpis ? fmtJy(kpis.channel_rms_jy.value, "/b") : "—"}
          hint={estimate ? `Per-channel image rms (Δν = ${Number((estimate.grid.channel_width_mhz * 1000).toPrecision(4))} kHz)` : "Per-channel image rms"}
          showProvText={showProvText}
        />
        <Kpi
          label="ΔT_b"
          metric={kpis?.brightness_temp_k}
          value={kpis ? fmtKelvin(kpis.brightness_temp_k.value) : "—"}
          hint="Brightness-temperature rms of the image noise: ΔT_b = σ λ² / (2 k_B Ω_beam), Ω_beam = 1.133 θ_maj θ_min"
          showProvText={showProvText}
        />
        <Kpi
          label={`PSF (${estimate?.active_tag ?? "pass"})`}
          metric={kpis?.psf_maj_arcsec}
          value={kpis ? `${fmtAngleArcsec(kpis.psf_maj_arcsec.value)} × ${fmtAngleArcsec(kpis.psf_min_arcsec.value)}` : "—"}
          hint={kpis ? `Synthesised beam FWHM, PA ${kpis.psf_pa_deg.value.toFixed(0)}°` : "Synthesised beam FWHM"}
          showProvText={showProvText}
        />
        <Kpi
          label="PB FWHM"
          metric={kpis?.pb_fwhm_deg}
          value={kpis ? fmtDeg(kpis.pb_fwhm_deg.value) : "—"}
          hint="Primary-beam full width at half maximum at the band centre"
          showProvText={showProvText}
        />
        <Kpi
          label="LAS"
          metric={kpis?.las_arcsec}
          value={kpis ? fmtAngleArcsec(kpis.las_arcsec.value) : "—"}
          hint="Largest angular scale recoverable from the shortest baseline"
          showProvText={showProvText}
        />
        <Kpi
          label="Transit el."
          metric={track ? {
            provenance: "estimate",
            formula: "sin(el_max) = sin φ sin δ + cos φ cos δ (site latitude φ, target declination δ)",
          } : undefined}
          value={track ? `${track.transit_deg.toFixed(1)}°` : "—"}
          tone={transitTone}
          hint={track
            ? track.transit_deg <= 0
              ? "Target never rises above the horizon at this site"
              : track.fraction_below_limit > 0
                ? `${(track.fraction_below_limit * 100).toFixed(0)}% of the track is below the ${track.min_el_deg}° elevation limit`
                : `Whole track above the ${track.min_el_deg}° elevation limit`
            : "Maximum elevation at transit"}
          showProvText={showProvText}
        />
        <Kpi
          label="MS size"
          metric={kpis?.ms_size_bytes}
          value={kpis ? fmtBytes(kpis.ms_size_bytes.value) : "—"}
          hint="Estimated Measurement Set size of the full SKASim run"
          showProvText={showProvText}
        />
      </div>

      <div className="header-actions">
        {busy && <span className="section-summary">Updating…</span>}

        <button className="checks-chip" onClick={onToggleDrawer} title="Open Details & Checks drawer">
          {nErr > 0 && <span className="badge-err">{nErr} err</span>}
          {nWarn > 0 && <span className="badge-warn">{nWarn} warn</span>}
          {nErr === 0 && nWarn === 0 && <span className="badge-ok">OK</span>}
        </button>

        <button
          className="btn btn-reset"
          onClick={onResetAll}
          title="Reset the entire plan, demo models, view, zoom and channel to the default worked example"
        >
          ↺ Reset all
        </button>

        <button
          className="btn btn-primary"
          onClick={() => {
            setExportOpen((o) => !o);
            setHelpOpen(false);
          }}
        >
          Export ▾
        </button>

        <button
          className="btn"
          onClick={() => {
            setHelpOpen((o) => !o);
            setExportOpen(false);
          }}
          title="Provenance legend & shortcuts"
        >
          ?
        </button>

        <button className="btn" onClick={onToggleTheme} title="Toggle light/dark theme">
          {theme === "dark" ? "☀" : "☾"}
        </button>

        <button className="btn" onClick={onToggleDrawer} title="Toggle right drawer">
          {drawerOpen ? "⇥" : "⇤"}
        </button>

        {exportOpen && (
          <div className="popover" onMouseLeave={() => setExportOpen(false)}>
            <strong>Export &amp; Sessions</strong>
            <button
              className="btn btn-primary"
              onClick={() => {
                setExportOpen(false);
                onExportConfig();
              }}
            >
              Download SKASim Config (.json)
            </button>
            <button
              className="btn"
              onClick={() => {
                setExportOpen(false);
                onExportSummaryMd();
              }}
            >
              Download Observation Summary (.md)
            </button>
            <button
              className="btn"
              onClick={() => {
                setExportOpen(false);
                onExportSummaryJson();
              }}
            >
              Download Observation Summary (.json)
            </button>
            <hr style={{ width: "100%", border: 0, borderTop: "1px solid var(--border)" }} />
            <button
              className="btn"
              onClick={() => {
                setExportOpen(false);
                onExportSession();
              }}
            >
              Save Planner Session (.json)
            </button>
            <label className="btn" style={{ justifyContent: "center" }}>
              Load Planner Session…
              <input
                type="file"
                accept=".json"
                style={{ display: "none" }}
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) onImportSessionFile(f);
                  e.target.value = "";
                  setExportOpen(false);
                }}
              />
            </label>
          </div>
        )}

        {helpOpen && (
          <div className="popover" onMouseLeave={() => setHelpOpen(false)}>
            <strong>Provenance Legend</strong>
            <div className="kv-row">
              <span>SKASim rule (exact)</span>
              <ProvenanceBadge provenance="skasim_rule" showText />
            </div>
            <div className="kv-row">
              <span>Planner estimate</span>
              <ProvenanceBadge provenance="estimate" showText />
            </div>
            <div className="kv-row">
              <span>Placeholder data</span>
              <ProvenanceBadge provenance="placeholder" showText />
            </div>
            <div className="kv-row">
              <span>Full simulation needed</span>
              <ProvenanceBadge provenance="full_sim_needed" showText />
            </div>
            <label style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 4 }}>
              <input type="checkbox" checked={showProvText} onChange={onToggleProvText} />
              Show provenance as text labels
            </label>
            <hr style={{ width: "100%", border: 0, borderTop: "1px solid var(--border)" }} />
            <strong>Shortcuts</strong>
            <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
              <code>1–5</code> switch tabs · <code>+</code>/<code>−</code>/<code>0</code> zoom sky ·{" "}
              <code>d</code> toggle Dirty/Restored · drag the splitter to resize the setup panel
            </div>
          </div>
        )}
      </div>
    </header>
  );
}
