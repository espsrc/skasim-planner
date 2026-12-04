import { memo, useState } from "react";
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

interface KpiStripProps {
  estimate: EstimateResponse | null;
  siteLabel?: string;
  showProvText: boolean;
}

/** Compact telemetry strip of key observation metrics (rendered on the right side of the tab bar). */
export const KpiStrip = memo(function KpiStrip({ estimate, siteLabel, showProvText }: KpiStripProps) {
  const kpis = estimate?.kpis;
  const track = estimate?.track;
  const transitTone = !track ? null : track.transit_deg <= 0 ? "err" : track.fraction_below_limit > 0 ? "warn" : null;
  return (
    <div className="tab-kpis" role="region" aria-label="Key observation metrics">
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
              ? `Target never rises above the horizon${siteLabel ? ` at ${siteLabel}` : " at this site"}`
              : track.fraction_below_limit > 0
                ? `${(track.fraction_below_limit * 100).toFixed(0)}% of the track is below the ${track.min_el_deg}° elevation limit${siteLabel ? ` at ${siteLabel}` : ""}`
                : `Whole track above the ${track.min_el_deg}° elevation limit${siteLabel ? ` at ${siteLabel}` : ""}`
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
    </div>
  );
});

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
  onImportConfigFile: (file: File) => void;
  onExportSummaryMd: () => void;
  onExportSummaryJson: () => void;
  onExportSession: () => void;
  onImportSessionFile: (file: File) => void;
  onResetAll: () => void;
}

export const Header = memo(function Header({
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
  onImportConfigFile,
  onExportSummaryMd,
  onExportSummaryJson,
  onExportSession,
  onImportSessionFile,
  onResetAll,
}: Props) {
  const [helpOpen, setHelpOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);

  const checks = estimate?.checks ?? [];
  const nErr = checks.filter((c) => c.severity === "error").length;
  const nWarn = checks.filter((c) => c.severity === "warning").length;

  return (
    <header className="app-header">
        <div className="brand" title="skasim-planner">
          <span className="brand-mark-wrap">
            <img src="/skasim-mark.png" alt="" className="brand-mark" draggable={false} />
          </span>
          <span className="brand-wordmark" aria-label="skasim-planner">
            skas<span className="brand-i" aria-hidden="true">ı</span>m
            <span className="brand-sub">-planner</span>
          </span>
        </div>

        <span className="header-divider" aria-hidden />

        <input
          className="title-input"
          value={title}
          onChange={(e) => onTitleChange(e.target.value)}
          aria-label="Observation plan title"
        />

        <div className="header-actions">
        <span
          className={`sync-dot ${busy ? "busy" : ""}`}
          role="status"
          aria-live="polite"
          title={busy ? "Updating estimates…" : "Up to date"}
        >
          <i aria-hidden />
          <span className="sync-label">{busy ? "Updating" : "Up to date"}</span>
        </span>

        <button className="checks-chip" onClick={onToggleDrawer} title="Open the Details & checks drawer">
          {nErr > 0 && <span className="badge-err"><i className="dot" />{nErr} {nErr === 1 ? "error" : "errors"}</span>}
          {nWarn > 0 && <span className="badge-warn"><i className="dot" />{nWarn} {nWarn === 1 ? "warning" : "warnings"}</span>}
          {nErr === 0 && nWarn === 0 && <span className="badge-ok"><i className="dot" />Checks OK</span>}
        </button>

        <button
          className="btn btn-ghost btn-reset"
          onClick={onResetAll}
          title="Reset the entire plan, demo models, view, zoom and channel to the default worked example"
        >
          ↺ Reset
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

        <span className="header-divider" aria-hidden />

        <button
          className={`btn btn-icon ${helpOpen ? "is-on" : ""}`}
          onClick={() => {
            setHelpOpen((o) => !o);
            setExportOpen(false);
          }}
          title="Provenance legend & shortcuts"
          aria-label="Help"
        >
          ?
        </button>

        <button className="btn btn-icon" onClick={onToggleTheme} title="Toggle light/dark theme" aria-label="Toggle theme">
          {theme === "dark" ? "☀" : "☾"}
        </button>

        <button
          className={`btn btn-icon ${drawerOpen ? "is-on" : ""}`}
          onClick={onToggleDrawer}
          title={drawerOpen ? "Hide the Details & checks drawer" : "Show the Details & checks drawer"}
          aria-label="Toggle details drawer"
        >
          {drawerOpen ? "⇥" : "⇤"}
        </button>

        {exportOpen && (
          <div className="popover" onMouseLeave={() => setExportOpen(false)}>
            <strong className="popover-title">Export &amp; sessions</strong>
            <button
              className="btn btn-primary"
              onClick={() => {
                setExportOpen(false);
                onExportConfig();
              }}
            >
              Download SKASim config (.json)
            </button>
            <label className="btn" style={{ justifyContent: "center" }}>
              Load SKASim config (.json)…
              <input
                type="file"
                accept=".json"
                style={{ display: "none" }}
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) onImportConfigFile(f);
                  e.target.value = "";
                  setExportOpen(false);
                }}
              />
            </label>
            <button
              className="btn"
              onClick={() => {
                setExportOpen(false);
                onExportSummaryMd();
              }}
            >
              Observation summary (.md)
            </button>
            <button
              className="btn"
              onClick={() => {
                setExportOpen(false);
                onExportSummaryJson();
              }}
            >
              Observation summary (.json)
            </button>
            <hr style={{ width: "100%", border: 0, borderTop: "1px solid var(--border)" }} />
            <button
              className="btn"
              onClick={() => {
                setExportOpen(false);
                onExportSession();
              }}
            >
              Save planner session (.json)
            </button>
            <label className="btn" style={{ justifyContent: "center" }}>
              Load planner session…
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
            <strong className="popover-title">Provenance legend</strong>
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
            <strong className="popover-title">Shortcuts</strong>
            <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
              <code>1–5</code> switch tabs · <code>+</code>/<code>−</code>/<code>0</code> zoom sky ·{" "}
              <code>d</code> toggle Dirty/Restored · drag the splitter to resize the setup panel
            </div>
          </div>
        )}
      </div>
    </header>
  );
});
