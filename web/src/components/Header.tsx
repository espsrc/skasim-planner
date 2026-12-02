import { useState } from "react";
import type { EstimateResponse } from "../api/client";
import { fmtAngleArcsec, fmtBytes, fmtDeg, fmtJy } from "../utils/format";
import { ProvenanceBadge } from "./ProvenanceBadge";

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
        <div className="kpi-item">
          <span className="kpi-label">
            Cont. rms{" "}
            {estimate && (
              <ProvenanceBadge
                provenance={estimate.kpis.continuum_rms_jy.provenance}
                formula={estimate.kpis.continuum_rms_jy.formula}
                showText={showProvText}
              />
            )}
          </span>
          <span className="kpi-val">
            {estimate ? fmtJy(estimate.kpis.continuum_rms_jy.value, "/b") : "—"}
          </span>
        </div>

        <div className="kpi-item">
          <span className="kpi-label">
            PSF ({estimate?.active_tag ?? "pass"}){" "}
            {estimate && (
              <ProvenanceBadge
                provenance={estimate.kpis.psf_maj_arcsec.provenance}
                formula={estimate.kpis.psf_maj_arcsec.formula}
                showText={showProvText}
              />
            )}
          </span>
          <span className="kpi-val">
            {estimate
              ? `${fmtAngleArcsec(estimate.kpis.psf_maj_arcsec.value)} × ${fmtAngleArcsec(estimate.kpis.psf_min_arcsec.value)}`
              : "—"}
          </span>
        </div>

        <div className="kpi-item">
          <span className="kpi-label">
            PB FWHM{" "}
            {estimate && (
              <ProvenanceBadge
                provenance={estimate.kpis.pb_fwhm_deg.provenance}
                formula={estimate.kpis.pb_fwhm_deg.formula}
                showText={showProvText}
              />
            )}
          </span>
          <span className="kpi-val">
            {estimate ? fmtDeg(estimate.kpis.pb_fwhm_deg.value) : "—"}
          </span>
        </div>

        <div className="kpi-item">
          <span className="kpi-label">
            LAS{" "}
            {estimate && (
              <ProvenanceBadge
                provenance={estimate.kpis.las_arcsec.provenance}
                formula={estimate.kpis.las_arcsec.formula}
                showText={showProvText}
              />
            )}
          </span>
          <span className="kpi-val">
            {estimate ? fmtAngleArcsec(estimate.kpis.las_arcsec.value) : "—"}
          </span>
        </div>

        <div className="kpi-item">
          <span className="kpi-label">
            MS size{" "}
            {estimate && (
              <ProvenanceBadge
                provenance={estimate.kpis.ms_size_bytes.provenance}
                formula={estimate.kpis.ms_size_bytes.formula}
                showText={showProvText}
              />
            )}
          </span>
          <span className="kpi-val">
            {estimate ? fmtBytes(estimate.kpis.ms_size_bytes.value) : "—"}
          </span>
        </div>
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
