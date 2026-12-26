import { memo, useEffect, useRef, useState } from "react";
import type { EstimateResponse } from "../api/client";
import { Icon, type IconName } from "./Icons";
import { ProvenanceBadge } from "./ProvenanceBadge";
import { ChecksList, checkCounts } from "./Results";

export interface HeaderTab<T extends string = string> {
  id: T;
  label: string;
  icon: IconName;
}

/** Do the results on screen belong to the plan? "failed": no, and there is nothing to show. */
export type SyncStatus = "ok" | "busy" | "failed";
const SYNC_LABEL: Record<SyncStatus, string> = { ok: "Up to date", busy: "Updating", failed: "Not updated" };
const SYNC_TITLE: Record<SyncStatus, string> = {
  ok: "Up to date",
  busy: "Updating estimates…",
  failed: "There are no results for the current plan",
};

interface Props {
  title: string;
  onTitleChange: (t: string) => void;
  tabs: HeaderTab[];
  activeTab: string;
  onTabChange: (id: string) => void;
  estimate: EstimateResponse | null;
  /** Why there is no estimate (shown when `estimate` is null). */
  missing: string;
  sync: SyncStatus;
  railOpen: boolean;
  onToggleRail: () => void;
  /** Checks chip with the rail open: scroll the rail to its checks. */
  onShowChecksInRail: () => void;
  onFocusField: (field: string | null) => void;
  theme: "light" | "dark";
  onToggleTheme: () => void;
  showProvText: boolean;
  onToggleProvText: () => void;
  onExportBundle: () => void;
  onExportConfig: () => void;
  onExportSummaryMd: () => void;
  onExportSummaryJson: () => void;
  onExportSession: () => void;
  onExportWsclean: () => void;
  /** Open a planner session or a SKASim config (detected from the file). */
  onOpenFile: (file: File) => void;
  onResetAll: () => void;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
}

type Pop = "export" | "help" | "checks" | null;

export const Header = memo(function Header({
  title,
  onTitleChange,
  tabs,
  activeTab,
  onTabChange,
  estimate,
  missing,
  sync,
  railOpen,
  onToggleRail,
  onShowChecksInRail,
  onFocusField,
  theme,
  onToggleTheme,
  showProvText,
  onToggleProvText,
  onExportBundle,
  onExportConfig,
  onExportSummaryMd,
  onExportSummaryJson,
  onExportSession,
  onExportWsclean,
  onOpenFile,
  onResetAll,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
}: Props) {
  const [pop, setPop] = useState<Pop>(null);
  const actionsRef = useRef<HTMLDivElement>(null);
  const toggle = (p: Exclude<Pop, null>) => setPop((cur) => (cur === p ? null : p));

  // Close popovers on outside click or Escape.
  useEffect(() => {
    if (!pop) return;
    const onDown = (e: PointerEvent) => {
      if (!actionsRef.current?.contains(e.target as Node)) setPop(null);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setPop(null);
    };
    window.addEventListener("pointerdown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("pointerdown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [pop]);

  // The checks popover belongs to the "rail closed" layout only.
  useEffect(() => {
    if (railOpen) setPop((p) => (p === "checks" ? null : p));
  }, [railOpen]);

  const checks = estimate?.checks ?? [];
  const n = checkCounts(checks);
  const chipTone = !estimate ? "none" : n.error > 0 ? "err" : n.warning > 0 ? "warn" : "ok";
  const chipText = !estimate
    ? sync === "failed" ? "Not checked" : "Checking…"
    : n.error > 0
      ? `${n.error} ${n.error === 1 ? "error" : "errors"}`
      : n.warning > 0
        ? `${n.warning} ${n.warning === 1 ? "warning" : "warnings"}`
        : "Checks OK";
  const chipExtra = n.error > 0 && n.warning > 0 ? `+${n.warning}` : null;

  const fileInput = (onFile: (f: File) => void) => (
    <input
      type="file"
      accept=".json"
      hidden
      onChange={(e) => {
        const f = e.target.files?.[0];
        if (f) onFile(f);
        e.target.value = "";
        setPop(null);
      }}
    />
  );
  const run = (fn: () => void) => () => {
    setPop(null);
    fn();
  };

  return (
    <header className="app-header">
      <div className="header-left">
        <div className="brand" title="skasim planner">
          <img
            src={theme === "dark" ? "/skasim-nav-dark.png" : "/skasim-nav.png"}
            alt="skasim"
            className="brand-logo"
            draggable={false}
          />
          <span className="brand-sub">planner</span>
        </div>

        <input
          className="title-input"
          value={title}
          onChange={(e) => onTitleChange(e.target.value)}
          aria-label="Observation plan title"
          title="Observation plan title (click to edit)"
        />
      </div>

      <nav className="tab-seg" role="tablist" aria-label="Workspace views">
        {tabs.map((t, i) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={activeTab === t.id}
            className={activeTab === t.id ? "active" : ""}
            onClick={() => onTabChange(t.id)}
            title={`${t.label} (${i + 1})`}
          >
            <Icon name={t.icon} size={18} />
            <span className="tab-label">{t.label}</span>
          </button>
        ))}
      </nav>

      <div className="header-actions" ref={actionsRef}>
        <span
          className={`sync-dot ${sync}`}
          role="status"
          aria-live="polite"
          title={SYNC_TITLE[sync]}
        >
          <i aria-hidden />
          <span className="sync-label">{SYNC_LABEL[sync]}</span>
        </span>

        <button
          className={`checks-chip tone-${chipTone} ${pop === "checks" ? "is-on" : ""}`}
          onClick={() => (railOpen ? onShowChecksInRail() : toggle("checks"))}
          title={railOpen ? "Show the checks in the results column" : "Show the checks"}
          aria-expanded={railOpen ? undefined : pop === "checks"}
        >
          <Icon name={chipTone === "err" ? "error" : chipTone === "warn" ? "alert" : chipTone === "ok" ? "check" : "info"} size={14} />
          {chipText}
          {chipExtra && <span className="chip-extra">{chipExtra}</span>}
        </button>

        <span className="header-divider" aria-hidden />

        <button
          className="btn btn-ghost btn-icon"
          onClick={onUndo}
          disabled={!canUndo}
          title="Undo last plan change (Ctrl+Z)"
          aria-label="Undo"
        >
          <Icon name="undo" />
        </button>

        <button
          className="btn btn-ghost btn-icon"
          onClick={onRedo}
          disabled={!canRedo}
          title="Redo plan change (Ctrl+Shift+Z)"
          aria-label="Redo"
        >
          <Icon name="redo" />
        </button>

        <button
          className="btn btn-ghost btn-icon btn-reset"
          onClick={onResetAll}
          title="Reset the entire plan, demo models, view, zoom and channel to the default worked example"
          aria-label="Reset plan"
        >
          <Icon name="reset" />
        </button>

        <button className={`btn btn-primary ${pop === "export" ? "is-on" : ""}`} onClick={() => toggle("export")} aria-expanded={pop === "export"}>
          <Icon name="download" size={15} />
          Export
          <Icon name="chev" size={13} />
        </button>

        <button
          className={`btn btn-ghost btn-icon ${pop === "help" ? "is-on" : ""}`}
          onClick={() => toggle("help")}
          title="Provenance legend & shortcuts"
          aria-label="Help"
        >
          <Icon name="help" />
        </button>

        <button className="btn btn-ghost btn-icon" onClick={onToggleTheme} title="Toggle light/dark theme" aria-label="Toggle theme">
          <Icon name={theme === "dark" ? "sun" : "moon"} />
        </button>

        <button
          className={`btn btn-ghost btn-icon ${railOpen ? "is-on" : ""}`}
          onClick={onToggleRail}
          title={railOpen ? "Hide the results column" : "Show the results column"}
          aria-label="Toggle results column"
          aria-pressed={railOpen}
        >
          <Icon name="panelRight" />
        </button>

        {pop === "checks" && (
          <div className="popover popover-checks">
            <strong className="popover-title">Checks</strong>
            <ChecksList
              checks={estimate?.checks ?? null}
              missing={missing}
              onFocusField={(f) => {
                if (f) setPop(null);
                onFocusField(f);
              }}
            />
          </div>
        )}

        {pop === "export" && (
          <div className="popover popover-menu popover-export">
            <strong className="popover-title">For SKASim</strong>
            <MenuItem icon="download" title="Run bundle (.zip)" note="Config and all sky-model files, ready to run" onClick={run(onExportBundle)} />
            <MenuItem icon="download" title="Config only (.json)" note="The SKASim input file" onClick={run(onExportConfig)} />
            <MenuItem
              icon="code"
              title="WSClean commands (.sh)"
              note="The WSClean call SKASim makes for each imaging pass"
              onClick={run(onExportWsclean)}
            />
            <strong className="popover-title">Report</strong>
            <MenuItem icon="download" title="Observation summary (.md)" note="The plan and its estimates, readable" onClick={run(onExportSummaryMd)} />
            <MenuItem icon="download" title="Observation summary (.json)" note="The same, machine-readable" onClick={run(onExportSummaryJson)} />
            <strong className="popover-title">Planner session</strong>
            <MenuItem
              icon="download"
              title="Save session (.json)"
              note="This planner's settings, to reopen here later. Not a SKASim input."
              onClick={run(onExportSession)}
            />
            <hr className="popover-sep" />
            <label className="menu-item menu-item-2">
              <Icon name="upload" size={15} />
              <span>
                <b>Open…</b>
                <small>A planner session or a SKASim config (.json)</small>
              </span>
              {fileInput(onOpenFile)}
            </label>
          </div>
        )}

        {pop === "help" && (
          <div className="popover">
            <strong className="popover-title">Provenance legend</strong>
            <div className="kv-row">
              <span>SKASim rule (exact)</span>
              <ProvenanceBadge provenance="skasim_rule" showText={showProvText} />
            </div>
            <div className="kv-row">
              <span>Planner estimate</span>
              <ProvenanceBadge provenance="estimate" showText={showProvText} />
            </div>
            <div className="kv-row">
              <span>Placeholder data</span>
              <ProvenanceBadge provenance="placeholder" showText={showProvText} />
            </div>
            <div className="kv-row">
              <span>Full simulation needed</span>
              <ProvenanceBadge provenance="full_sim_needed" showText={showProvText} />
            </div>
            <label className="check-label" style={{ marginTop: 4 }}>
              <input type="checkbox" checked={showProvText} onChange={onToggleProvText} />
              Show provenance as text labels
            </label>
            <hr className="popover-sep" />
            <strong className="popover-title">Shortcuts</strong>
            <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
              <code>1–5</code> switch tabs · <code>Ctrl+Z</code>/<code>Ctrl+Shift+Z</code> undo/redo ·{" "}
              <code>+</code>/<code>−</code>/<code>0</code> zoom sky ·{" "}
              <code>d</code> toggle Dirty/Restored · <code>r</code> results column · drag the splitter to resize the setup panel
            </div>
          </div>
        )}
      </div>
    </header>
  );
});

function MenuItem({ icon, title, note, onClick }: { icon: IconName; title: string; note: string; onClick: () => void }) {
  return (
    <button className="menu-item menu-item-2" onClick={onClick}>
      <Icon name={icon} size={15} />
      <span>
        <b>{title}</b>
        <small>{note}</small>
      </span>
    </button>
  );
}
