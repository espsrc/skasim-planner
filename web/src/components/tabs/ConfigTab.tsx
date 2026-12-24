/* Config tab. Left: open a file (SKASim config or planner session), export the run bundle for
 * SKASim, other downloads, and how to run it. Right: the generated config in a small editor whose
 * edits can be applied back to the plan. */

import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import {
  api,
  type DiagnosticCheck,
  type EstimateResponse,
  type ExportFile,
  type PlannerState,
  type WscleanCommandsResponse,
  type WscleanPassCommand,
} from "../../api/client";
import { downloadTextFile } from "../../utils/canvasExport";
import { copyText } from "../../utils/clipboard";
import { fmtBytes } from "../../utils/format";
import { mergeEdits } from "../../utils/mergeConfig";
import { BufferedNumberInput, BufferedTextInput } from "../BufferedNumberInput";
import { Icon, type IconName } from "../Icons";
import { ProvenanceBadge } from "../ProvenanceBadge";
import { Switch } from "../Switch";

const CONFIG_FILENAME = "skasim-plan.json";
/** The run bundle unzips into this folder (the server's default bundle folder). */
const BUNDLE_FOLDER = "skasim-plan";
const UNZIP_COMMAND = `unzip ${BUNDLE_FOLDER}.zip`;
const CD_COMMAND = `cd ${BUNDLE_FOLDER}`;
const RUN_COMMAND = `skasim --config ${CONFIG_FILENAME}`;
const WSCLEAN_SCRIPT = "wsclean_commands.sh";
const WSCLEAN_RUN_COMMAND = `OUTPUT_DIR=/path/to/run sh ${WSCLEAN_SCRIPT}`;

interface Props {
  state: PlannerState;
  estimate: EstimateResponse | null;
  /** Planner request (config, flags, models, title) for /api/wsclean-commands; null: not ready. */
  wscleanRequest: Record<string, unknown> | null;
  /** Runs a request on the page's server session, restoring lost sky models if needed. */
  inSession: <T>(call: (sid: string | null, modelIds: string[]) => Promise<T>) => Promise<T>;
  modelIds: string[];
  allowLocalPaths: boolean;
  onChange: (updater: (prev: PlannerState) => PlannerState) => void;
  onImportConfig: (rawJson: string, filename?: string) => Promise<DiagnosticCheck[]>;
  onImportConfigPath: (path: string) => Promise<DiagnosticCheck[]>;
  onExportSummaryMd: () => void;
  onExportSummaryJson: () => void;
  onExportSession: () => void;
  /** Open a planner session or a SKASim config (told apart by content); throws on failure. */
  onOpenFile: (file: File) => Promise<{ kind: "session" | "config"; checks: DiagnosticCheck[] }>;
  /** Download the run bundle (.zip); throws on failure. */
  onDownloadBundle: (opts: { mergeCatalogues?: boolean; configText?: string }) => Promise<void>;
  /** Apply an edited config JSON to the plan (keeps sky models, flags and view); returns notes. */
  onApplyEdits: (rawJson: string) => Promise<DiagnosticCheck[]>;
  /** Unapplied edits of the config, kept by the page while other tabs are open. */
  draft: ConfigDraft | null;
  onDraftChange: (draft: ConfigDraft | null) => void;
}

export interface ConfigDraft {
  text: string;
  /** The generated config the edits started from. */
  base: string;
}

/* ------------------------------------------------------------------ */
/* JSON viewer                                                          */
/* ------------------------------------------------------------------ */

const JSON_TOKEN = /("(?:\\.|[^"\\])*")(\s*:)?|\b(true|false|null)\b|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g;

/** Light JSON syntax colouring, one element per line (line numbers come from CSS counters). */
function highlightJson(text: string, errorLine: number | null = null): ReactNode[] {
  return text.split("\n").map((line, li) => {
    const out: ReactNode[] = [];
    let last = 0;
    for (const m of line.matchAll(JSON_TOKEN)) {
      const at = m.index ?? 0;
      if (at > last) out.push(line.slice(last, at));
      if (m[1] !== undefined) {
        out.push(
          <span key={at} className={m[2] ? "tk-key" : "tk-str"}>
            {m[1]}
          </span>,
        );
        if (m[2]) out.push(m[2]);
      } else if (m[3] !== undefined) {
        out.push(<span key={at} className="tk-lit">{m[3]}</span>);
      } else {
        out.push(<span key={at} className="tk-num">{m[4]}</span>);
      }
      last = at + m[0].length;
    }
    if (last < line.length) out.push(line.slice(last));
    return (
      <span key={li} className={`code-line${errorLine === li + 1 ? " is-error" : ""}`}>
        {out.length ? out : " "}
      </span>
    );
  });
}

/** JSON syntax error with its (1-based) line, or null when the text parses. */
function jsonError(text: string): { message: string; line: number | null } | null {
  try {
    JSON.parse(text);
    return null;
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    const lc = message.match(/line (\d+) column \d+/);
    const pos = message.match(/position (\d+)/);
    const line = lc ? Number(lc[1]) : pos ? text.slice(0, Number(pos[1])).split("\n").length : null;
    // The line is shown separately: drop the engine's position suffix.
    const clean = message
      .replace(/^JSON\.parse: /, "")
      .replace(/\s*(in JSON )?at (position \d+|line \d+ column \d+).*$/, "");
    return { message: clean, line };
  }
}

/** `copied` is the key of the last copy for a moment; "!key" when the browser refused it. */
function useCopy(): [string | null, (key: string, text: string) => void] {
  const [copied, setCopied] = useState<string | null>(null);
  const copy = (key: string, text: string) => {
    void copyText(text).then((ok) => {
      const mark = ok ? key : `!${key}`;
      setCopied(mark);
      setTimeout(() => setCopied((c) => (c === mark ? null : c)), ok ? 1300 : 2500);
    });
  };
  return [copied, copy];
}

function copyIcon(copied: string | null, key: string): IconName {
  return copied === key ? "check" : copied === `!${key}` ? "error" : "copy";
}

function passSummary(p: WscleanPassCommand): string {
  const parts = [p.imager === "wsclean" ? "WSClean" : "OSKAR dirty", p.spectral_mode];
  if (p.pixels) parts.push(`${p.pixels} px`);
  if (p.cell_arcsec) parts.push(`cell ${p.cell_arcsec.toPrecision(3)}″`);
  return parts.join(" · ");
}

function CmdLine({ cmd, icon, onCopy }: { cmd: string; icon: IconName; onCopy: () => void }) {
  return (
    <div className="cmd-line">
      <span className="cmd-prompt" aria-hidden>
        $
      </span>
      <code className="mono">{cmd}</code>
      <button className="btn btn-ghost btn-icon btn-sm" onClick={onCopy} title="Copy the command" aria-label="Copy the command">
        <Icon name={icon} size={14} />
      </button>
    </div>
  );
}

function CardHead({ icon, title, aside }: { icon: IconName; title: string; aside?: ReactNode }) {
  return (
    <header className="cfg-head">
      <span className="section-icon" aria-hidden>
        <Icon name={icon} size={15} />
      </span>
      <h3>{title}</h3>
      {aside && <span className="cfg-head-aside">{aside}</span>}
    </header>
  );
}

/* ------------------------------------------------------------------ */
/* Tab                                                                  */
/* ------------------------------------------------------------------ */

export function ConfigTab({
  state,
  estimate,
  wscleanRequest,
  inSession,
  modelIds,
  allowLocalPaths,
  onChange,
  onImportConfig,
  onImportConfigPath,
  onExportSummaryMd,
  onExportSummaryJson,
  onExportSession,
  onOpenFile,
  onDownloadBundle,
  onApplyEdits,
  draft: savedDraft,
  onDraftChange,
}: Props) {
  const [exportedJson, setExportedJson] = useState("");
  const [files, setFiles] = useState<ExportFile[]>([]);
  const [externalFiles, setExternalFiles] = useState<string[]>([]);
  const [catalogueCount, setCatalogueCount] = useState(0);
  const [mergeCatalogues, setMergeCatalogues] = useState(true);
  const [exportErr, setExportErr] = useState<string | null>(null);
  const [importText, setImportText] = useState("");
  const [importPath, setImportPath] = useState("");
  const [importChecks, setImportChecks] = useState<DiagnosticCheck[]>([]);
  const [importErr, setImportErr] = useState<string | null>(null);
  const [imported, setImported] = useState<{ name: string; kind: "session" | "config" } | null>(null);
  const [bundling, setBundling] = useState(false);
  const [bundleErr, setBundleErr] = useState<string | null>(null);
  const [pasteOpen, setPasteOpen] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [copied, copy] = useCopy();
  // Editor: `draft` is the edited text (null: show the generated config).
  const draft = savedDraft?.text ?? null;
  const [applying, setApplying] = useState(false);
  const [applyResult, setApplyResult] = useState<{ ok: boolean; message: string; checks: DiagnosticCheck[] } | null>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    let active = true;
    setExportedJson("");
    setFiles([]);
    setExternalFiles([]);
    setExportErr(null);
    inSession((sid, ids) => api.exportConfig(state.config, state.extra_flags, sid, ids, mergeCatalogues, state.low_model))
      .then((res) => {
        if (!active) return;
        setExportedJson(res.json);
        setFiles(res.files ?? []);
        setExternalFiles(res.external_files ?? []);
        setCatalogueCount(res.component_catalogue_count ?? 0);
        setExportErr(null);
      })
      .catch((e) => {
        if (!active) return;
        setExportErr(e instanceof Error ? e.message : String(e));
      });
    return () => {
      active = false;
    };
  }, [state.config, state.extra_flags, inSession, modelIds, mergeCatalogues, state.low_model]);

  // WSClean commands (SKASim rule), refreshed with the plan.
  const [ws, setWs] = useState<WscleanCommandsResponse | null>(null);
  const [wsErr, setWsErr] = useState<string | null>(null);
  useEffect(() => {
    if (!wscleanRequest) return;
    let active = true;
    setWsErr(null);
    inSession((sid, ids) => api.wscleanCommands({ ...wscleanRequest, session_id: sid, model_ids: ids }))
      .then((res) => {
        if (active) setWs(res);
      })
      .catch((e) => {
        if (!active) return;
        setWs(null);
        setWsErr(e instanceof Error ? e.message : String(e));
      });
    return () => {
      active = false;
    };
  }, [wscleanRequest, inSession]);
  const wsCount = ws ? ws.passes.filter((p) => p.argv).length : 0;
  const downloadWsclean = () => ws && downloadTextFile(ws.script, ws.filename, "text/x-shellscript");

  const text = draft ?? exportedJson;
  const dirty = draft !== null && draft !== exportedJson;
  /** The plan was changed elsewhere (setup panel, sky models) after the editing began. */
  const planChanged = dirty && exportedJson !== "" && savedDraft?.base !== exportedJson;
  const parseError = useMemo(() => (dirty ? jsonError(draft) : null), [dirty, draft]);
  /** The current config is still being generated, so the edits cannot be merged into it yet. */
  const awaitingPlan = exportedJson === "" && !exportErr;
  const errorLine = parseError?.line ?? null;
  const highlighted = useMemo(() => (text ? highlightJson(text, errorLine) : null), [text, errorLine]);
  const lineCount = text ? text.split("\n").length : 0;
  const configBytes = useMemo(() => (text ? new Blob([text]).size : 0), [text]);
  const bundleCount = 1 + files.length;
  const bundleBytes = configBytes + files.reduce((n, f) => n + (f.bytes ?? 0), 0);
  /** The edited text is based on an earlier plan: exporting it would undo the later changes. */
  const outdatedDraft = () => {
    if (!planChanged) return false;
    setBundleErr("The plan has changed since you began editing the config. Apply or discard the edits first.");
    return true;
  };
  const downloadConfig = () => downloadTextFile(text, CONFIG_FILENAME, "application/json");
  const downloadBundle = async () => {
    if (outdatedDraft()) return;
    setBundling(true);
    setBundleErr(null);
    try {
      await onDownloadBundle({ mergeCatalogues, configText: dirty && !parseError ? (draft ?? undefined) : undefined });
    } catch (e) {
      setBundleErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBundling(false);
    }
  };

  const editText = (next: string) => {
    const base = savedDraft?.base ?? exportedJson;
    // Undone by hand: no longer a draft, so the editor follows the plan again.
    onDraftChange(next === base ? null : { text: next, base });
    setApplyResult(null);
  };
  const discardEdits = () => {
    onDraftChange(null);
    setBundleErr(null);
    setApplyResult(null);
  };
  const applyEdits = async () => {
    if (!dirty || parseError || applying || awaitingPlan || !savedDraft) return;
    const base = JSON.parse(savedDraft.base) as Record<string, unknown>;
    const edited = JSON.parse(savedDraft.text) as Record<string, unknown>;
    // Sky models live in the planner session (Target & sky models), not in this JSON.
    const modelsEdited = JSON.stringify(base.models ?? null) !== JSON.stringify(edited?.models ?? null);
    setApplying(true);
    try {
      // The plan may have changed since the editing began: only what was edited here is applied.
      const merged = exportedJson ? mergeEdits(base, edited, JSON.parse(exportedJson)) : edited;
      if (typeof merged === "object" && merged !== null) delete (merged as Record<string, unknown>).models;
      const checks = await onApplyEdits(JSON.stringify(merged));
      onDraftChange(null);
      setBundleErr(null);
      setApplyResult({
        ok: true,
        message: modelsEdited
          ? "Applied to the plan. Changes under \"models\" were not applied: edit sky models in Target & sky models."
          : "Applied to the plan.",
        checks,
      });
    } catch (e) {
      setApplyResult({ ok: false, message: e instanceof Error ? e.message : String(e), checks: [] });
    } finally {
      setApplying(false);
    }
  };
  const onEditorKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.ctrlKey || e.metaKey) && (e.key === "s" || e.key === "Enter")) {
      e.preventDefault();
      void applyEdits();
    } else if (e.key === "Tab" && !e.shiftKey) {
      // Indent with two spaces instead of leaving the editor.
      e.preventDefault();
      const el = e.currentTarget;
      const { selectionStart: s, selectionEnd: t, value } = el;
      editText(value.slice(0, s) + "  " + value.slice(t));
      requestAnimationFrame(() => inputRef.current?.setSelectionRange(s + 2, s + 2));
    } else if (e.key === "Escape" && dirty) {
      discardEdits();
    }
  };

  const runImport = async (
    load: () => Promise<{ kind: "session" | "config"; checks: DiagnosticCheck[] }>,
    name: string,
  ) => {
    setImportErr(null);
    setImportChecks([]);
    setImported(null);
    try {
      const res = await load();
      setImportChecks(res.checks);
      setImported({ name, kind: res.kind });
      return true;
    } catch (e) {
      setImportErr(e instanceof Error ? e.message : String(e));
      return false;
    }
  };
  const asConfig = (load: () => Promise<DiagnosticCheck[]>) => async () => ({
    kind: "config" as const,
    checks: await load(),
  });
  const openFile = async (f: File) => {
    await runImport(() => onOpenFile(f), f.name);
  };
  const importFromPath = async () => {
    const p = importPath.trim();
    if (!p) return;
    if (await runImport(asConfig(() => onImportConfigPath(p)), p)) setImportPath("");
  };
  const importPasted = async () => {
    if (await runImport(asConfig(() => onImportConfig(importText)), "pasted JSON")) setImportText("");
  };

  const fullSimItems = estimate?.full_sim_needed ?? [];

  return (
    <div className="config-tab">
      <div className="config-side">
        {/* 1. Open ------------------------------------------------------ */}
        <section className="cfg-card">
          <CardHead icon="upload" title="Open a file" />
          <div className="cfg-body">
            <label
              className={`dropzone ${dragOver ? "is-over" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                const f = e.dataTransfer.files?.[0];
                if (f) void openFile(f);
              }}
            >
              <Icon name="upload" size={18} />
              <span>
                Drop a <b>.json</b> file here or <u>browse</u>
              </span>
              <input
                type="file"
                accept=".json,application/json"
                className="file-input"
                aria-label="Open a SKASim config or planner session (.json)"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void openFile(f);
                  e.target.value = "";
                }}
              />
            </label>
            <dl className="cfg-kinds">
              <dt>SKASim config</dt>
              <dd>the simulator's input; sets up the plan</dd>
              <dt>Planner session</dt>
              <dd>saved from this planner; restores your work</dd>
            </dl>

            {allowLocalPaths && (
              <div className="cfg-path">
                <input
                  id="server-config-path"
                  className="mono"
                  value={importPath}
                  onChange={(e) => setImportPath(e.target.value)}
                  placeholder="/path/on/server/skasim_config.json"
                  aria-label="SKASim config path on the server"
                  title="Load a SKASim config from the server's disk; relative sky-model paths are loaded in place"
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      void importFromPath();
                    }
                  }}
                />
                <button type="button" className="btn btn-sm" disabled={!importPath.trim()} onClick={() => void importFromPath()}>
                  Load path
                </button>
              </div>
            )}

            <details className="cfg-details" open={pasteOpen} onToggle={(e) => setPasteOpen((e.target as HTMLDetailsElement).open)}>
              <summary>
                <Icon name="chev" size={13} /> Paste a SKASim config instead
              </summary>
              <textarea
                className="mono cfg-paste"
                rows={6}
                value={importText}
                onChange={(e) => setImportText(e.target.value)}
                placeholder='{ "telescope": "SKA-MID-AAstar", … }'
                aria-label="SKASim config JSON"
              />
              <button className="btn btn-sm btn-primary" disabled={!importText.trim()} onClick={() => void importPasted()}>
                Validate &amp; load
              </button>
            </details>

            {importErr && (
              <div className="cfg-result sev-error">
                <Icon name="error" size={15} />
                <span>{importErr}</span>
              </div>
            )}
            {imported && !importErr && (
              <div className="cfg-result sev-ok">
                <Icon name="check" size={15} />
                <span>
                  Loaded {imported.kind === "session" ? "planner session" : "SKASim config"} <b className="mono">{imported.name}</b>
                  {importChecks.length > 0 ? ` with ${importChecks.length} ${importChecks.length === 1 ? "note" : "notes"}` : ""}.
                </span>
              </div>
            )}
            {importChecks.length > 0 && (
              <ul className="cfg-import-checks">
                {importChecks.map((c, i) => (
                  <li key={i} className={`sev-${c.severity}`}>
                    <Icon name={c.severity === "error" ? "error" : c.severity === "warning" ? "alert" : "info"} size={14} />
                    <span>{c.message}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </section>

        {/* 2. Export for SKASim ----------------------------------------- */}
        <section className="cfg-card">
          <CardHead icon="download" title="Export for SKASim" />
          <div className="cfg-body">
            <div className="cfg-fields">
              <label className="field-inline">
                <span className="fi-label">Output dir</span>
                <BufferedTextInput
                  value={state.config.output_dir ?? "skasim_output"}
                  onCommit={(output_dir) => onChange((prev) => ({ ...prev, config: { ...prev.config, output_dir } }))}
                  aria-label="SKASim output directory"
                />
              </label>
              <label className="field-inline">
                <span className="fi-label">Random seed</span>
                <BufferedNumberInput
                  integer
                  min={0}
                  step={1}
                  value={state.config.seed ?? null}
                  placeholder="none (random)"
                  allowEmpty
                  onClear={() => onChange((prev) => ({ ...prev, config: { ...prev.config, seed: null } }))}
                  onCommit={(seed) => onChange((prev) => ({ ...prev, config: { ...prev.config, seed } }))}
                  aria-label="Random seed"
                />
              </label>
            </div>
            <div className="cfg-switches">
              <Switch
                on={state.config.uv_coverage ?? true}
                onChange={() =>
                  onChange((prev) => ({ ...prev, config: { ...prev.config, uv_coverage: !(prev.config.uv_coverage ?? true) } }))
                }
                label="Save uv-coverage plot"
              />
              <Switch
                on={mergeCatalogues}
                onChange={() => setMergeCatalogues((m) => !m)}
                label="Merge component catalogues"
                hint={catalogueCount > 1 ? `${catalogueCount} active` : undefined}
                title="SKASim accepts at most one component_sky_model per config; merging combines all enabled component catalogues into one file"
              />
            </div>

            <div className="cfg-files">
              <div className="cfg-subtitle">
                Run bundle
                <span>
                  {exportedJson
                    ? `${bundleCount} ${bundleCount === 1 ? "file" : "files"}${bundleBytes > 0 ? ` · ${fmtBytes(bundleBytes)}` : ""}`
                    : "…"}
                </span>
              </div>
              <ul className="file-list">
                <li className="file-row is-main">
                  <Icon name="folder" size={15} />
                  <span className="file-name mono">{BUNDLE_FOLDER}/</span>
                </li>
                <li className="file-row is-nested">
                  <Icon name="file" size={15} />
                  <span className="file-name mono">{CONFIG_FILENAME}</span>
                  <span className="file-meta">{dirty ? "edited · " : ""}{configBytes ? fmtBytes(configBytes) : "…"}</span>
                </li>
                {files.map((f) => (
                  <li
                    key={f.path}
                    className="file-row is-nested"
                    title={
                      f.source === "generated"
                        ? `${f.path}: component catalogue written by the planner (${(f.sources ?? 0).toLocaleString()} sources)`
                        : f.source === "sefd"
                          ? `${f.path}: noise table (SEFD per station)`
                          : `${f.path}: sky-model file from this session`
                    }
                  >
                    <Icon name="file" size={15} />
                    <span className="file-name mono">{f.path}</span>
                    <span className="file-meta">{f.bytes !== null ? fmtBytes(f.bytes) : ""}</span>
                  </li>
                ))}
                {externalFiles.map((f) => (
                  <li key={f} className="file-row is-ext" title="The config points to this file, but it is not copied into the bundle">
                    <Icon name="alert" size={15} />
                    <span className="file-name mono">{f}</span>
                    <span className="file-meta">not bundled</span>
                  </li>
                ))}
              </ul>
              {externalFiles.length > 0 && (
                <p className="cfg-note cfg-note-gap">
                  These files stay where they are: run SKASim on a machine that can read them.
                </p>
              )}
            </div>

            <div className="cfg-buttons">
              <button
                className="btn btn-primary"
                disabled={!exportedJson || !!parseError || bundling}
                onClick={() => void downloadBundle()}
                title="The config and every file it references, in one folder"
              >
                <Icon name="download" size={14} /> {bundling ? "Preparing…" : "Download run bundle (.zip)"}
              </button>
              <button
                className="btn"
                disabled={!text || !!parseError}
                onClick={() => {
                  if (!outdatedDraft()) downloadConfig();
                }}
                title="Only the config file; place the sky-model files next to it yourself"
              >
                Config only
              </button>
            </div>
            {bundleErr && (
              <div className="cfg-result sev-error">
                <Icon name="error" size={15} />
                <span>{bundleErr}</span>
              </div>
            )}
            {dirty && (
              <p className="cfg-note">
                {parseError ? "Fix the JSON in the editor to download." : "Downloads use the config as edited in the editor."}
              </p>
            )}
          </div>
        </section>

        {/* 3. Summary and session --------------------------------------- */}
        <section className="cfg-card">
          <CardHead icon="file" title="Summary & session" />
          <div className="cfg-body cfg-actions">
            <div className="cfg-action-pair">
              <Icon name="download" size={15} />
              <span>
                <b>Observation summary</b>
                <small>The plan and its estimates, as a report</small>
              </span>
              <button className="btn btn-sm" onClick={onExportSummaryMd} title="Readable report (Markdown)">
                .md
              </button>
              <button className="btn btn-sm" onClick={onExportSummaryJson} title="The same report, machine-readable">
                .json
              </button>
            </div>
            <button className="cfg-action" onClick={onExportSession}>
              <Icon name="download" size={15} />
              <span>
                <b>Save planner session</b> (.json)
                <small>
                  This planner's own save file, to reopen here with Open a file. Not a SKASim input, and it does not hold
                  the sky-model files.
                </small>
              </span>
            </button>
          </div>
        </section>

        {/* 4. Run ------------------------------------------------------- */}
        <section className="cfg-card">
          <CardHead icon="terminal" title="Run the full simulation" aside={<ProvenanceBadge provenance="full_sim_needed" showText />} />
          <div className="cfg-body">
            <ol className="cfg-steps">
              <li>
                <span>Unzip the run bundle</span>
                <CmdLine cmd={UNZIP_COMMAND} icon={copyIcon(copied, "unzip")} onCopy={() => copy("unzip", UNZIP_COMMAND)} />
              </li>
              <li>
                <span>Go into its folder</span>
                <CmdLine cmd={CD_COMMAND} icon={copyIcon(copied, "cd")} onCopy={() => copy("cd", CD_COMMAND)} />
              </li>
              <li>
                <span>Run SKASim</span>
                <CmdLine cmd={RUN_COMMAND} icon={copyIcon(copied, "cmd")} onCopy={() => copy("cmd", RUN_COMMAND)} />
              </li>
            </ol>
            <p className="cfg-note">
              Needs <code>skasim[sim]</code> (Karabo, OSKAR, WSClean) on the machine that runs it. Results go to{" "}
              <code>{state.config.output_dir ?? "skasim_output"}/</code>.
            </p>
            {fullSimItems.length > 0 && (
              <details className="cfg-details">
                <summary>
                  <Icon name="chev" size={13} /> What only the full run gives ({fullSimItems.length})
                </summary>
                <ul>
                  {fullSimItems.map((item, i) => (
                    <li key={i}>{item}</li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        </section>

        {/* 5. WSClean commands --------------------------------------- */}
        <section className="cfg-card" id="wsclean-commands">
          <CardHead icon="code" title="WSClean commands" aside={<ProvenanceBadge provenance="skasim_rule" showText />} />
          <div className="cfg-body">
            <p className="cfg-note">
              The WSClean call SKASim {ws?.skasim_version ?? ""} makes for each imaging pass, run inside{" "}
              <code title={ws?.placeholders["<output_dir>"]}>&lt;output_dir&gt;/&lt;tag&gt;/</code>.{" "}
              <code>&lt;output_dir&gt;</code> is the SKASim run directory, known only when SKASim runs.
            </p>
            {wsErr && (
              <div className="cfg-result sev-error">
                <Icon name="error" size={15} />
                <span>{wsErr}</span>
              </div>
            )}
            {ws ? (
              <ul className="ws-list">
                {ws.passes.map((p) => (
                  <li key={p.tag} className="ws-pass">
                    <div className="ws-pass-head">
                      <span className="ws-tag mono">{p.tag}</span>
                      <span className="ws-meta">{passSummary(p)}</span>
                      {p.command_lines && (
                        <button
                          className="btn btn-ghost btn-icon btn-sm"
                          onClick={() => copy(`ws:${p.tag}`, p.command_lines ?? "")}
                          title={copied === `!ws:${p.tag}` ? "The browser blocked the clipboard" : `Copy the ${p.tag} command`}
                          aria-label={`Copy the ${p.tag} command`}
                        >
                          <Icon name={copyIcon(copied, `ws:${p.tag}`)} size={14} />
                        </button>
                      )}
                    </div>
                    {p.command_lines ? (
                      <pre className="ws-cmd mono" tabIndex={0} aria-label={`WSClean command for ${p.tag}`}>
                        {p.command_lines}
                      </pre>
                    ) : (
                      <p className="cfg-note">{p.notes[0]}</p>
                    )}
                    {p.argv &&
                      p.notes.map((n, i) => (
                        <p key={i} className="cfg-note ws-note">
                          <Icon name="info" size={13} /> {n}
                        </p>
                      ))}
                  </li>
                ))}
              </ul>
            ) : (
              !wsErr && <p className="cfg-note">Generating…</p>
            )}
            <div className="cfg-buttons">
              <button
                className="btn"
                disabled={!wsCount}
                onClick={() => ws && copy("ws-all", ws.text)}
                title={copied === "!ws-all" ? "The browser blocked the clipboard" : "Copy every command, each under a comment naming its pass"}
              >
                <Icon name={copyIcon(copied, "ws-all")} size={14} /> {copied === "ws-all" ? "Copied" : "Copy all"}
              </button>
              <button className="btn" disabled={!ws} onClick={downloadWsclean} title="A shell script that runs every command on a SKASim run">
                <Icon name="download" size={14} /> {WSCLEAN_SCRIPT}
              </button>
            </div>
            <div className="ws-run">
              <span className="cfg-note">After SKASim has run, re-image its Measurement Set with</span>
              <CmdLine
                cmd={WSCLEAN_RUN_COMMAND}
                icon={copyIcon(copied, "ws-run")}
                onCopy={() => copy("ws-run", WSCLEAN_RUN_COMMAND)}
              />
            </div>
          </div>
        </section>
      </div>

      {/* Config editor ---------------------------------------------------- */}
      <section className="config-code" aria-label="SKASim configuration (editable)">
        <div className="code-head">
          <Icon name="code" size={15} />
          <span className="code-file mono">{CONFIG_FILENAME}</span>
          {dirty ? (
            <span className={`code-state ${parseError ? "is-error" : "is-dirty"}`}>{parseError ? "invalid JSON" : "edited"}</span>
          ) : (
            <span className="code-meta">
              {text ? `${lineCount} lines · ${fmtBytes(new Blob([text]).size)} · editable` : exportErr ? "" : "generating…"}
            </span>
          )}
          <span className="code-head-actions">
            <button className="btn btn-sm" disabled={!text} onClick={() => copy("json", text)}>
              <Icon name={copyIcon(copied, "json")} size={13} /> {copied === "json" ? "Copied" : "Copy"}
            </button>
            <button
              className="btn btn-sm"
              disabled={!text || !!parseError}
              onClick={downloadConfig}
              title={dirty ? "Download the edited text as shown" : undefined}
            >
              <Icon name="download" size={13} /> Download
            </button>
          </span>
        </div>

        {dirty && (
          <div className={`code-strip ${parseError ? "sev-error" : "sev-edit"}`} role="status">
            <Icon name={parseError ? "error" : "info"} size={15} />
            <span className="code-strip-msg">
              {parseError
                ? `${parseError.line != null ? `Line ${parseError.line}: ` : ""}${parseError.message}`
                : planChanged
                  ? "Edited, not yet applied. The plan has changed since you began: Apply keeps those changes and adds your edits; Discard shows the current config."
                  : "Edited, not yet applied. Apply updates the whole plan; sky models, station flags and the view are kept."}
            </span>
            <button className="btn btn-sm btn-ghost" onClick={discardEdits} title="Discard the edits (Esc)">
              Discard
            </button>
            <button
              className="btn btn-sm btn-primary"
              disabled={!!parseError || applying || awaitingPlan}
              onClick={() => void applyEdits()}
              title="Apply the edited config to the plan (Ctrl+S)"
            >
              {applying ? "Applying…" : "Apply to plan"}
            </button>
          </div>
        )}
        {!dirty && applyResult && (
          <div className={`code-strip ${applyResult.ok ? "sev-ok" : "sev-error"}`} role="status">
            <Icon name={applyResult.ok ? "check" : "error"} size={15} />
            <span className="code-strip-msg">
              {applyResult.message}
              {applyResult.checks.length > 0 && (
                <details className="code-strip-notes">
                  <summary>
                    {applyResult.checks.length} {applyResult.checks.length === 1 ? "note" : "notes"}
                  </summary>
                  <ul className="cfg-import-checks">
                    {applyResult.checks.map((c, i) => (
                      <li key={i} className={`sev-${c.severity}`}>
                        <Icon name={c.severity === "error" ? "error" : c.severity === "warning" ? "alert" : "info"} size={14} />
                        <span>{c.message}</span>
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </span>
            <button className="btn btn-sm btn-ghost btn-icon" onClick={() => setApplyResult(null)} aria-label="Dismiss">
              <Icon name="x" size={14} />
            </button>
          </div>
        )}

        {exportErr && draft === null ? (
          <div className="cfg-result sev-error code-error">
            <Icon name="error" size={15} />
            <span>{exportErr}</span>
          </div>
        ) : !text ? (
          <pre className="code-view mono">
            <span className="code-line code-pending">Generating…</span>
          </pre>
        ) : (
          <div className="code-scroll">
            <div className="code-edit">
              <pre className="code-view mono" aria-hidden>
                {highlighted}
              </pre>
              <textarea
                ref={inputRef}
                className="code-input mono"
                value={text}
                onChange={(e) => editText(e.target.value)}
                onKeyDown={onEditorKey}
                spellCheck={false}
                autoCapitalize="off"
                autoComplete="off"
                autoCorrect="off"
                wrap="off"
                aria-label="SKASim config JSON (editable; Ctrl+S applies, Esc discards)"
              />
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
