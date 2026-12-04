import { useEffect, useState } from "react";
import {
  api,
  type DiagnosticCheck,
  type EstimateResponse,
  type PlannerState,
} from "../../api/client";
import { downloadTextFile } from "../../utils/canvasExport";
import { BufferedNumberInput, BufferedTextInput } from "../BufferedNumberInput";
import { ProvenanceBadge } from "../ProvenanceBadge";

interface Props {
  state: PlannerState;
  estimate: EstimateResponse | null;
  sessionId: string | null;
  modelIds: string[];
  allowLocalPaths: boolean;
  onChange: (updater: (prev: PlannerState) => PlannerState) => void;
  onImportConfig: (rawJson: string, filename?: string) => Promise<DiagnosticCheck[]>;
  onImportConfigPath: (path: string) => Promise<DiagnosticCheck[]>;
  onExportSummaryMd: () => void;
  onExportSummaryJson: () => void;
  onExportSession: () => void;
}

export function ConfigTab({
  state,
  estimate,
  sessionId,
  modelIds,
  allowLocalPaths,
  onChange,
  onImportConfig,
  onImportConfigPath,
  onExportSummaryMd,
  onExportSummaryJson,
  onExportSession,
}: Props) {
  const [exportedJson, setExportedJson] = useState("");
  const [exportedCatalogues, setExportedCatalogues] = useState<Record<string, unknown[]>>({});
  const [catalogueCount, setCatalogueCount] = useState(0);
  const [mergeCatalogues, setMergeCatalogues] = useState(true);
  const [exportErr, setExportErr] = useState<string | null>(null);
  const [importText, setImportText] = useState("");
  const [importPath, setImportPath] = useState("");
  const [importChecks, setImportChecks] = useState<DiagnosticCheck[]>([]);
  const [importErr, setImportErr] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    let active = true;
    setExportedJson("");
    setExportedCatalogues({});
    setExportErr(null);
    api
      .exportConfig(state.config, state.extra_flags, sessionId, modelIds, mergeCatalogues)
      .then((res) => {
        if (!active) return;
        setExportedJson(res.json);
        setExportedCatalogues(res.catalogues ?? {});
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
  }, [state.config, state.extra_flags, sessionId, modelIds, mergeCatalogues]);

  const catalogueEntries = Object.entries(exportedCatalogues);

  const handleImport = async (raw: string, filename?: string) => {
    setImportErr(null);
    try {
      const checks = await onImportConfig(raw, filename);
      setImportChecks(checks);
    } catch (e) {
      setImportErr(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div className="plot-grid-2">
        {/* Generated SKASim JSON */}
        <div className="plot-card">
          <div className="plot-card-head">
            <span>Generated SKASim Configuration</span>
            <div style={{ display: "flex", gap: 6 }}>
              <button
                className="btn btn-sm"
                onClick={async () => {
                  await navigator.clipboard.writeText(exportedJson);
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1200);
                }}
                disabled={!exportedJson}
              >
                {copied ? "Copied!" : "Copy"}
              </button>
              <button
                className="btn btn-sm btn-primary"
                disabled={!exportedJson}
                onClick={() => downloadTextFile(exportedJson, "skasim-plan.json", "application/json")}
              >
                Download .json
              </button>
            </div>
          </div>

          <div className="field-row">
            <div className="field">
              <label>Output directory</label>
              <BufferedTextInput
                value={state.config.output_dir ?? "skasim_output"}
                onCommit={(output_dir) =>
                  onChange((prev) => ({
                    ...prev,
                    config: { ...prev.config, output_dir },
                  }))
                }
              />
            </div>
            <div className="field">
              <label>Random seed</label>
              <BufferedNumberInput
                integer
                min={0}
                step={1}
                value={state.config.seed ?? null}
                placeholder="optional"
                allowEmpty
                onClear={() => onChange((prev) => ({ ...prev, config: { ...prev.config, seed: null } }))}
                onCommit={(seed) => onChange((prev) => ({ ...prev, config: { ...prev.config, seed } }))}
              />
            </div>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: "8px 16px", alignItems: "center" }}>
            <label>
              <input
                type="checkbox"
                checked={state.config.uv_coverage ?? true}
                onChange={(e) => {
                  const uv_coverage = e.target.checked;
                  onChange((prev) => ({ ...prev, config: { ...prev.config, uv_coverage } }));
                }}
              />
              Save uv coverage plot
            </label>
            <label
              title="SKASim accepts at most one component_sky_model per config; merge combines all enabled component catalogues into models/combined_catalogue.json"
            >
              <input
                type="checkbox"
                checked={mergeCatalogues}
                onChange={(e) => setMergeCatalogues(e.target.checked)}
              />
              Merge component catalogues
              {catalogueCount > 1 ? ` (${catalogueCount} active)` : ""}
            </label>
          </div>

          {catalogueEntries.length > 0 && (
            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                gap: 6,
                alignItems: "center",
                fontSize: 11.5,
                color: "var(--ink-muted)",
              }}
            >
              {catalogueEntries.map(([catPath, rows]) => {
                const fname = catPath.split("/").pop() || "combined_catalogue.json";
                return (
                  <button
                    key={catPath}
                    type="button"
                    className="btn btn-sm"
                    onClick={() =>
                      downloadTextFile(
                        JSON.stringify(rows, null, 2),
                        fname,
                        "application/json",
                      )
                    }
                    title={`Download companion catalogue (${rows.length} sources) for ${catPath}`}
                  >
                    Download {fname} ({rows.length})
                  </button>
                );
              })}
              <span>
                Place at <code className="mono">{catalogueEntries[0][0]}</code> relative to the
                config.
              </span>
            </div>
          )}

          {exportErr ? (
            <div className="badge-err">{exportErr}</div>
          ) : (
            <pre className="json-box mono">{exportedJson || "Generating…"}</pre>
          )}
        </div>

        {/* Right column: Import + Standalone Reports + Full SKASim run */}
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="plot-card">
            <div className="plot-card-head">
              <span>Standalone Exports &amp; Sessions</span>
            </div>
            <div className="toolbar">
              <button className="btn btn-sm" onClick={onExportSummaryMd}>
                Markdown summary (.md)
              </button>
              <button className="btn btn-sm" onClick={onExportSummaryJson}>
                JSON summary (.json)
              </button>
              <button className="btn btn-sm" onClick={onExportSession}>
                Save session (.json)
              </button>
            </div>
          </div>

          <div className="plot-card">
            <div className="plot-card-head">
              <span>Load Existing SKASim Config</span>
              <label className="btn btn-sm">
                Upload .json
                <input
                  type="file"
                  accept=".json"
                  style={{ display: "none" }}
                  onChange={async (e) => {
                    const f = e.target.files?.[0];
                    if (!f) return;
                    const txt = await f.text();
                    setImportText(txt);
                    await handleImport(txt, f.name);
                    e.target.value = "";
                  }}
                />
              </label>
            </div>
            {allowLocalPaths && (
              <div className="field">
                <label htmlFor="server-config-path">
                  Load SKASim config from server disk
                  <span className="label-aside">also loads relative sky models in place</span>
                </label>
                <div className="inline-fields">
                  <input
                    id="server-config-path"
                    value={importPath}
                    onChange={(e) => setImportPath(e.target.value)}
                    placeholder="/path/to/skasim_config.json"
                    style={{ flex: 1 }}
                    onKeyDown={async (e) => {
                      if (e.key === "Enter" && importPath.trim()) {
                        e.preventDefault();
                        setImportErr(null);
                        try {
                          const checks = await onImportConfigPath(importPath.trim());
                          setImportChecks(checks);
                          setImportPath("");
                        } catch (err) {
                          setImportErr(err instanceof Error ? err.message : String(err));
                        }
                      }
                    }}
                  />
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    disabled={!importPath.trim()}
                    onClick={async () => {
                      setImportErr(null);
                      try {
                        const checks = await onImportConfigPath(importPath.trim());
                        setImportChecks(checks);
                        setImportPath("");
                      } catch (err) {
                        setImportErr(err instanceof Error ? err.message : String(err));
                      }
                    }}
                  >
                    Load path
                  </button>
                </div>
              </div>
            )}
            <textarea
              className="mono"
              rows={5}
              value={importText}
              onChange={(e) => setImportText(e.target.value)}
              placeholder="Paste SKASim JSON here and click Validate &amp; Load…"
              style={{
                width: "100%",
                border: "1px solid var(--border)",
                borderRadius: 4,
                padding: 6,
                background: "var(--bg)",
                color: "var(--ink)",
                fontSize: 11.5,
              }}
            />
            <div>
              <button
                className="btn btn-sm btn-primary"
                disabled={!importText.trim()}
                onClick={() => void handleImport(importText)}
              >
                Validate &amp; Load
              </button>
            </div>
            {importErr && <div className="badge-err">{importErr}</div>}
            {importChecks.length > 0 && (
              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                {importChecks.map((c, i) => (
                  <div key={i} style={{ fontSize: 11.5 }}>
                    <strong>[{c.severity.toUpperCase()}]</strong> {c.message}
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="plot-card">
            <div className="plot-card-head">
              <span>Full SKASim Run</span>
              <ProvenanceBadge provenance="full_sim_needed" showText />
            </div>
            <p style={{ margin: 0, fontSize: 12, color: "var(--ink-muted)" }}>
              Run the exported config on any machine with <code>skasim[sim]</code> (Karabo, OSKAR,
              WSClean):{" "}
              <code className="mono">skasim --config skasim-plan.json</code>
            </p>
            <ul style={{ margin: "4px 0 0 16px", padding: 0, fontSize: 11.5, color: "var(--ink-muted)" }}>
              {(estimate?.full_sim_needed ?? []).map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}
