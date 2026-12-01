import { useEffect, useState } from "react";
import type {
  EstimateResponse,
  ImagingPassConfig,
  PlannerState,
  PresetsResponse,
  StoredModelInfo,
  TelescopeInfo,
} from "../api/client";
import { fmtDuration, fmtFreq, fmtJy, modelColor } from "../utils/format";

interface Props {
  state: PlannerState;
  telescopes: TelescopeInfo[];
  presets: PresetsResponse | null;
  estimate: EstimateResponse | null;
  models: StoredModelInfo[];
  allowLocalPaths: boolean;
  focusedSection: string | null;
  onChange: (updater: (prev: PlannerState) => PlannerState) => void;
  onResolveTarget: (query: string) => Promise<void>;
  onSolveTime: (targetRmsJy: number, mode: "continuum" | "channel") => Promise<void>;
  onUploadFile: (file: File, attachToId?: string) => Promise<void>;
  onAttachLocalPath: (path: string) => Promise<void>;
  onLoadDemos: () => Promise<void>;
  onToggleModel: (modelId: string, enabled: boolean) => Promise<void>;
  onDeleteModel: (modelId: string) => Promise<void>;
  onOpenBuilder: (editModel?: StoredModelInfo) => void;
  onApplyQuickPreset: (kind: "mid_hi" | "mid_cont" | "low_full") => void;
}

export function SetupPanel({
  state,
  telescopes,
  presets,
  estimate,
  models,
  allowLocalPaths,
  focusedSection,
  onChange,
  onResolveTarget,
  onSolveTime,
  onUploadFile,
  onAttachLocalPath,
  onLoadDemos,
  onToggleModel,
  onDeleteModel,
  onOpenBuilder,
  onApplyQuickPreset,
}: Props) {
  const [open, setOpen] = useState<Record<string, boolean>>({
    telescope: true,
    spectral: true,
    target: true,
    models: true,
    imaging: true,
    noise: false,
  });
  const [specTab, setSpecTab] = useState<"continuum" | "zoom" | "line">("line");
  const [lineName, setLineName] = useState("HI 21 cm");
  const [targetInput, setTargetInput] = useState(state.config.center);
  const [targetMsg, setTargetMsg] = useState<string | null>(null);
  const [rmsInput, setRmsInput] = useState("5");
  const [rmsMode, setRmsMode] = useState<"continuum" | "channel">("continuum");
  const [dragOver, setDragOver] = useState(false);
  const [localPath, setLocalPath] = useState("");
  const [expandedModel, setExpandedModel] = useState<string | null>(null);

  // Keep target input box synced when state changes externally (config import, session load, presets).
  useEffect(() => {
    setTargetInput(state.config.center);
  }, [state.config.center]);

  const toggle = (k: string) => setOpen((o) => ({ ...o, [k]: !o[k] }));
  const currentTel = telescopes.find((t) => t.name === state.config.telescope);
  const instrument = currentTel?.instrument ?? "MID";
  const instArrays = telescopes.filter((t) => t.instrument === instrument);
  const obs = state.config.observation;
  const activePass =
    state.config.imaging.find((p) => p.tag === state.active_tag) ?? state.config.imaging[0];
  const activeCube = models.find((m) => m.enabled && m.kind === "spectral_cube" && m.freq_range_mhz);

  const restLineMhz = presets?.lines.find((l) => l.name === lineName)?.freq_mhz ?? 1420.405752;
  const redshift = Math.max(0, restLineMhz / Math.max(obs.frequency_mhz, 1e-3) - 1);

  const updatePass = (patch: Partial<ImagingPassConfig>) => {
    onChange((prev) => ({
      ...prev,
      config: {
        ...prev.config,
        imaging: prev.config.imaging.map((p) =>
          p.tag === prev.active_tag ? { ...p, ...patch } : p,
        ),
      },
    }));
  };

  const switchInstrument = (inst: "MID" | "LOW") => {
    const targetName = inst === "MID" ? "SKA-MID-AAstar" : "SKA-LOW-AAstar";
    const arr = telescopes.find((t) => t.name === targetName);
    onChange((prev) => ({
      ...prev,
      active_tag: prev.config.imaging[0]?.tag ?? "cont",
      config: {
        ...prev.config,
        telescope: targetName,
        telescope_version: arr?.telescope_version ?? null,
        observation:
          inst === "LOW"
            ? {
                ...prev.config.observation,
                frequency_mhz: 200,
                bandwidth_mhz: 300,
                n_channels: 64,
                channel_width_mhz: null,
              }
            : {
                ...prev.config.observation,
                frequency_mhz: 1393.24,
                bandwidth_mhz: 25,
                n_channels: null,
                channel_width_mhz: 0.05,
              },
        noise_injection: {
          enabled: true,
          sefd_file:
            inst === "LOW"
              ? "data/sefd/ska-low-aastar-200mhz-300mhzbw-sefd.json"
              : "data/sefd/ska-mid-aastar-band2-sefd.json",
          eta_c: 0.88,
        },
        imaging:
          inst === "LOW"
            ? [
                {
                  tag: "cont",
                  imager: "wsclean",
                  spectral_mode: "continuum",
                  fov_deg: 3.0,
                  pixels: 4096,
                  robust: 0.0,
                  clean_iterations: 10000,
                },
              ]
            : prev.config.imaging,
      },
    }));
  };

  const addPass = () => {
    const base = `pass${state.config.imaging.length + 1}`;
    const newPass: ImagingPassConfig = {
      tag: base,
      imager: "wsclean",
      spectral_mode: "continuum",
      fov_deg: instrument === "LOW" ? 2.0 : 0.5,
      pixels: 2048,
      robust: 0.0,
      clean_iterations: 5000,
    };
    onChange((prev) => ({
      ...prev,
      active_tag: base,
      extra_flags: { ...prev.extra_flags, [base]: "" },
      config: { ...prev.config, imaging: [...prev.config.imaging, newPass] },
    }));
  };

  const removePass = (tag: string) => {
    if (state.config.imaging.length <= 1) return;
    onChange((prev) => {
      const next = prev.config.imaging.filter((p) => p.tag !== tag);
      return {
        ...prev,
        active_tag: next[0].tag,
        config: { ...prev.config, imaging: next },
      };
    });
  };

  const handleTargetLookup = async () => {
    setTargetMsg("Resolving…");
    try {
      await onResolveTarget(targetInput);
      setTargetMsg(null);
    } catch (e) {
      setTargetMsg(e instanceof Error ? e.message : "Could not resolve");
    }
  };

  const noiseMode = state.config.noise_injection?.enabled
    ? "inject"
    : state.config.noise_rms_start != null
      ? "range"
      : state.config.rms
        ? "oskar"
        : "none";

  return (
    <aside className="setup-panel">
      {/* One-click starter presets for fast exploration */}
      <div className="chip-row" style={{ padding: "2px 2px 4px" }}>
        <span style={{ fontSize: 10.5, color: "var(--ink-muted)", alignSelf: "center" }}>
          Quick setups:
        </span>
        <button className="chip" onClick={() => onApplyQuickPreset("mid_hi")}>
          MID AA* HI
        </button>
        <button className="chip" onClick={() => onApplyQuickPreset("mid_cont")}>
          MID AA2 Cont
        </button>
        <button className="chip" onClick={() => onApplyQuickPreset("low_full")}>
          LOW AA* Full
        </button>
      </div>

      {/* 1. Telescope */}
      <section className={`card-section ${focusedSection === "telescope" ? "focused" : ""}`}>
        <button className="section-head" onClick={() => toggle("telescope")}>
          <span className="section-title">1. Telescope</span>
          <span className="section-summary">
            SKA-{instrument} {currentTel?.label} ({currentTel?.n_stations ?? "—"})
          </span>
        </button>
        {open.telescope && (
          <div className="section-body">
            <div className="seg" style={{ alignSelf: "flex-start" }}>
              <button
                className={instrument === "MID" ? "active" : ""}
                onClick={() => switchInstrument("MID")}
              >
                SKA-MID
              </button>
              <button
                className={instrument === "LOW" ? "active" : ""}
                onClick={() => switchInstrument("LOW")}
              >
                SKA-LOW
              </button>
            </div>
            <div className="field">
              <label>Array assembly</label>
              <select
                value={state.config.telescope}
                onChange={(e) => {
                  const arr = telescopes.find((t) => t.name === e.target.value);
                  onChange((prev) => ({
                    ...prev,
                    config: {
                      ...prev.config,
                      telescope: e.target.value,
                      telescope_version: arr?.telescope_version ?? null,
                    },
                  }));
                }}
              >
                {instArrays.map((a) => (
                  <option key={a.name} value={a.name}>
                    {a.label} — {a.n_stations} st · Bmax {(a.bmax_m / 1000).toFixed(1)} km
                  </option>
                ))}
              </select>
            </div>
          </div>
        )}
      </section>

      {/* 2. Spectral setup */}
      <section className={`card-section ${focusedSection === "observation" ? "focused" : ""}`}>
        <button className="section-head" onClick={() => toggle("spectral")}>
          <span className="section-title">2. Spectral setup</span>
          <span className="section-summary">
            {fmtFreq(obs.frequency_mhz)} · {estimate?.grid.bandwidth_mhz.toFixed(1) ?? "—"} MHz
          </span>
        </button>
        {open.spectral && (
          <div className="section-body">
            <div className="seg" style={{ alignSelf: "flex-start" }}>
              {(["continuum", "zoom", "line"] as const).map((m) => (
                <button key={m} className={specTab === m ? "active" : ""} onClick={() => setSpecTab(m)}>
                  {m[0].toUpperCase() + m.slice(1)}
                </button>
              ))}
            </div>

            {specTab === "continuum" && presets && (
              <div className="chip-row">
                {Object.entries(presets.continuum[instrument]).map(([id, b]) => (
                  <button
                    key={id}
                    className="chip"
                    onClick={() =>
                      onChange((prev) => ({
                        ...prev,
                        config: {
                          ...prev.config,
                          observation: {
                            ...prev.config.observation,
                            frequency_mhz: b.freq_mhz,
                            bandwidth_mhz: b.bandwidth_mhz,
                            n_channels: 64,
                            channel_width_mhz: null,
                          },
                        },
                      }))
                    }
                  >
                    {instrument === "MID" ? `B${id}` : id}
                  </button>
                ))}
              </div>
            )}

            {specTab === "zoom" && presets && (
              <div className="chip-row">
                {presets.zoom_widths_mhz.map((w) => (
                  <button
                    key={w}
                    className={`chip ${Math.abs((obs.bandwidth_mhz ?? 0) - w) < 1e-4 ? "active" : ""}`}
                    onClick={() =>
                      onChange((prev) => ({
                        ...prev,
                        config: {
                          ...prev.config,
                          observation: {
                            ...prev.config.observation,
                            bandwidth_mhz: w,
                            n_channels: null,
                            channel_width_mhz: prev.config.observation.channel_width_mhz ?? 0.05,
                          },
                        },
                      }))
                    }
                  >
                    {w} MHz
                  </button>
                ))}
              </div>
            )}

            {specTab === "line" && presets && (
              <>
              <div className="field-row">
                <div className="field">
                  <label>Spectral line</label>
                  <select
                    value={lineName}
                    onChange={(e) => {
                      const next = e.target.value;
                      setLineName(next);
                      const f = presets.lines.find((l) => l.name === next)?.freq_mhz ?? 1420.405752;
                      onChange((prev) => ({
                        ...prev,
                        config: {
                          ...prev.config,
                          observation: {
                            ...prev.config.observation,
                            frequency_mhz: Number((f / (1 + redshift)).toFixed(4)),
                          },
                        },
                      }));
                    }}
                  >
                    {presets.lines.map((l) => (
                      <option key={l.name} value={l.name}>
                        {l.name}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field">
                  <label>Redshift z</label>
                  <input
                    type="number"
                    step="0.005"
                    min="0"
                    value={Number(redshift.toFixed(4))}
                    onChange={(e) => {
                      const z = Math.max(0, Number(e.target.value));
                      onChange((prev) => ({
                        ...prev,
                        config: {
                          ...prev.config,
                          observation: {
                            ...prev.config.observation,
                            frequency_mhz: Number((restLineMhz / (1 + z)).toFixed(4)),
                          },
                        },
                      }));
                    }}
                  />
                </div>
              </div>
              {activeCube && activeCube.freq_range_mhz && (
                <button
                  className="btn btn-sm"
                  style={{ alignSelf: "flex-start" }}
                  onClick={() => {
                    const [lo, hi] = activeCube.freq_range_mhz!;
                    const center = (lo + hi) / 2;
                    const bw = Math.max(0.5, (hi - lo) * 1.15);
                    onChange((prev) => ({
                      ...prev,
                      config: {
                        ...prev.config,
                        observation: {
                          ...prev.config.observation,
                          frequency_mhz: Number(center.toFixed(4)),
                          bandwidth_mhz: Number(bw.toFixed(4)),
                          n_channels: null,
                          channel_width_mhz: prev.config.observation.channel_width_mhz ?? 0.05,
                        },
                      },
                    }));
                  }}
                >
                  Match cube ({activeCube.name})
                </button>
              )}
              </>
            )}

            <div className="field-row">
              <div className="field">
                <label>Centre freq (MHz)</label>
                <input
                  type="number"
                  step="1"
                  value={obs.frequency_mhz}
                  onChange={(e) =>
                    onChange((prev) => ({
                      ...prev,
                      config: {
                        ...prev.config,
                        observation: {
                          ...prev.config.observation,
                          frequency_mhz: Math.max(1, Number(e.target.value)),
                        },
                      },
                    }))
                  }
                />
              </div>
              <div className="field">
                <label>Bandwidth (MHz)</label>
                <input
                  type="number"
                  step="1"
                  value={obs.bandwidth_mhz ?? estimate?.grid.bandwidth_mhz ?? 25}
                  onChange={(e) =>
                    onChange((prev) => ({
                      ...prev,
                      config: {
                        ...prev.config,
                        observation: {
                          ...prev.config.observation,
                          bandwidth_mhz: Math.max(0.001, Number(e.target.value)),
                          n_channels:
                            prev.config.observation.channel_width_mhz != null
                              ? null
                              : (prev.config.observation.n_channels ?? 64),
                        },
                      },
                    }))
                  }
                />
              </div>
            </div>

            <div className="field-row">
              <div className="field">
                <label>Channels (derived if Δν set)</label>
                <input
                  type="number"
                  min="1"
                  step="1"
                  value={obs.n_channels ?? estimate?.grid.n_channels ?? 64}
                  onChange={(e) =>
                    onChange((prev) => ({
                      ...prev,
                      config: {
                        ...prev.config,
                        observation: {
                          ...prev.config.observation,
                          n_channels: Math.max(1, Math.round(Number(e.target.value))),
                          channel_width_mhz: null,
                        },
                      },
                    }))
                  }
                />
              </div>
              <div className="field">
                <label>Chan width (kHz)</label>
                <input
                  type="number"
                  step="1"
                  value={Number(
                    ((obs.channel_width_mhz ?? estimate?.grid.channel_width_mhz ?? 0.05) * 1000).toPrecision(5),
                  )}
                  onChange={(e) =>
                    onChange((prev) => ({
                      ...prev,
                      config: {
                        ...prev.config,
                        observation: {
                          ...prev.config.observation,
                          channel_width_mhz: Math.max(1e-5, Number(e.target.value) / 1000),
                          n_channels: null,
                        },
                      },
                    }))
                  }
                />
              </div>
            </div>
          </div>
        )}
      </section>

      {/* 3. Target & time */}
      <section className={`card-section ${focusedSection === "center" ? "focused" : ""}`}>
        <button className="section-head" onClick={() => toggle("target")}>
          <span className="section-title">3. Target &amp; time</span>
          <span className="section-summary">{fmtDuration(obs.observation_time_s)}</span>
        </button>
        {open.target && (
          <div className="section-body">
            <div className="field">
              <label>Target name or RA/Dec</label>
              <div style={{ display: "flex", gap: 4 }}>
                <input
                  value={targetInput}
                  onChange={(e) => setTargetInput(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleTargetLookup()}
                  placeholder="e.g. COSMOS, M87, 10h00m -30d00m"
                />
                <button className="btn btn-sm" onClick={handleTargetLookup}>
                  Go
                </button>
              </div>
              {targetMsg && <span style={{ fontSize: 11, color: "var(--amber)" }}>{targetMsg}</span>}
            </div>
            {presets && (
              <div className="field">
                <label>Offline target presets</label>
                <select
                  value=""
                  onChange={(e) => {
                    if (!e.target.value) return;
                    setTargetInput(e.target.value);
                    onChange((prev) => ({
                      ...prev,
                      config: { ...prev.config, center: e.target.value },
                    }));
                  }}
                >
                  <option value="">Choose a field…</option>
                  {presets.targets.map((t) => (
                    <option key={t.name} value={t.center}>
                      {t.name} ({t.center})
                    </option>
                  ))}
                </select>
              </div>
            )}

            <div className="field">
              <label>
                Integration time: <strong>{fmtDuration(obs.observation_time_s)}</strong> (
                {obs.observation_time_s} s)
              </label>
              <input
                type="range"
                min={Math.log10(60)}
                max={Math.log10(86400)}
                step={0.02}
                value={Math.log10(Math.max(60, Math.min(86400, obs.observation_time_s)))}
                onChange={(e) =>
                  onChange((prev) => ({
                    ...prev,
                    config: {
                      ...prev.config,
                      observation: {
                        ...prev.config.observation,
                        observation_time_s: Math.round(10 ** Number(e.target.value)),
                      },
                    },
                  }))
                }
              />
            </div>

            <div className="field">
              <label>Solve time from target rms (µJy/beam)</label>
              <div style={{ display: "flex", gap: 4 }}>
                <input
                  type="number"
                  step="0.5"
                  min="0.01"
                  value={rmsInput}
                  onChange={(e) => setRmsInput(e.target.value)}
                  style={{ width: 80 }}
                />
                <select
                  value={rmsMode}
                  onChange={(e) => setRmsMode(e.target.value as "continuum" | "channel")}
                  style={{ width: 95 }}
                >
                  <option value="continuum">Continuum</option>
                  <option value="channel">Channel</option>
                </select>
                <button
                  className="btn btn-sm"
                  onClick={() => onSolveTime(Math.max(1e-9, Number(rmsInput) * 1e-6), rmsMode)}
                >
                  Solve
                </button>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* 4. Sky models */}
      <section className={`card-section ${focusedSection === "models" ? "focused" : ""}`}>
        <button className="section-head" onClick={() => toggle("models")}>
          <span className="section-title">4. Sky models</span>
          <span className="section-summary">
            {models.filter((m) => m.enabled).length}/{models.length} active
          </span>
        </button>
        {open.models && (
          <div className="section-body">
            <div
              className={`dropzone ${dragOver ? "over" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                const files = Array.from(e.dataTransfer.files);
                files.forEach((f) => void onUploadFile(f));
              }}
            >
              <label style={{ cursor: "pointer", display: "block" }}>
                Drop FITS / JSON / CSV here or <u>browse</u>
                <input
                  type="file"
                  accept=".fits,.fit,.fts,.json,.csv,.txt"
                  multiple
                  style={{ display: "none" }}
                  onChange={(e) => {
                    Array.from(e.target.files ?? []).forEach((f) => void onUploadFile(f));
                    e.target.value = "";
                  }}
                />
              </label>
            </div>

            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              <button className="btn btn-sm btn-primary" onClick={() => onOpenBuilder()}>
                + Build sources
              </button>
              <button className="btn btn-sm" onClick={() => void onLoadDemos()}>
                Reset demos
              </button>
            </div>

            {allowLocalPaths && (
              <div style={{ display: "flex", gap: 4 }}>
                <input
                  value={localPath}
                  onChange={(e) => setLocalPath(e.target.value)}
                  placeholder="Local FITS/catalogue path…"
                  style={{
                    flex: 1,
                    border: "1px solid var(--border)",
                    borderRadius: 4,
                    padding: "3px 6px",
                    fontSize: 11.5,
                    background: "var(--bg)",
                    color: "var(--ink)",
                  }}
                />
                <button
                  className="btn btn-sm"
                  disabled={!localPath.trim()}
                  onClick={async () => {
                    await onAttachLocalPath(localPath.trim());
                    setLocalPath("");
                  }}
                >
                  Link
                </button>
              </div>
            )}

            {models.map((m) => {
              const det = estimate?.detectability.find((d) => d.name === m.name);
              const isExp = expandedModel === m.model_id;
              return (
                <div className="model-row" key={m.model_id}>
                  <div className="model-row-top">
                    <span className="color-swatch" style={{ background: modelColor(m.color_index) }} />
                    <input
                      type="checkbox"
                      checked={m.enabled}
                      onChange={(e) => void onToggleModel(m.model_id, e.target.checked)}
                    />
                    <button
                      style={{
                        border: "none",
                        background: "transparent",
                        color: "var(--ink)",
                        fontWeight: 600,
                        fontSize: 12,
                        textAlign: "left",
                        flex: 1,
                        cursor: "pointer",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                      onClick={() => setExpandedModel(isExp ? null : m.model_id)}
                    >
                      {m.name}
                    </button>
                    <span className="section-summary">{m.size_token}</span>
                    {m.inline_sources && (
                      <button
                        className="btn btn-sm"
                        onClick={() => onOpenBuilder(m)}
                        title="Edit sources"
                      >
                        ✎
                      </button>
                    )}
                    <button
                      className="btn btn-sm btn-danger"
                      onClick={() => void onDeleteModel(m.model_id)}
                      title="Remove model"
                    >
                      ✕
                    </button>
                  </div>
                  {isExp && (
                    <div style={{ fontSize: 11, color: "var(--ink-muted)", paddingLeft: 18 }}>
                      <div>
                        Type: <code>{m.kind}</code>
                        {m.has_alpha ? " (+ α map)" : ""}
                      </div>
                      {det && (
                        <div>
                          Apparent: {fmtJy(det.apparent_flux_jy)} · Peak:{" "}
                          {fmtJy(det.peak_jy_per_beam, "/b")}
                          {det.peak_snr != null ? ` (${det.peak_snr.toFixed(1)}σ)` : ""}
                          {det.above_5sigma != null ? ` · ${det.above_5sigma} ≥ 5σ` : ""}
                          {det.larger_than_las && (
                            <span className="badge-warn"> · Larger than LAS</span>
                          )}
                        </div>
                      )}
                      {m.kind === "static_stokes_maps" && (
                        <label className="btn btn-sm" style={{ marginTop: 4 }}>
                          Attach α FITS…
                          <input
                            type="file"
                            accept=".fits,.fit,.fts"
                            style={{ display: "none" }}
                            onChange={(e) => {
                              const f = e.target.files?.[0];
                              if (f) void onUploadFile(f, m.model_id);
                              e.target.value = "";
                            }}
                          />
                        </label>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* 5. Imaging passes */}
      <section className={`card-section ${focusedSection === "imaging" ? "focused" : ""}`}>
        <button className="section-head" onClick={() => toggle("imaging")}>
          <span className="section-title">5. Imaging passes</span>
          <span className="section-summary">
            {activePass?.tag} · R={activePass?.robust ?? 0}
          </span>
        </button>
        {open.imaging && activePass && (
          <div className="section-body">
            <div className="chip-row">
              {state.config.imaging.map((p) => (
                <button
                  key={p.tag}
                  className={`chip ${p.tag === state.active_tag ? "active" : ""}`}
                  onClick={() => onChange((prev) => ({ ...prev, active_tag: p.tag }))}
                >
                  {p.tag}
                </button>
              ))}
              <button className="chip" onClick={addPass}>
                + Add
              </button>
              {state.config.imaging.length > 1 && (
                <button className="chip btn-danger" onClick={() => removePass(activePass.tag)}>
                  − Remove
                </button>
              )}
            </div>

            <div className="field-row">
              <div className="field">
                <label>Imager</label>
                <select
                  value={activePass.imager}
                  onChange={(e) =>
                    updatePass({ imager: e.target.value as "wsclean" | "oskar-dirty" })
                  }
                >
                  <option value="wsclean">WSClean</option>
                  <option value="oskar-dirty">OSKAR dirty</option>
                </select>
              </div>
              <div className="field">
                <label>Spectral mode</label>
                <select
                  value={activePass.spectral_mode ?? "continuum"}
                  onChange={(e) =>
                    updatePass({ spectral_mode: e.target.value as "continuum" | "cube" })
                  }
                >
                  <option value="continuum">Continuum (MFS)</option>
                  <option value="cube">Spectral cube</option>
                </select>
              </div>
            </div>

            <div className="field-row-3">
              <div className="field">
                <label>FoV (°)</label>
                <input
                  type="number"
                  step="0.05"
                  min="0.005"
                  value={activePass.fov_deg ?? estimate?.geometry.effective_fov_deg ?? 0.5}
                  onChange={(e) =>
                    updatePass({ fov_deg: Math.max(0.001, Number(e.target.value)), cell_size_arcsec: null })
                  }
                />
              </div>
              <div className="field">
                <label>Pixels</label>
                <input
                  type="number"
                  step="256"
                  min="64"
                  max="16384"
                  value={activePass.pixels ?? estimate?.geometry.effective_pixels ?? 1024}
                  onChange={(e) =>
                    updatePass({
                      pixels: Math.max(64, Math.min(16384, Math.round(Number(e.target.value)))),
                      cell_size_arcsec: null,
                    })
                  }
                />
              </div>
              <div className="field">
                <label>Cell (″)</label>
                <input
                  type="number"
                  step="0.1"
                  value={Number(
                    (
                      activePass.cell_size_arcsec ??
                      estimate?.geometry.effective_cell_size_arcsec ??
                      1
                    ).toPrecision(3),
                  )}
                  onChange={(e) =>
                    updatePass({ cell_size_arcsec: Math.max(0.001, Number(e.target.value)), pixels: null })
                  }
                />
              </div>
            </div>

            <div className="field">
              <label>
                Briggs robust: <strong>{(activePass.robust ?? 0).toFixed(2)}</strong>
              </label>
              <input
                type="range"
                min={-2}
                max={2}
                step={0.1}
                disabled={activePass.imager === "oskar-dirty"}
                value={activePass.robust ?? 0}
                onChange={(e) => updatePass({ robust: Number(e.target.value) })}
              />
            </div>

            <div className="field">
              <label>Extra WSClean flags (e.g. -taper-gaussian 6asec)</label>
              <input
                className="mono"
                value={state.extra_flags[activePass.tag] ?? ""}
                disabled={activePass.imager === "oskar-dirty"}
                onChange={(e) =>
                  onChange((prev) => ({
                    ...prev,
                    extra_flags: { ...prev.extra_flags, [activePass.tag]: e.target.value },
                  }))
                }
                placeholder="-taper-gaussian 6asec -minuv-l 100"
              />
            </div>
          </div>
        )}
      </section>

      {/* 6. Noise & Engine */}
      <section className={`card-section ${focusedSection === "noise" ? "focused" : ""}`}>
        <button className="section-head" onClick={() => toggle("noise")}>
          <span className="section-title">6. Noise &amp; Engine</span>
          <span className="section-summary">
            {noiseMode} · {state.exact ? "Exact" : "Fast"}
          </span>
        </button>
        {open.noise && (
          <div className="section-body">
            <div className="field">
              <label>Thermal noise mode</label>
              <select
                value={noiseMode}
                onChange={(e) => {
                  const m = e.target.value;
                  onChange((prev) => ({
                    ...prev,
                    config: {
                      ...prev.config,
                      noise_injection: {
                        enabled: m === "inject",
                        sefd_file: prev.config.noise_injection?.sefd_file ?? null,
                        eta_c: prev.config.noise_injection?.eta_c ?? 0.88,
                      },
                      rms: m === "oskar",
                      noise_rms_start: m === "range" ? 0.5 : null,
                      noise_rms_end: m === "range" ? 0.5 : null,
                    },
                  }));
                }}
              >
                <option value="inject">SEFD injection (SKASim)</option>
                <option value="range">OSKAR visibility noise range</option>
                <option value="oskar">OSKAR telescope-model noise</option>
                <option value="none">Noiseless</option>
              </select>
            </div>

            {noiseMode === "inject" && (
              <div className="field">
                <label>Correlator efficiency η_c</label>
                <input
                  type="number"
                  step="0.02"
                  min="0.1"
                  max="1"
                  value={state.config.noise_injection?.eta_c ?? 0.88}
                  onChange={(e) =>
                    onChange((prev) => ({
                      ...prev,
                      config: {
                        ...prev.config,
                        noise_injection: {
                          enabled: true,
                          sefd_file: prev.config.noise_injection?.sefd_file ?? null,
                          eta_c: Math.max(0.1, Math.min(1, Number(e.target.value))),
                        },
                      },
                    }))
                  }
                />
              </div>
            )}

            {noiseMode === "range" && (
              <div className="field-row">
                <div className="field">
                  <label>Start σ (Jy)</label>
                  <input
                    type="number"
                    step="0.05"
                    value={state.config.noise_rms_start ?? 0.5}
                    onChange={(e) =>
                      onChange((prev) => ({
                        ...prev,
                        config: { ...prev.config, noise_rms_start: Number(e.target.value) },
                      }))
                    }
                  />
                </div>
                <div className="field">
                  <label>End σ (Jy)</label>
                  <input
                    type="number"
                    step="0.05"
                    value={state.config.noise_rms_end ?? 0.5}
                    onChange={(e) =>
                      onChange((prev) => ({
                        ...prev,
                        config: { ...prev.config, noise_rms_end: Number(e.target.value) },
                      }))
                    }
                  />
                </div>
              </div>
            )}

            <div className="field-row">
              <div className="field">
                <label>Gridding kernel</label>
                <select
                  value={state.gridding}
                  onChange={(e) =>
                    onChange((prev) => ({
                      ...prev,
                      gridding: e.target.value as "kaiser_bessel" | "nearest",
                    }))
                  }
                >
                  <option value="kaiser_bessel">Kaiser-Bessel (AA)</option>
                  <option value="nearest">Nearest-cell (v2.1)</option>
                </select>
              </div>
              <div className="field">
                <label>Dump sampling</label>
                <label style={{ display: "flex", alignItems: "center", gap: 5, marginTop: 4 }}>
                  <input
                    type="checkbox"
                    checked={state.exact}
                    onChange={(e) => onChange((prev) => ({ ...prev, exact: e.target.checked }))}
                  />
                  Exact (all dumps)
                </label>
              </div>
            </div>
          </div>
        )}
      </section>
    </aside>
  );
}
