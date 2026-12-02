import { useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type {
  EstimateResponse,
  ImagingPassConfig,
  PlannerState,
  PresetsResponse,
  ReceiverBand,
  SimConfigPayload,
  SolveMode,
  SolveOutcome,
  StoredModelInfo,
  TelescopeInfo,
} from "../api/client";
import { downloadTextFile } from "../utils/canvasExport";
import {
  isBundledSefd,
  receiverBand,
  sefdFileFor,
  spectralGrid,
  spectralPair,
  type SpectralPair,
} from "../utils/planner";
import { fmtAngleArcsec, fmtDeg, fmtDuration, fmtFreq, fmtJy, fmtRaDecShort, modelColor } from "../utils/format";
import { BufferedNumberInput, BufferedTextInput } from "./BufferedNumberInput";

export type SetupSection = "telescope" | "observation" | "time" | "models" | "imaging" | "noise";
type GeometryPair = "fov-pixels" | "fov-cell" | "pixels-cell";
type Observation = SimConfigPayload["observation"];
type TimeUnit = "s" | "min" | "h";

const DAY_S = 86400;
const MAX_TIME_S = 30 * DAY_S;
const DEFAULT_DUMP_S = 8;
const DUMP_PRESETS = [0.5, 1, 2, 4, 8, 16];
/** Below this many pixels across the PSF minor axis the image is under-sampled. */
const MIN_PX_PER_BEAM = 3;
const C_M_S = 299792458;
const ARCSEC_PER_RAD = 206264.80624709636;
const DEFAULT_OPEN: Record<SetupSection, boolean> = {
  telescope: true,
  observation: true,
  time: true,
  models: false,
  imaging: false,
  noise: false,
};
const TIME_UNIT_S: Record<TimeUnit, number> = { s: 1, min: 60, h: 3600 };
const PIXEL_CHOICES = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384];
const fmtSig = (digits: number) => (v: number) => String(Number(v.toPrecision(digits)));
const TIME_TICKS: Array<[number, string]> = [
  [600, "10 min"],
  [3600, "1 h"],
  [4 * 3600, "4 h"],
  [8 * 3600, "8 h"],
  [DAY_S, "24 h"],
  [7 * DAY_S, "7 d"],
  [30 * DAY_S, "30 d"],
];

type SolveStatus = { kind: "busy" | "ok" | "err"; text: string } | null;

interface Props {
  state: PlannerState;
  telescopes: TelescopeInfo[];
  presets: PresetsResponse | null;
  estimate: EstimateResponse | null;
  models: StoredModelInfo[];
  allowLocalPaths: boolean;
  focusRequest: { section: SetupSection; field: string } | null;
  bands: Record<"MID" | "LOW", ReceiverBand[]>;
  lineName: string;
  onLineNameChange: (name: string) => void;
  onReceiverChange: Props["onChange"];
  sessionId: string | null;
  demosOffTarget: boolean;
  onChange: (updater: (prev: PlannerState) => PlannerState) => void;
  onResolveTarget: (query: string) => Promise<void>;
  onSolveTime: (targetRmsJy: number, mode: SolveMode) => Promise<SolveOutcome>;
  onUploadFile: (file: File, attachToId?: string) => Promise<void>;
  onAttachLocalPath: (path: string) => Promise<void>;
  onLoadDemos: () => Promise<void>;
  onToggleModel: (modelId: string, enabled: boolean) => Promise<void>;
  onDeleteModel: (modelId: string) => Promise<void>;
  onOpenBuilder: (editModel?: StoredModelInfo) => void;
  onApplyQuickPreset: (kind: "mid_hi" | "mid_cont" | "low_full") => void;
  /** Stations used after user flags and receiver-band exclusions (null while loading). */
  activeStations?: number | null;
  /** Stations excluded because they lack the selected band's receiver. */
  bandExcludedCount?: number;
}

export function SetupPanel({
  state,
  telescopes,
  presets,
  estimate,
  models,
  allowLocalPaths,
  focusRequest,
  bands,
  lineName,
  onLineNameChange,
  onReceiverChange,
  sessionId,
  demosOffTarget,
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
  activeStations = null,
  bandExcludedCount = 0,
}: Props) {
  const [open, setOpen] = useState<Record<SetupSection, boolean>>(DEFAULT_OPEN);
  const [specTab, setSpecTab] = useState<"continuum" | "zoom" | "line">("line");
  const panelRef = useRef<HTMLElement>(null);
  const [sefdBusy, setSefdBusy] = useState(false);
  const [sefdError, setSefdError] = useState<string | null>(null);
  const [modelError, setModelError] = useState<string | null>(null);
  const [demosBusy, setDemosBusy] = useState(false);
  const focusedSection = focusRequest?.section;
  useEffect(() => {
    if (!focusRequest) return;
    setOpen((prev) => ({ ...prev, [focusRequest.section]: true }));
    const frame = requestAnimationFrame(() => {
      const section = panelRef.current?.querySelector<HTMLElement>(`[data-section="${focusRequest.section}"]`);
      section?.scrollIntoView({ block: "nearest" });
      if (!focusRequest.field.endsWith("start_time")) {
        const key = focusRequest.field.split(".").at(-1);
        const field = [...(section?.querySelectorAll<HTMLElement>("[data-field]") ?? [])]
          .find((element) => element.dataset.field === key);
        const input = field ?? section?.querySelector<HTMLElement>(".section-body input:not([type=hidden]), .section-body select");
        (input ?? section?.querySelector<HTMLElement>(".section-head"))?.focus({ preventScroll: true });
      }
    });
    return () => cancelAnimationFrame(frame);
  }, [focusRequest]);
  const [targetInput, setTargetInput] = useState(state.config.center ?? "");
  const [targetMsg, setTargetMsg] = useState<string | null>(null);
  const [rmsMicro, setRmsMicro] = useState(5);
  const rmsRef = useRef(5);
  const [rmsMode, setRmsMode] = useState<SolveMode>("auto");
  const [solveStatus, setSolveStatus] = useState<SolveStatus>(null);
  // The log slider grows (up to 30 d) to show solved durations beyond 24 h exactly.
  const [timeSliderMax, setTimeSliderMax] = useState(DAY_S);
  const [timeUnit, setTimeUnit] = useState<TimeUnit>("h");
  const [dragOver, setDragOver] = useState(false);
  const [localPath, setLocalPath] = useState("");
  const [expandedModel, setExpandedModel] = useState<string | null>(null);

  // Keep target input box synced when state changes externally (config import, session load, presets).
  useEffect(() => {
    setTargetInput(state.config.center ?? "");
  }, [state.config.center]);

  const toggle = (k: SetupSection) => setOpen((o) => ({ ...o, [k]: !o[k] }));
  const allOpen = Object.values(open).every(Boolean);
  const setAllOpen = (value: boolean) => setOpen((o) => {
    const next = { ...o };
    (Object.keys(next) as SetupSection[]).forEach((k) => { next[k] = value; });
    return next;
  });
  const currentTel = telescopes.find((t) => t.name === state.config.telescope);
  const instrument = currentTel?.instrument ?? "MID";
  const instArrays = telescopes.filter((t) => t.instrument === instrument);
  const obs = state.config.observation;
  const grid = spectralGrid(obs);
  const gridPair = spectralPair(obs);

  useEffect(() => {
    const t = obs.observation_time_s;
    if (t > timeSliderMax) setTimeSliderMax(Math.min(MAX_TIME_S, Math.max(t * 1.25, DAY_S)));
  }, [obs.observation_time_s, timeSliderMax]);

  const setObservationTime = (seconds: number) => onChange((prev) => ({
    ...prev,
    config: {
      ...prev.config,
      observation: {
        ...prev.config.observation,
        observation_time_s: Math.max(1, Math.min(MAX_TIME_S, Math.round(seconds))),
      },
    },
  }));

  const runSolve = async (override?: number) => {
    const rms = override ?? rmsRef.current;
    if (!Number.isFinite(rms) || rms <= 0) {
      setSolveStatus({ kind: "err", text: "Enter a positive target rms in µJy/beam." });
      return;
    }
    const modeLabel = rmsMode === "auto"
      ? `auto → ${estimate?.spectral_mode === "cube" ? "per-channel" : "continuum"}`
      : rmsMode === "channel" ? "per-channel" : "continuum";
    setSolveStatus({ kind: "busy", text: `Solving for ${fmtJy(rms * 1e-6, "/b")} (${modeLabel})…` });
    const res = await onSolveTime(rms * 1e-6, rmsMode);
    if (!res.ok) {
      setSolveStatus({ kind: "err", text: res.error });
      return;
    }
    // The backend solver caps at 30 d; reaching the cap means the target is impractical.
    const atCap = res.durationS >= MAX_TIME_S;
    setSolveStatus({
      kind: atCap ? "err" : "ok",
      text: `✓ ${atCap ? "≥ " : ""}${fmtDuration(res.durationS)} reaches ${fmtJy(res.targetRmsJy, "/b")} ` +
        `${res.mode === "channel" ? "per channel" : "continuum"} rms` +
        (atCap ? " · hit the 30 d solver limit — target rms is impractical with this setup" : ""),
    });
  };
  const setObservation = (patch: Partial<Observation>) => onReceiverChange((prev) => ({
    ...prev,
    config: { ...prev.config, observation: { ...prev.config.observation, ...patch } },
  }));
  const setGridPair = (pair: SpectralPair) => setObservation({
    bandwidth_mhz: pair === "n-width" ? null : grid.bandwidth,
    n_channels: pair === "bw-width" ? null : grid.channels,
    channel_width_mhz: pair === "bw-n" ? null : grid.channelWidth,
  });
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

  const geometry = estimate?.active_tag === activePass?.tag ? estimate?.geometry : undefined;
  const geometryPair: GeometryPair = activePass?.cell_size_arcsec != null
    ? activePass.fov_deg == null && activePass.pixels != null ? "pixels-cell" : "fov-cell"
    : "fov-pixels";
  const requiredPixels = activePass?.fov_deg != null && activePass.cell_size_arcsec != null
    ? activePass.fov_deg * 3600 / activePass.cell_size_arcsec : null;
  const roundedPixels = requiredPixels == null ? null : 2 ** Math.max(6, Math.ceil(Math.log2(requiredPixels)));
  const pixels = activePass?.pixels ?? (roundedPixels != null && roundedPixels <= 16384 ? roundedPixels : null)
    ?? geometry?.effective_pixels ?? 512;
  const fov = activePass?.fov_deg ?? (activePass?.cell_size_arcsec != null && activePass.pixels != null
    ? activePass.cell_size_arcsec * activePass.pixels / 3600 : geometry?.effective_fov_deg ?? 0.5);
  const cell = activePass?.cell_size_arcsec ?? fov * 3600 / pixels;
  const setGeometry = (pair: GeometryPair, values: { fov: number; pixels: number; cell: number }) => {
    updatePass({
      fov_deg: pair === "pixels-cell" ? undefined : values.fov,
      pixels: pair === "fov-cell" ? undefined : values.pixels,
      cell_size_arcsec: pair === "fov-pixels" ? undefined : values.cell,
    });
  };

  const suggestPass = () => {
    if (!estimate || !geometry) return;
    const cube = estimate.spectral_mode === "cube";
    const cell = estimate.kpis.psf_min_arcsec.value / (cube ? 3 : 4);
    if (!Number.isFinite(cell) || cell <= 0) return;
    const suggestedFov = cube
      ? (activeCube?.footprint_radius_deg ? 2.6 * activeCube.footprint_radius_deg : estimate.kpis.pb_fwhm_deg.value / 4)
      : Math.min(estimate.kpis.pb_fwhm_deg.value, geometry.diffraction_fov_deg * 0.98);
    const pixels = Math.min(16384, 2 ** Math.max(6, Math.ceil(Math.log2(suggestedFov * 3600 / cell))));
    setGeometry("fov-pixels", { fov: Math.min(suggestedFov, pixels * cell / 3600), pixels, cell });
  };

  // One-click geometry defaults (only meaningful when the estimate matches this pass).
  const pbForPass = geometry ? estimate?.kpis.pb_fwhm_deg.value ?? null : null;
  const psfMinForPass = geometry ? estimate?.kpis.psf_min_arcsec.value ?? null : null;
  const setFovToPb = () => {
    if (!(pbForPass && pbForPass > 0)) return;
    const fovPb = Number(pbForPass.toPrecision(6));
    setGeometry(geometryPair === "pixels-cell" ? "fov-pixels" : geometryPair, { fov: fovPb, pixels, cell });
  };
  const setDefaultCell = () => {
    if (!(psfMinForPass && psfMinForPass > 0)) return;
    const cellDefault = Number((psfMinForPass / 5).toPrecision(4));
    // FoV + Cell: SKASim derives the next power-of-two pixel count itself.
    setGeometry("fov-cell", { fov, pixels, cell: cellDefault });
  };

  // Beam sampling of the active pass. Prefer the measured PSF minor axis when the
  // estimate matches this pass, then the backend's px/beam, then the theoretical
  // λ / B_max — so the note reacts instantly to pixel/cell edits and pass switches.
  const theoreticalBeamArcsec = currentTel && currentTel.bmax_m > 0 && obs.frequency_mhz > 0
    ? (C_M_S / (obs.frequency_mhz * 1e6) / currentTel.bmax_m) * ARCSEC_PER_RAD
    : null;
  const beamFromPsf = psfMinForPass != null && psfMinForPass > 0;
  const refBeamArcsec = beamFromPsf
    ? psfMinForPass
    : geometry?.pixels_per_beam
      ? geometry.pixels_per_beam * geometry.effective_cell_size_arcsec
      : theoreticalBeamArcsec;
  const pxPerBeam = refBeamArcsec != null && refBeamArcsec > 0 && cell > 0 ? refBeamArcsec / cell : null;
  const underSampled = pxPerBeam != null && pxPerBeam < MIN_PX_PER_BEAM;
  const fixCellFromBeam = () => {
    if (!(refBeamArcsec && refBeamArcsec > 0)) return;
    setGeometry("fov-cell", { fov, pixels, cell: Number((refBeamArcsec / 5).toPrecision(4)) });
  };
  // Alternative fix keeping the FoV: the next power of two giving ~5 px/beam.
  const fixPixels = underSampled && geometryPair === "fov-pixels" && refBeamArcsec
    ? Math.min(16384, 2 ** Math.max(6, Math.ceil(Math.log2((fov * 3600 * 5) / refBeamArcsec))))
    : null;

  // Switching instrument retunes the receiver (LOW cannot observe at 1.4 GHz)
  // but NEVER touches the user's imaging passes, FoV, pixels or WSClean flags.
  // A non-intrusive hint in the Imaging section offers "Suggest FoV & pixels"
  // when the FoV looks badly matched to the new primary beam.
  const switchInstrument = (inst: "MID" | "LOW") => {
    if (inst === instrument) return;
    const targetName = inst === "MID" ? "SKA-MID-AAstar" : "SKA-LOW-AAstar";
    const arr = telescopes.find((t) => t.name === targetName);
    onReceiverChange((prev) => ({
      ...prev,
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
      },
    }));
  };

  // FoV sanity relative to the primary beam (only when the estimate matches this pass).
  const pbFwhmDeg = estimate?.kpis.pb_fwhm_deg.value ?? 0;
  const fovRatio = geometry && pbFwhmDeg > 0 ? fov / pbFwhmDeg : null;
  const fovMismatch = fovRatio != null && (fovRatio < 0.05 || fovRatio > 5) ? fovRatio : null;

  const addPass = () => {
    let index = state.config.imaging.length + 1;
    while (state.config.imaging.some((pass) => pass.tag === `pass${index}`)) index++;
    const base = `pass${index}`;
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
      const extra_flags = { ...prev.extra_flags };
      delete extra_flags[tag];
      return {
        ...prev,
        extra_flags,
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
  const sefdFile = state.config.noise_injection?.sefd_file ?? null;
  const noiseSummary = {
    inject: isBundledSefd(sefdFile) ? "SEFD (bundled)" : "SEFD (generated table)",
    range: "σ range",
    oskar: "OSKAR model",
    none: "Noiseless",
  }[noiseMode];

  const changeNoiseMode = (mode: string, file?: string) => {
    onChange((prev) => ({
      ...prev,
      config: {
        ...prev.config,
        noise_injection: {
          enabled: mode === "inject",
          sefd_file: file ?? prev.config.noise_injection?.sefd_file ?? null,
          eta_c: prev.config.noise_injection?.eta_c ?? 0.88,
        },
        rms: mode === "oskar",
        noise_rms_start: mode === "range" ? 0.5 : null,
        noise_rms_end: mode === "range" ? 0.5 : null,
      },
    }));
  };

  const generateSefd = async (enable = false) => {
    const telescope = state.config.telescope;
    const low_model = state.low_model;
    const frequency_mhz = obs.frequency_mhz;
    setSefdError(null);
    setSefdBusy(true);
    try {
      const res = await api.generateSefd({ telescope, frequency_mhz, bandwidth_mhz: grid.bandwidth, low_model });
      downloadTextFile(res.json, res.filename, "application/json");
      onChange((prev) => {
        if (prev.config.telescope !== telescope || prev.config.observation.frequency_mhz !== frequency_mhz ||
            spectralGrid(prev.config.observation).bandwidth !== grid.bandwidth || prev.low_model !== low_model) return prev;
        return {
          ...prev,
          config: {
            ...prev.config,
            noise_injection: {
              enabled: enable || !!prev.config.noise_injection?.enabled,
              sefd_file: res.filename,
              eta_c: prev.config.noise_injection?.eta_c ?? 0.88,
            },
            ...(enable ? { rms: false, noise_rms_start: null, noise_rms_end: null } : {}),
          },
        };
      });
    } catch (e) {
      setSefdError(e instanceof Error ? e.message : String(e));
    } finally {
      setSefdBusy(false);
    }
  };

  const refreshDemos = async () => {
    setModelError(null);
    setDemosBusy(true);
    try {
      await onLoadDemos();
    } catch (e) {
      setModelError(e instanceof Error ? e.message : String(e));
    } finally {
      setDemosBusy(false);
    }
  };

  const downloadCatalogue = async (model: StoredModelInfo) => {
    if (!sessionId) return;
    setModelError(null);
    try {
      const json = await api.downloadCatalogue(model.model_id, sessionId);
      const filename = model.name.replace(/\.[^.]+$/, "").replace(/[^a-zA-Z0-9._-]+/g, "-") || "catalogue";
      downloadTextFile(json, `${filename}.json`, "application/json");
    } catch (e) {
      setModelError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <aside className="setup-panel" ref={panelRef}>
      {/* One-click starter presets for fast exploration */}
      <div className="quick-setups">
        <div className="quick-setups-head">
          <span className="quick-setups-label">Quick setups</span>
          <button
            type="button"
            className="link-btn"
            onClick={() => setAllOpen(!allOpen)}
            title={allOpen ? "Collapse every section" : "Expand every section"}
          >
            {allOpen ? "Collapse all" : "Expand all"}
          </button>
        </div>
        <div className="chip-row">
          <button className="chip" onClick={() => onApplyQuickPreset("mid_hi")}>
            MID AA* HI
          </button>
          <button className="chip" onClick={() => onApplyQuickPreset("mid_cont")}>
            MID AA2 continuum
          </button>
          <button className="chip" onClick={() => onApplyQuickPreset("low_full")}>
            LOW AA* full band
          </button>
        </div>
      </div>

      {/* 1. Telescope */}
      <section data-section="telescope" className={`card-section ${open.telescope ? "is-open" : ""} ${focusedSection === "telescope" ? "focused" : ""}`}>
        <SectionHead
          num={1}
          title="Telescope"
          open={open.telescope}
          onToggle={() => toggle("telescope")}
          summary={`SKA-${instrument} ${currentTel?.label ?? ""} (${
            activeStations != null && currentTel && activeStations < currentTel.e.length
              ? `${activeStations}/${currentTel.e.length} active`
              : currentTel?.n_stations ?? "—"
          })`}
          summaryTitle={bandExcludedCount > 0
            ? `${bandExcludedCount} stations have no receiver in this band and are excluded automatically`
            : undefined}
        />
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
                data-field="telescope"
                onChange={(e) => {
                  const arr = telescopes.find((t) => t.name === e.target.value);
                  onReceiverChange((prev) => ({
                    ...prev,
                    config: {
                      ...prev.config,
                      telescope: arr?.name ?? prev.config.telescope,
                      telescope_version: arr?.telescope_version ?? null,
                    },
                  }));
                }}
              >
                {!currentTel && <option value={state.config.telescope}>{state.config.telescope}</option>}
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
      <section data-section="observation" className={`card-section ${open.observation ? "is-open" : ""} ${focusedSection === "observation" ? "focused" : ""}`}>
        <SectionHead
          num={2}
          title="Spectral setup"
          open={open.observation}
          onToggle={() => toggle("observation")}
          summary={`${fmtFreq(obs.frequency_mhz)} · ${Number(grid.bandwidth.toPrecision(4))} MHz · ${grid.channels} ch`}
        />
        {open.observation && (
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
                      onReceiverChange((prev) => ({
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
                      onReceiverChange((prev) => ({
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
                      onLineNameChange(next);
                      const f = presets.lines.find((l) => l.name === next)?.freq_mhz ?? 1420.405752;
                      onReceiverChange((prev) => ({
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
                  <BufferedNumberInput
                    min={0}
                    step={0.005}
                    value={Number(redshift.toFixed(4))}
                    aria-label="Redshift"
                    onCommit={(z) => {
                      onReceiverChange((prev) => ({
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
                    onReceiverChange((prev) => ({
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

            <label className="field">
              Centre frequency (MHz)
              <BufferedNumberInput
                min={1}
                step={1}
                value={obs.frequency_mhz}
                data-field="frequency_mhz"
                onCommit={(f) => setObservation({ frequency_mhz: f })}
              />
            </label>
            <label className="field">
              Spectral grid inputs
              <select value={gridPair} onChange={(e) => setGridPair(e.target.value as SpectralPair)}>
                <option value="bw-n">BW + N_ch</option>
                <option value="bw-width">BW + Δν</option>
                <option value="n-width">N_ch + Δν</option>
              </select>
            </label>
            <div className="field-row">
              {gridPair !== "n-width" && (
                <label className="field">
                  Bandwidth (MHz)
                  <BufferedNumberInput min={0.001} step={1} value={obs.bandwidth_mhz ?? grid.bandwidth}
                    data-field="bandwidth_mhz"
                    onCommit={(bw) => setObservation({
                      bandwidth_mhz: bw,
                      n_channels: gridPair === "bw-n" ? grid.channels : null,
                      channel_width_mhz: gridPair === "bw-width" ? grid.channelWidth : null,
                    })} />
                </label>
              )}
              {gridPair !== "bw-width" && (
                <label className="field">
                  Channels
                  <BufferedNumberInput integer min={1} max={1_000_000} step={1} value={grid.channels}
                    data-field="n_channels"
                    onCommit={(n) => setObservation({
                      n_channels: n,
                      bandwidth_mhz: gridPair === "bw-n" ? (obs.bandwidth_mhz ?? grid.bandwidth) : null,
                      channel_width_mhz: gridPair === "n-width" ? grid.channelWidth : null,
                    })} />
                </label>
              )}
              {gridPair !== "bw-n" && (
                <label className="field">
                  Channel width (kHz)
                  <BufferedNumberInput min={0.01} step={1} value={Number((grid.channelWidth * 1000).toPrecision(10))}
                    data-field="channel_width_mhz"
                    onCommit={(khz) => setObservation({
                      channel_width_mhz: khz / 1000,
                      bandwidth_mhz: gridPair === "bw-width" ? (obs.bandwidth_mhz ?? grid.bandwidth) : null,
                      n_channels: gridPair === "n-width" ? grid.channels : null,
                    })} />
                </label>
              )}
            </div>
            <output className="derived-value">
              {gridPair === "bw-n" && `Derived channel width ${(grid.channelWidth * 1000).toPrecision(5)} kHz`}
              {gridPair === "bw-width" && `Derived ${grid.channels} channels · effective BW ${Number(grid.bandwidth.toPrecision(6))} MHz`}
              {gridPair === "n-width" && `Derived bandwidth ${Number(grid.bandwidth.toPrecision(6))} MHz`}
            </output>
          </div>
        )}
      </section>

      {/* 3. Observation time */}
      <section data-section="time" className={`card-section ${open.time ? "is-open" : ""} ${focusedSection === "time" ? "focused" : ""}`}>
        <SectionHead
          num={3}
          title="Observation time"
          open={open.time}
          onToggle={() => toggle("time")}
          summary={`${fmtDuration(obs.observation_time_s)} · τ ${Number((state.dump_time_s ?? DEFAULT_DUMP_S).toPrecision(4))} s`}
        />
        {open.time && (
          <div className="section-body">
            <div className="field">
              <label>
                Total duration: <strong>{fmtDuration(obs.observation_time_s)}</strong>{" "}
                <span className="mono">({obs.observation_time_s.toLocaleString()} s)</span>
              </label>
              <div className="inline-fields">
                <BufferedNumberInput
                  min={timeUnit === "s" ? 1 : 1 / TIME_UNIT_S[timeUnit]}
                  max={MAX_TIME_S / TIME_UNIT_S[timeUnit]}
                  step={timeUnit === "s" ? 60 : timeUnit === "min" ? 5 : 0.5}
                  aria-label={`Observation duration in ${timeUnit}`}
                  data-field="observation_time_s"
                  value={obs.observation_time_s / TIME_UNIT_S[timeUnit]}
                  format={fmtSig(6)}
                  onCommit={(v) => {
                    setSolveStatus(null);
                    setObservationTime(v * TIME_UNIT_S[timeUnit]);
                  }}
                  style={{ width: 92 }}
                />
                <select
                  aria-label="Observation duration unit"
                  value={timeUnit}
                  onChange={(e) => setTimeUnit(e.target.value as TimeUnit)}
                  style={{ width: 62 }}
                >
                  <option value="s">s</option>
                  <option value="min">min</option>
                  <option value="h">h</option>
                </select>
              </div>
              {(() => {
                const lo = Math.log10(60);
                const hi = Math.log10(timeSliderMax);
                const pct = (s: number) => ((Math.log10(s) - lo) / (hi - lo)) * 100;
                return (
                  <>
                    <input
                      type="range"
                      min={lo}
                      max={hi}
                      step="any"
                      aria-label="Observation duration (log scale)"
                      value={Math.log10(Math.max(60, Math.min(timeSliderMax, obs.observation_time_s)))}
                      onChange={(e) => {
                        setSolveStatus(null);
                        setObservationTime(10 ** Number(e.target.value));
                      }}
                    />
                    <div className="slider-ticks" aria-hidden>
                      {TIME_TICKS.filter(([s]) => s <= timeSliderMax * 1.0001).map(([s, label]) => (
                        <span key={label} style={{ left: `calc(${pct(s)}% + ${(0.5 - pct(s) / 100) * 14}px)` }}>{label}</span>
                      ))}
                    </div>
                  </>
                );
              })()}
            </div>

            {(() => {
              const dumpS = state.dump_time_s ?? DEFAULT_DUMP_S;
              const pbTimePeak = estimate?.smearing?.primary_beam_half_power?.time_peak;
              const nDumps = estimate?.sampling.n_timesteps ?? Math.max(1, Math.floor(obs.observation_time_s / dumpS));
              const setDump = (v: number) =>
                onChange((prev) => ({ ...prev, dump_time_s: Math.max(0.05, Math.min(3600, v)) }));
              return (
                <div className="field">
                  <label>
                    Integration (dump) time τ{" "}
                    <span className="label-aside">controls time smearing</span>
                  </label>
                  <div className="inline-fields">
                    <BufferedNumberInput
                      min={0.05}
                      max={3600}
                      step={1}
                      value={dumpS}
                      format={fmtSig(5)}
                      data-field="dump_time_s"
                      aria-label="Correlator integration dump time in seconds"
                      onCommit={setDump}
                      style={{ width: 72 }}
                    />
                    <span className="unit-suffix">s</span>
                    <div className="chip-row" style={{ flex: 1 }}>
                      {DUMP_PRESETS.map((d) => (
                        <button
                          key={d}
                          type="button"
                          className={`chip chip-sm ${Math.abs(dumpS - d) < 1e-4 ? "active" : ""}`}
                          title={d === DEFAULT_DUMP_S ? "SKASim 0.5 pipeline default (~8 s dumps)" : `Set dump time to ${d} s`}
                          onClick={() => setDump(d)}
                        >
                          {`${d}s`}
                        </button>
                      ))}
                    </div>
                  </div>
                  <output className="derived-value">
                    {nDumps.toLocaleString()} dumps
                    {pbTimePeak != null && (
                      <>
                        {" · PB edge retention "}
                        <strong style={{ color: pbTimePeak < 0.95 ? "var(--amber)" : undefined }}>
                          {(pbTimePeak * 100).toFixed(1)}%
                        </strong>
                      </>
                    )}
                    {(dumpS < 7.5 || dumpS > 8.5) && " · SKASim 0.5 pipeline uses ~8 s dumps"}
                  </output>
                </div>
              );
            })()}

            <div className="field">
              <label>Solve duration from target rms (µJy/beam)</label>
              <div className="inline-fields">
                <BufferedNumberInput
                  min={1e-6}
                  step={0.5}
                  value={rmsMicro}
                  format={fmtSig(6)}
                  onCommit={(v) => {
                    rmsRef.current = v;
                    setRmsMicro(v);
                  }}
                  onKeyDown={(e) => {
                    if (e.key !== "Enter") return;
                    const v = Number(e.currentTarget.value.trim().replace(",", "."));
                    if (Number.isFinite(v) && v > 0) {
                      rmsRef.current = v;
                      void runSolve(v);
                    } else {
                      void runSolve(NaN);
                    }
                  }}
                  style={{ width: 72 }}
                  aria-label="Target rms in µJy per beam"
                />
                <select
                  value={rmsMode}
                  onChange={(e) => {
                    setRmsMode(e.target.value as SolveMode);
                    setSolveStatus(null);
                  }}
                  style={{ flex: 1 }}
                  title="Auto: per-channel rms for cube passes, continuum rms otherwise"
                >
                  <option value="auto">Auto ({estimate?.spectral_mode === "cube" ? "per channel" : "continuum"})</option>
                  <option value="continuum">Continuum</option>
                  <option value="channel">Per channel</option>
                </select>
                <button
                  className="btn btn-sm btn-primary"
                  disabled={solveStatus?.kind === "busy"}
                  onClick={() => void runSolve()}
                >
                  Solve
                </button>
              </div>
              {solveStatus && (
                <span className={`status-line ${solveStatus.kind}`} role={solveStatus.kind === "err" ? "alert" : "status"}>
                  {solveStatus.text}
                </span>
              )}
            </div>
          </div>
        )}
      </section>

      {/* 4. Target & sky models */}
      <section data-section="models" className={`card-section ${open.models ? "is-open" : ""} ${focusedSection === "models" ? "focused" : ""}`}>
        <SectionHead
          num={4}
          title="Target & sky models"
          open={open.models}
          onToggle={() => toggle("models")}
          summary={`${state.config.center?.trim() ||
            (estimate ? fmtRaDecShort(estimate.center_ra_deg, estimate.center_dec_deg) : "No target")} · ${
            models.filter((m) => m.enabled).length}/${models.length}`}
          summaryTitle={`${models.filter((m) => m.enabled).length} of ${models.length} sky models enabled`}
        />
        {open.models && (
          <div className="section-body">
            <div className="field">
              <label>Phase centre (name or RA/Dec)</label>
              <div className="inline-fields">
                <input
                  value={targetInput}
                  data-field="center"
                  onChange={(e) => setTargetInput(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleTargetLookup()}
                  placeholder="e.g. COSMOS, M87, 10h00m -30d00m"
                  style={{ flex: 1 }}
                />
                <button className="btn btn-sm" onClick={handleTargetLookup}>
                  Resolve
                </button>
              </div>
              {targetMsg && <span className="field-note warn">{targetMsg}</span>}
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

            <div className="section-divider" />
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
              <label className="dropzone-label">
                <span className="dropzone-icon" aria-hidden>⤒</span>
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

            <div className="button-row">
              <button className="btn btn-sm btn-primary" onClick={() => onOpenBuilder()}>
                + Build sources
              </button>
              <button className={`btn btn-sm ${demosOffTarget ? "btn-primary" : ""}`} disabled={demosBusy}
                onClick={() => void refreshDemos()}>
                {demosBusy ? "Loading demos…" : demosOffTarget ? "Re-centre demos on target" : "Reset demos"}
              </button>
            </div>

            {allowLocalPaths && (
              <div className="inline-fields">
                <input
                  value={localPath}
                  onChange={(e) => setLocalPath(e.target.value)}
                  placeholder="Local FITS/catalogue path…"
                  style={{ flex: 1 }}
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

            {modelError && <div role="alert" className="badge-err">{modelError}</div>}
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
                      className="model-name"
                      onClick={() => setExpandedModel(isExp ? null : m.model_id)}
                      aria-expanded={isExp}
                      title={m.name}
                    >
                      {m.name}
                    </button>
                    <span className="model-size">{m.size_token}</span>
                    {m.kind === "component_sky_model" && (
                      <button className="btn btn-sm btn-ghost" title="Download SKASim catalogue JSON"
                        disabled={!sessionId} onClick={() => void downloadCatalogue(m)}>
                        JSON
                      </button>
                    )}
                    {m.inline_sources && (
                      <button
                        className="btn btn-sm btn-ghost"
                        onClick={() => onOpenBuilder(m)}
                        title="Edit sources"
                      >
                        ✎
                      </button>
                    )}
                    <button
                      className="btn btn-sm btn-ghost btn-danger"
                      onClick={() => void onDeleteModel(m.model_id)}
                      title="Remove model"
                    >
                      ✕
                    </button>
                  </div>
                  {isExp && (
                    <div className="model-details">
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
      <section data-section="imaging" className={`card-section ${open.imaging ? "is-open" : ""} ${focusedSection === "imaging" ? "focused" : ""}`}>
        <SectionHead
          num={5}
          title="Imaging passes"
          open={open.imaging}
          onToggle={() => toggle("imaging")}
          summary={`${activePass?.tag ?? "—"} · ${Number(fov.toPrecision(3))}° · ${pixels} px`}
          warn={underSampled}
          summaryTitle={underSampled && pxPerBeam != null
            ? `PSF under-sampled: ${pxPerBeam.toFixed(1)} px/beam (aim for ≥ 3–5)`
            : `Robust ${(activePass?.robust ?? 0).toFixed(1)}${pxPerBeam != null ? ` · ${pxPerBeam.toFixed(1)} px/beam` : ""}`}
        />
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
              <button className="chip" onClick={suggestPass} disabled={!geometry} title="Suggest FoV and pixels for this pass from the PSF and primary beam">
                Suggest FoV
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
                  data-field="imager"
                  onChange={(e) => {
                    const imager = e.target.value as ImagingPassConfig["imager"];
                    updatePass({ imager, spectral_mode: imager === "oskar-dirty" && activePass.spectral_mode === "cube"
                      ? "auto" : (activePass.spectral_mode ?? "auto") });
                  }}
                >
                  <option value="wsclean">WSClean</option>
                  <option value="oskar-dirty">OSKAR dirty</option>
                </select>
              </div>
              <div className="field">
                <label>Spectral mode</label>
                <select
                  value={activePass.spectral_mode ?? "auto"}
                  onChange={(e) =>
                    updatePass({ spectral_mode: e.target.value as ImagingPassConfig["spectral_mode"] })
                  }
                >
                  <option value="continuum">Continuum (MFS)</option>
                  <option value="cube" disabled={activePass.imager === "oskar-dirty"}>Spectral cube</option>
                </select>
              </div>
            </div>

            <label className="field">
              Image geometry inputs
              <select value={geometryPair}
                onChange={(e) => setGeometry(e.target.value as GeometryPair, { fov, pixels, cell })}>
                <option value="fov-pixels">FoV + Pixels</option>
                <option value="fov-cell">FoV + Cell</option>
                <option value="pixels-cell">Pixels + Cell</option>
              </select>
            </label>
            <div className="field-row">
              {geometryPair !== "pixels-cell" && (
                <label className="field">
                  FoV (°)
                  <BufferedNumberInput min={0.001} max={180} step={0.1} value={fov} format={fmtSig(8)}
                    data-field="fov_deg"
                    onCommit={(v) => setGeometry(geometryPair, { fov: v, pixels, cell })} />
                </label>
              )}
              {geometryPair !== "fov-cell" && (
                <label className="field">
                  Pixels
                  <select
                    value={pixels}
                    data-field="pixels"
                    onChange={(e) => setGeometry(geometryPair, { fov, pixels: Number(e.target.value), cell })}
                  >
                    {!PIXEL_CHOICES.includes(pixels) && <option value={pixels}>{pixels} (custom)</option>}
                    {PIXEL_CHOICES.map((n) => (
                      <option key={n} value={n}>{n.toLocaleString()}</option>
                    ))}
                  </select>
                </label>
              )}
              {geometryPair !== "fov-pixels" && (
                <label className="field">
                  Cell (″)
                  <BufferedNumberInput min={0.0001} step={0.1} value={Number(cell.toPrecision(8))} format={fmtSig(8)}
                    data-field="cell_size_arcsec"
                    onCommit={(v) => setGeometry(geometryPair, { fov, pixels, cell: v })} />
                </label>
              )}
            </div>
            <div className="geometry-actions">
              <button
                className="btn btn-sm"
                disabled={!(pbForPass && pbForPass > 0)}
                onClick={setFovToPb}
                title={pbForPass
                  ? `Set the FoV to the primary-beam FWHM (${fmtDeg(pbForPass)} at ${fmtFreq(obs.frequency_mhz)})`
                  : "Waiting for the estimate of this pass"}
              >
                FoV = PB{pbForPass ? ` (${fmtDeg(pbForPass)})` : ""}
              </button>
              <button
                className="btn btn-sm"
                disabled={!(psfMinForPass && psfMinForPass > 0)}
                onClick={setDefaultCell}
                title={psfMinForPass
                  ? `Switch to FoV + Cell with cell = PSF minor axis / 5 = ${fmtAngleArcsec(psfMinForPass / 5)}; ` +
                    "SKASim derives the next power-of-two pixel count"
                  : "Waiting for the estimate of this pass"}
              >
                Cell = PSF/5{psfMinForPass ? ` (${fmtAngleArcsec(psfMinForPass / 5)})` : ""}
              </button>
            </div>
            <output className="derived-value">
              {geometryPair === "fov-pixels" && `Derived cell ${(fov * 3600 / pixels).toPrecision(4)}″`}
              {geometryPair === "fov-cell" && (roundedPixels != null && roundedPixels > 16384
                ? "Derived image exceeds 16384 pixels"
                : `Derived pixels ${pixels} (rounded up to a power of two) · effective FoV ${(pixels * cell / 3600).toPrecision(4)}°`)}
              {geometryPair === "pixels-cell" && `Derived FoV ${(pixels * cell / 3600).toPrecision(4)}°`}
              {pxPerBeam != null && !underSampled && ` · ${pxPerBeam.toFixed(1)} px/beam`}
            </output>
            {underSampled && pxPerBeam != null && refBeamArcsec != null && (
              <div className="inline-hint sampling-hint" role="note">
                <span>
                  <b>⚠ PSF under-sampled</b>{" "}
                  ({pxPerBeam.toFixed(1)} px/beam — cell {fmtAngleArcsec(cell)} vs {fmtAngleArcsec(refBeamArcsec)}{" "}
                  {beamFromPsf ? "beam" : "beam ≈ λ/B_max"}; aim for ≥ 3–5 px/beam)
                </span>
                <div className="hint-actions">
                  <button
                    className="btn btn-sm btn-primary"
                    onClick={fixCellFromBeam}
                    title={`Switch to FoV + Cell with cell = ${fmtAngleArcsec(refBeamArcsec / 5)}; SKASim derives the next power-of-two pixel count`}
                  >
                    Fix (Cell = PSF/5)
                  </button>
                  {fixPixels != null && fixPixels > pixels && (
                    <button
                      className="btn btn-sm"
                      onClick={() => setGeometry("fov-pixels", { fov, pixels: fixPixels, cell })}
                      title="Keep the FoV and raise the pixel count to the next power of two giving ~5 px/beam"
                    >
                      Pixels → {fixPixels.toLocaleString()}
                    </button>
                  )}
                </div>
              </div>
            )}
            {fovMismatch != null && (
              <div className="inline-hint" role="note">
                <span>
                  FoV {fmtDeg(fov)} is {fovMismatch < 1 ? `only ${(fovMismatch * 100).toPrecision(2)}%` : `${fovMismatch.toPrecision(2)}×`}{" "}
                  of the {currentTel?.label ?? ""} primary beam FWHM ({fmtDeg(pbFwhmDeg)}) at {fmtFreq(obs.frequency_mhz)}.
                  {fovMismatch < 1 ? " Most of the beam will be outside the image." : " Most of the image will lie far outside the beam."}
                </span>
                <div className="hint-actions">
                  <button className="btn btn-sm" onClick={suggestPass} title="Set FoV and pixel count from the PSF and primary beam">
                    Suggest FoV &amp; pixels
                  </button>
                </div>
              </div>
            )}
            <label className="field">
              CLEAN iterations
              <BufferedNumberInput integer min={0} max={100_000_000} step={1000} value={activePass.clean_iterations ?? 5000}
                disabled={activePass.imager === "oskar-dirty"}
                data-field="clean_iterations"
                onCommit={(n) => updatePass({ clean_iterations: n })} />
            </label>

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
                data-field="robust"
                onChange={(e) => updatePass({ robust: Number(e.target.value) })}
              />
            </div>

            <div className="field">
              <label>Extra WSClean flags (e.g. -taper-gaussian 6asec)</label>
              <BufferedTextInput
                className="mono"
                value={state.extra_flags[activePass.tag] ?? ""}
                disabled={activePass.imager === "oskar-dirty"}
                data-field="extra_flags"
                onCommit={(text) => {
                  const tag = activePass.tag;
                  onChange((prev) => ({
                    ...prev,
                    extra_flags: { ...prev.extra_flags, [tag]: text },
                  }));
                }}
                placeholder="-taper-gaussian 6asec -minuv-l 100"
                title="Applied on Enter or when leaving the field"
              />
            </div>
          </div>
        )}
      </section>

      {/* 6. Noise & Engine */}
      <section data-section="noise" className={`card-section ${open.noise ? "is-open" : ""} ${focusedSection === "noise" ? "focused" : ""}`}>
        <SectionHead
          num={6}
          title="Noise & engine"
          open={open.noise}
          onToggle={() => toggle("noise")}
          summary={`${noiseSummary} · ${state.exact ? "Exact" : "Fast"}`}
        />
        {open.noise && (
          <div className="section-body">
            <div className="field">
              <label>Thermal noise mode</label>
              <select
                value={noiseMode}
                disabled={sefdBusy}
                onChange={(e) => {
                  const mode = e.target.value;
                  const file = state.config.noise_injection?.sefd_file?.trim() ||
                    sefdFileFor(state.config.telescope, receiverBand(bands[instrument], obs.frequency_mhz));
                  changeNoiseMode(mode, file);
                }}
              >
                <option value="inject">SEFD injection (SKASim)</option>
                <option value="range">OSKAR visibility noise range</option>
                <option value="oskar">OSKAR telescope-model noise</option>
                <option value="none">Noiseless</option>
              </select>
            </div>

            {instrument === "LOW" && (
              <label className="field">
                LOW SEFD model
                <select value={state.low_model} onChange={(e) => {
                  const low_model = e.target.value as PlannerState["low_model"];
                  onReceiverChange((prev) => ({ ...prev, low_model }));
                }}>
                  <option value="braun2019_anchored">Braun 2019 (anchored)</option>
                  <option value="skasim_flat">SKASim flat 5283 Jy</option>
                  {state.low_model === "poc_v21" && <option value="poc_v21">PoC v2.1 (legacy)</option>}
                </select>
              </label>
            )}
            <label className="field">
              SEFD file
              <input className="mono" data-field="sefd_file" value={state.config.noise_injection?.sefd_file ?? ""}
                disabled={sefdBusy}
                placeholder="Path to station SEFD JSON"
                onChange={(e) => {
                  const sefd_file = e.target.value;
                  onChange((prev) => {
                    const noise = prev.config.noise_injection;
                    return {
                      ...prev,
                      config: {
                        ...prev.config,
                        noise_injection: { enabled: !!noise?.enabled && !!sefd_file.trim(), sefd_file: sefd_file || null, eta_c: noise?.eta_c ?? 0.88 },
                      },
                    };
                  });
                }} />
            </label>
            {sefdFile && !isBundledSefd(sefdFile) ? (
              <div className="inline-hint info">
                <span>
                  <b>{sefdFile}</b> is not bundled with SKASim. The planner already uses the SEFD model of{" "}
                  {currentTel?.label ?? state.config.telescope} at {fmtFreq(obs.frequency_mhz)} for sensitivity, preview
                  noise and <i>Solve time</i>; download the station table and place it next to your config before
                  running SKASim.
                </span>
                <div className="hint-actions">
                  <button className="btn btn-sm btn-primary" disabled={sefdBusy} onClick={() => void generateSefd()}>
                    {sefdBusy ? "Generating SEFD…" : "⤓ Generate & download SEFD JSON"}
                  </button>
                </div>
              </div>
            ) : (
              <button className="btn btn-sm" style={{ alignSelf: "flex-start" }} disabled={sefdBusy} onClick={() => void generateSefd()}>
                {sefdBusy ? "Generating SEFD…" : "⤓ Generate & download SEFD JSON"}
              </button>
            )}
            {sefdError && <div role="alert" className="badge-err">{sefdError}</div>}

            {noiseMode === "inject" && (
              <div className="field">
                <label>Correlator efficiency η_c</label>
                <BufferedNumberInput
                  step={0.02}
                  min={0.1}
                  max={1}
                  value={state.config.noise_injection?.eta_c ?? 0.88}
                  data-field="eta_c"
                  onCommit={(eta) =>
                    onChange((prev) => ({
                      ...prev,
                      config: {
                        ...prev.config,
                        noise_injection: {
                          enabled: true,
                          sefd_file: prev.config.noise_injection?.sefd_file ?? null,
                          eta_c: eta,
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
                  <BufferedNumberInput
                    step={0.05}
                    min={0}
                    value={state.config.noise_rms_start ?? 0.5}
                    data-field="noise_rms_start"
                    onCommit={(v) =>
                      onChange((prev) => ({
                        ...prev,
                        config: { ...prev.config, noise_rms_start: v },
                      }))
                    }
                  />
                </div>
                <div className="field">
                  <label>End σ (Jy)</label>
                  <BufferedNumberInput
                    step={0.05}
                    min={0}
                    value={state.config.noise_rms_end ?? 0.5}
                    data-field="noise_rms_end"
                    onCommit={(v) =>
                      onChange((prev) => ({
                        ...prev,
                        config: { ...prev.config, noise_rms_end: v },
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

interface SectionHeadProps {
  num: number;
  title: string;
  open: boolean;
  onToggle: () => void;
  summary: string;
  summaryTitle?: string;
  /** Amber dot in the summary pill (e.g. under-sampled PSF). */
  warn?: boolean;
}

/** Collapsible section header: numbered badge · title · summary pill · chevron. */
function SectionHead({ num, title, open, onToggle, summary, summaryTitle, warn = false }: SectionHeadProps) {
  return (
    <button type="button" className="section-head" onClick={onToggle} aria-expanded={open}>
      <span className="section-num" aria-hidden>{num}</span>
      <span className="section-title">{title}</span>
      <span className={`section-pill ${warn ? "warn" : ""}`} title={summaryTitle ?? summary}>
        {warn && <i className="warn-dot" aria-label="Warning" />}
        <span className="section-pill-text">{summary}</span>
      </span>
      <span className="section-chevron" aria-hidden>{open ? "▾" : "▸"}</span>
    </button>
  );
}
