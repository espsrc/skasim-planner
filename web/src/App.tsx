import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import {
  api,
  type EstimateResponse,
  type InlineSourceInput,
  type PlannerState,
  type PresetsResponse,
  type PreviewResult,
  type PreviewView,
  type ReceiverBand,
  type PsfResponse,
  type SolveMode,
  type SolveOutcome,
  type StoredModelInfo,
  type TelescopeInfo,
  type UvResponse,
} from "./api/client";
import { DetailsDrawer } from "./components/DetailsDrawer";
import { Header } from "./components/Header";
import { SetupPanel, type SetupSection } from "./components/SetupPanel";
import { SourceBuilderModal } from "./components/SourceBuilderModal";
import { ArrayPsfTab } from "./components/tabs/ArrayPsfTab";
import { BeamTrackTab } from "./components/tabs/BeamTrackTab";
import { ConfigTab } from "./components/tabs/ConfigTab";
import { DEFAULT_SKY_DISPLAY, SkyPreviewTab, type SkyDisplay } from "./components/tabs/SkyPreviewTab";
import { SpectrumTab } from "./components/tabs/SpectrumTab";
import { downloadTextFile } from "./utils/canvasExport";
import { editableConfig, generatedSefdName, spectralGrid, updateSefdForReceiver } from "./utils/planner";
import { skySeparationDeg } from "./utils/skyProjection";

type TabId = "sky" | "spectrum" | "array" | "beam" | "config";

const SETUP_MIN_W = 270;
const SETUP_MAX_W = 560;
const SETUP_DEFAULT_W = 350;
const SETUP_W_KEY = "skasim-planner.setupWidth";
const clampSetupWidth = (w: number) => Math.round(Math.min(SETUP_MAX_W, Math.max(SETUP_MIN_W, w)));
const DEMO_CENTER: [number, number] = [150, -30];

const TABS: Array<{ id: TabId; label: string }> = [
  { id: "sky", label: "Sky preview" },
  { id: "spectrum", label: "Spectrum" },
  { id: "array", label: "Array & PSF" },
  { id: "beam", label: "Beam & track" },
  { id: "config", label: "SKASim config" },
];

const checkSections: Partial<Record<string, SetupSection>> = {
  noise_injection: "noise", rms: "noise", noise_rms_start: "noise", noise_rms_end: "noise",
  telescope: "telescope", telescope_version: "telescope",
  observation: "observation", frequency_mhz: "observation", start_time: "observation",
  imaging: "imaging", models: "models", sky_file: "models", catalog: "models", fits_image: "models",
  center: "center",
};

export function App() {
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [drawerOpen, setDrawerOpen] = useState(() => window.innerWidth >= 1680);
  const [showProvText, setShowProvText] = useState(false);
  const [tab, setTab] = useState<TabId>("sky");
  const [focusedSection, setFocusedSection] = useState<{ section: SetupSection; field: string } | null>(null);
  const focusTimer = useRef<number | undefined>(undefined);

  const [allowLocalPaths, setAllowLocalPaths] = useState(false);
  const [telescopes, setTelescopes] = useState<TelescopeInfo[]>([]);
  const [bands, setBands] = useState<Record<"MID" | "LOW", ReceiverBand[]>>({
    MID: [],
    LOW: [],
  });
  const [presets, setPresets] = useState<PresetsResponse | null>(null);
  const [state, setState] = useState<PlannerState | null>(null);

  const [sessionId, setSessionId] = useState<string | null>(null);
  const [models, setModels] = useState<StoredModelInfo[]>([]);
  const [demoCenter, setDemoCenter] = useState<[number, number]>([150, -30]);
  const [builderTarget, setBuilderTarget] = useState<StoredModelInfo | null | "new">(null);

  const [estimate, setEstimate] = useState<EstimateResponse | null>(null);
  const [psf, setPsf] = useState<PsfResponse | null>(null);
  const [uv, setUv] = useState<UvResponse | null>(null);
  const [preview, setPreview] = useState<PreviewResult | null>(null);

  const [busyEstimate, setBusyEstimate] = useState(false);
  const [busyPreview, setBusyPreview] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  // Sky preview local view controls
  const [view, setView] = useState<PreviewView>("restored");
  const [channel, setChannel] = useState<number | null>(null);
  const [previewSize, setPreviewSize] = useState(256);
  const [zoom, setZoom] = useState(1.0);
  const [centerL, setCenterL] = useState(0.0);
  const [centerM, setCenterM] = useState(0.0);
  const [lineName, setLineName] = useState("HI 21 cm");
  const [noiseSeed, setNoiseSeed] = useState(1);
  const [skyDisplay, setSkyDisplay] = useState<SkyDisplay>(DEFAULT_SKY_DISPLAY);
  const [resetKey, setResetKey] = useState(0);

  // Resizable setup panel (persisted)
  const [setupWidth, setSetupWidth] = useState(() => {
    try {
      const saved = Number(window.localStorage.getItem(SETUP_W_KEY));
      return saved >= SETUP_MIN_W && saved <= SETUP_MAX_W ? saved : SETUP_DEFAULT_W;
    } catch {
      return SETUP_DEFAULT_W;
    }
  });
  const [resizing, setResizing] = useState(false);
  useEffect(() => {
    try {
      window.localStorage.setItem(SETUP_W_KEY, String(setupWidth));
    } catch {
      // storage unavailable (private mode): width just isn't persisted
    }
  }, [setupWidth]);

  const onResizerPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const el = e.currentTarget;
    el.setPointerCapture(e.pointerId);
    const startX = e.clientX;
    const startW = setupWidth;
    setResizing(true);
    const move = (ev: PointerEvent) => setSetupWidth(clampSetupWidth(startW + ev.clientX - startX));
    const up = (ev: PointerEvent) => {
      setResizing(false);
      if (el.hasPointerCapture(ev.pointerId)) el.releasePointerCapture(ev.pointerId);
      el.removeEventListener("pointermove", move);
      el.removeEventListener("pointerup", up);
      el.removeEventListener("pointercancel", up);
    };
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up);
    el.addEventListener("pointercancel", up);
  };

  const estAbort = useRef<AbortController | null>(null);
  const prevAbort = useRef<AbortController | null>(null);
  const auxAbort = useRef<AbortController | null>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  // Initial bootstrap: health, telescopes, presets, default state + 3 demo models
  useEffect(() => {
    let active = true;
    Promise.all([api.health(), api.telescopes(), api.presets()])
      .then(async ([health, tel, pre]) => {
        if (!active) return;
        setAllowLocalPaths(health.allow_local_paths);
        setTelescopes(tel.telescopes);
        setBands(tel.bands);
        setPresets(pre);
        setState(pre.default_state);
        const demoRes = await api.loadDemos(null, 150.0, -30.0);
        if (!active) return;
        setSessionId(demoRes.session_id);
        setModels(demoRes.models);
      })
      .catch((e) => {
        if (active) setErrorBanner(e instanceof Error ? e.message : String(e));
      });
    return () => {
      active = false;
    };
  }, []);

  // Keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)) return;
      if (e.key >= "1" && e.key <= "5") {
        setTab(TABS[Number(e.key) - 1].id);
      } else if (e.key === "+" || e.key === "=") {
        setZoom((z) => Math.min(32, z * 2));
      } else if (e.key === "-") {
        setZoom((z) => {
          const nz = Math.max(1, z / 2);
          if (nz <= 1.01) {
            setCenterL(0);
            setCenterM(0);
          }
          return nz;
        });
      } else if (e.key === "0") {
        setZoom(1);
        setCenterL(0);
        setCenterM(0);
      } else if (e.key.toLowerCase() === "d") {
        setView((v) => (v === "dirty" ? "restored" : "dirty"));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const enabledModelIds = useMemo(
    () => models.filter((m) => m.enabled).map((m) => m.model_id),
    [models],
  );

  const nChannels = state ? spectralGrid(state.config.observation).channels : 1;
  const activeChannel = channel == null ? null : Math.min(channel, nChannels - 1);
  const baseRequest = useMemo(() => {
    if (!state) return null;
    return {
      config: state.config,
      active_tag: state.active_tag,
      track_mode: "centred",
      low_model: state.low_model,
      gridding: state.gridding,
      exact: state.exact,
      min_el_deg: state.min_el_deg,
      legacy_half_channel_offset: state.legacy_half_channel_offset,
      channel: activeChannel,
      session_id: sessionId,
      model_ids: enabledModelIds,
      extra_flags: state.extra_flags,
      title: state.title,
    };
  }, [state, activeChannel, sessionId, enabledModelIds]);

  useEffect(() => {
    if (channel !== activeChannel) setChannel(activeChannel);
  }, [channel, activeChannel]);

  // Reset sky pan/zoom when switching telescope or active imaging pass
  useEffect(() => {
    setZoom(1.0);
    setCenterL(0.0);
    setCenterM(0.0);
  }, [state?.config.telescope, state?.config.center, state?.active_tag]);

  // Debounced /api/estimate on state or model changes
  useEffect(() => {
    if (!baseRequest) return;
    const timer = window.setTimeout(() => {
      estAbort.current?.abort();
      const ctrl = new AbortController();
      estAbort.current = ctrl;
      setBusyEstimate(true);
      api
        .estimate(baseRequest, ctrl.signal)
        .then((res) => {
          setEstimate(res);
          setErrorBanner(null);
        })
        .catch((e) => {
          if (e instanceof DOMException && e.name === "AbortError") return;
          setErrorBanner(e instanceof Error ? e.message : String(e));
        })
        .finally(() => {
          if (estAbort.current === ctrl) setBusyEstimate(false);
        });
    }, 160);
    return () => window.clearTimeout(timer);
  }, [baseRequest]);

  // Debounced /api/preview when Sky Preview tab is active (or on initial boot)
  useEffect(() => {
    if (!baseRequest || tab !== "sky") return;
    const timer = window.setTimeout(() => {
      prevAbort.current?.abort();
      const ctrl = new AbortController();
      prevAbort.current = ctrl;
      setBusyPreview(true);
      api
        .preview(
          {
            ...baseRequest,
            view,
            size: previewSize,
            zoom,
            center_l_deg: centerL,
            center_m_deg: centerM,
            seed: noiseSeed,
          },
          ctrl.signal,
        )
        .then((res) => {
          setPreview(res);
        })
        .catch((e) => {
          if (e instanceof DOMException && e.name === "AbortError") return;
          setErrorBanner(e instanceof Error ? e.message : String(e));
        })
        .finally(() => {
          if (prevAbort.current === ctrl) setBusyPreview(false);
        });
    }, 180);
    return () => window.clearTimeout(timer);
  }, [baseRequest, tab, view, previewSize, zoom, centerL, centerM, noiseSeed]);

  // Fetch /api/psf and /api/uv lazily when Array & PSF tab is active
  useEffect(() => {
    if (!baseRequest || tab !== "array") return;
    const timer = window.setTimeout(() => {
      auxAbort.current?.abort();
      const ctrl = new AbortController();
      auxAbort.current = ctrl;
      Promise.all([api.psf(baseRequest, ctrl.signal), api.uv(baseRequest, ctrl.signal)])
        .then(([pRes, uRes]) => {
          setPsf(pRes);
          setUv(uRes);
        })
        .catch((e) => {
          if (e instanceof DOMException && e.name === "AbortError") return;
          setErrorBanner(e instanceof Error ? e.message : String(e));
        });
    }, 180);
    return () => window.clearTimeout(timer);
  }, [baseRequest, tab]);

  const updateState = useCallback((updater: (prev: PlannerState) => PlannerState) => {
    setState((prev) => (prev ? updater(prev) : prev));
  }, []);

  const updateReceiver = useCallback((updater: (prev: PlannerState) => PlannerState) => {
    updateState((prev) => updateSefdForReceiver(prev, updater(prev), bands));
  }, [updateState, bands]);

  const currentTel = useMemo(
    () => (state ? telescopes.find((t) => t.name === state.config.telescope) ?? null : null),
    [state, telescopes],
  );

  const handleResolveTarget = async (query: string) => {
    const res = await api.resolveName(query, true);
    if (!res.resolved || !res.formatted) {
      throw new Error(`Could not resolve target "${query}"`);
    }
    updateState((prev) => ({
      ...prev,
      config: { ...prev.config, center: res.formatted! },
    }));
  };

  const handleSolveTime = async (targetRmsJy: number, mode: SolveMode): Promise<SolveOutcome> => {
    if (!baseRequest) return { ok: false, error: "The planner is still loading." };
    try {
      const res = await api.solveTime({ ...baseRequest, target_rms_jy: targetRmsJy, mode });
      if (!(res.duration_s > 0) || !Number.isFinite(res.duration_s)) {
        return { ok: false, error: "The backend returned an invalid duration." };
      }
      // Keep the exact solved duration (no clamping); the slider extends to show it.
      updateState((prev) => ({
        ...prev,
        config: {
          ...prev.config,
          observation: { ...prev.config.observation, observation_time_s: res.duration_s },
        },
      }));
      const effective = res.mode ?? (mode === "channel" ? "channel" : "continuum");
      return { ok: true, durationS: res.duration_s, mode: effective, targetRmsJy };
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      return {
        ok: false,
        error: /known positive noise/i.test(msg)
          ? "Cannot solve: the current setup is noiseless. Enable SEFD noise in “6. Noise & Engine”."
          : `Solve failed: ${msg}`,
      };
    }
  };

  const resetSkyView = useCallback(() => {
    setZoom(1);
    setCenterL(0);
    setCenterM(0);
    setSkyDisplay((d) => ({ ...d, scaleMode: "auto", gain: 1, lock: null }));
  }, []);

  const handleResetAll = async () => {
    if (!presets) return;
    if (!window.confirm(
      "Reset the whole plan to the default worked example?\n\n" +
      "This restores telescope, spectral setup, target, imaging passes, noise, demo sky models " +
      "(uploaded models are removed), view, zoom and channel.",
    )) return;
    estAbort.current?.abort();
    prevAbort.current?.abort();
    auxAbort.current?.abort();
    setState(presets.default_state);
    setLineName("HI 21 cm");
    setView("restored");
    setChannel(null);
    setPreviewSize(256);
    setZoom(1);
    setCenterL(0);
    setCenterM(0);
    setNoiseSeed(1);
    setSkyDisplay(DEFAULT_SKY_DISPLAY);
    setTab("sky");
    setBuilderTarget(null);
    setErrorBanner(null);
    setResetKey((k) => k + 1);
    try {
      const res = await api.loadDemos(null, ...DEMO_CENTER);
      setSessionId(res.session_id);
      setModels(res.models);
      setDemoCenter(DEMO_CENTER);
    } catch (e) {
      setErrorBanner(e instanceof Error ? e.message : String(e));
    }
  };

  const handleUploadFile = async (file: File, attachToId?: string) => {
    try {
      const res = await api.uploadModel(file, {
        sessionId,
        attachToModelId: attachToId,
        centerRaDeg: estimate?.center_ra_deg,
        centerDecDeg: estimate?.center_dec_deg,
      });
      setSessionId(res.session_id);
      setModels((prev) => {
        const idx = prev.findIndex((m) => m.model_id === res.model.model_id);
        if (idx >= 0) return prev.map((m, i) => (i === idx ? res.model : m));
        return [...prev, res.model];
      });
    } catch (e) {
      setErrorBanner(e instanceof Error ? e.message : String(e));
    }
  };

  const handleAttachLocalPath = async (path: string) => {
    try {
      const res = await api.attachLocalModel({ session_id: sessionId, path });
      setSessionId(res.session_id);
      setModels((prev) => [...prev, res.model]);
    } catch (e) {
      setErrorBanner(e instanceof Error ? e.message : String(e));
    }
  };

  const handleSaveBuilder = async (name: string, sources: InlineSourceInput[]) => {
    const editId = builderTarget && builderTarget !== "new" ? builderTarget.model_id : null;
    const res = await api.upsertBuilderModel({
      session_id: sessionId,
      model_id: editId,
      name,
      center_ra_deg: estimate?.center_ra_deg ?? 150.0,
      center_dec_deg: estimate?.center_dec_deg ?? -30.0,
      sources,
    });
    setSessionId(res.session_id);
    setModels((prev) => {
      const idx = prev.findIndex((m) => m.model_id === res.model.model_id);
      if (idx >= 0) return prev.map((m, i) => (i === idx ? res.model : m));
      return [...prev, res.model];
    });
  };

  const handleExportConfig = async () => {
    if (!state) return;
    try {
      const res = await api.exportConfig(state.config, state.extra_flags, sessionId, enabledModelIds);
      downloadTextFile(res.json, "skasim-plan.json", "application/json");
    } catch (e) {
      setErrorBanner(e instanceof Error ? e.message : String(e));
    }
  };

  const handleExportSummary = async (format: "markdown" | "json") => {
    if (!baseRequest) return;
    const txt = await api.exportSummary({ ...baseRequest, format });
    downloadTextFile(
      txt,
      format === "markdown" ? "observation-summary.md" : "observation-summary.json",
      format === "markdown" ? "text/markdown" : "application/json",
    );
  };

  const handleExportSession = async () => {
    if (!state) return;
    const res = await api.exportSession(state as unknown as Record<string, unknown>);
    downloadTextFile(res.json, "skasim-planner-session.json", "application/json");
  };

  const handleImportSessionFile = async (file: File) => {
    try {
      const txt = await file.text();
      const res = await api.importSession(txt);
      const config = editableConfig(res.state.config);
      setState({
        ...res.state,
        track_mode: "centred",
        config,
        active_tag: config.imaging.some((pass) => pass.tag === res.state.active_tag)
          ? res.state.active_tag : config.imaging[0].tag,
      });
    } catch (e) {
      setErrorBanner(e instanceof Error ? e.message : String(e));
    }
  };

  const applyQuickPreset = (kind: "mid_hi" | "mid_cont" | "low_full") => {
    if (!presets) return;
    if (kind === "mid_hi") {
      setState(presets.default_state);
      setChannel(null);
      setZoom(1);
      setCenterL(0);
      setCenterM(0);
      return;
    }
    if (kind === "mid_cont") {
      updateState((prev) => ({
        ...prev,
        title: "SKA-MID AA2 — Band 2 Continuum",
        active_tag: "cont",
        extra_flags: { cont: "" },
        config: {
          ...prev.config,
          telescope: "SKA-MID-AA2",
          telescope_version: "ska-ost-array-config-2.3.1",
          observation: {
            frequency_mhz: 1355,
            bandwidth_mhz: 810,
            n_channels: 64,
            channel_width_mhz: null,
            observation_time_s: 7200,
          },
          rms: false,
          noise_rms_start: null,
          noise_rms_end: null,
          // SEFD-based noise stays on: AA2 has no bundled SKASim table, so the
          // generated per-array table name is used (sensitivity is computed from
          // the planner's SEFD model either way).
          noise_injection: {
            enabled: true,
            sefd_file: generatedSefdName("SKA-MID-AA2", "2"),
            eta_c: 0.88,
          },
          imaging: [
            {
              tag: "cont",
              imager: "wsclean",
              spectral_mode: "continuum",
              fov_deg: 0.8,
              pixels: 4096,
              robust: 0.0,
              clean_iterations: 10000,
            },
          ],
        },
      }));
      return;
    }
    updateState((prev) => ({
      ...prev,
      low_model: "skasim_flat",
      title: "SKA-LOW AA* — Full Band 50–350 MHz",
      active_tag: "cont",
      extra_flags: { cont: "" },
      config: {
        ...prev.config,
        telescope: "SKA-LOW-AAstar",
        telescope_version: "ska-ost-array-config-2.3.1",
        observation: {
          frequency_mhz: 200,
          bandwidth_mhz: 300,
          n_channels: 64,
          channel_width_mhz: null,
          observation_time_s: 14400,
        },
        rms: false,
        noise_rms_start: null,
        noise_rms_end: null,
        noise_injection: {
          enabled: true,
          sefd_file: "data/sefd/ska-low-aastar-200mhz-300mhzbw-sefd.json",
          eta_c: 0.88,
        },
        imaging: [
          {
            tag: "cont",
            imager: "wsclean",
            spectral_mode: "continuum",
            fov_deg: 3.0,
            pixels: 4096,
            robust: 0.0,
            clean_iterations: 10000,
          },
        ],
      },
    }));
  };

  if (!state) {
    return (
      <div style={{ padding: 24 }}>
        <h2>Loading SKASim Planner…</h2>
        {errorBanner && <p className="badge-err">{errorBanner}</p>}
      </div>
    );
  }

  const activePass =
    state.config.imaging.find((p) => p.tag === state.active_tag) ?? state.config.imaging[0];

  return (
    <div className="app-shell">
      <Header
        title={state.title}
        onTitleChange={(t) => updateState((p) => ({ ...p, title: t }))}
        estimate={estimate}
        busy={busyEstimate || busyPreview}
        drawerOpen={drawerOpen}
        onToggleDrawer={() => setDrawerOpen((o) => !o)}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
        showProvText={showProvText}
        onToggleProvText={() => setShowProvText((v) => !v)}
        onExportConfig={() => void handleExportConfig()}
        onExportSummaryMd={() => void handleExportSummary("markdown")}
        onExportSummaryJson={() => void handleExportSummary("json")}
        onExportSession={() => void handleExportSession()}
        onImportSessionFile={(f) => void handleImportSessionFile(f)}
        onResetAll={() => void handleResetAll()}
      />

      <div
        className={`app-body ${drawerOpen ? "" : "drawer-closed"} ${resizing ? "resizing" : ""}`}
        style={{ "--setup-w": `${setupWidth}px` } as CSSProperties}
      >
        <SetupPanel
          key={resetKey}
          state={state}
          telescopes={telescopes}
          presets={presets}
          estimate={estimate}
          models={models}
          allowLocalPaths={allowLocalPaths}
          focusRequest={focusedSection}
          bands={bands}
          lineName={lineName}
          onLineNameChange={setLineName}
          onReceiverChange={updateReceiver}
          sessionId={sessionId}
          demosOffTarget={!!estimate && (
            skySeparationDeg(estimate.center_ra_deg, estimate.center_dec_deg, ...demoCenter) >
              estimate.geometry.effective_fov_deg / 2
          )}
          onChange={updateState}
          onResolveTarget={handleResolveTarget}
          onSolveTime={handleSolveTime}
          onUploadFile={handleUploadFile}
          onAttachLocalPath={handleAttachLocalPath}
          onLoadDemos={async () => {
            const configCenter = state.config.center;
            const target = configCenter ? await api.resolveName(configCenter, false) : {
              resolved: !!estimate,
              ra_deg: estimate?.center_ra_deg,
              dec_deg: estimate?.center_dec_deg,
            };
            if (!target.resolved || target.ra_deg == null || target.dec_deg == null) {
              throw new Error("Resolve the target before re-centring demos.");
            }
            const res = await api.loadDemos(sessionId, target.ra_deg, target.dec_deg);
            setDemoCenter([target.ra_deg, target.dec_deg]);
            setSessionId(res.session_id);
            setModels((prev) => [...prev.filter((m) => !m.demo), ...res.models]);
          }}
          onToggleModel={async (mid, enabled) => {
            if (!sessionId) return;
            const res = await api.toggleModel(mid, sessionId, enabled);
            setModels((prev) => prev.map((m) => (m.model_id === mid ? res.model : m)));
          }}
          onDeleteModel={async (mid) => {
            if (!sessionId) return;
            await api.deleteModel(mid, sessionId);
            setModels((prev) => prev.filter((m) => m.model_id !== mid));
          }}
          onOpenBuilder={(m) => setBuilderTarget(m ?? "new")}
          onApplyQuickPreset={applyQuickPreset}
        />

        <div
          className={`panel-resizer ${resizing ? "active" : ""}`}
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize setup panel"
          aria-valuemin={SETUP_MIN_W}
          aria-valuemax={SETUP_MAX_W}
          aria-valuenow={setupWidth}
          tabIndex={0}
          title="Drag to resize the setup panel · double-click to reset"
          onPointerDown={onResizerPointerDown}
          onDoubleClick={() => setSetupWidth(SETUP_DEFAULT_W)}
          onKeyDown={(e) => {
            if (e.key === "ArrowLeft") setSetupWidth((w) => clampSetupWidth(w - 16));
            else if (e.key === "ArrowRight") setSetupWidth((w) => clampSetupWidth(w + 16));
          }}
        />

        <main className="workspace">
          <nav className="tab-bar">
            {TABS.map((t) => (
              <button
                key={t.id}
                className={`tab-btn ${tab === t.id ? "active" : ""}`}
                onClick={() => setTab(t.id)}
              >
                {t.label}
              </button>
            ))}
          </nav>

          {errorBanner && (
            <div
              style={{
                padding: "6px 12px",
                background: "rgba(156,51,51,0.14)",
                color: "var(--red)",
                display: "flex",
                justifyContent: "space-between",
                fontSize: 12,
              }}
            >
              <span>{errorBanner}</span>
              <button className="btn btn-sm" onClick={() => setErrorBanner(null)}>
                Dismiss
              </button>
            </div>
          )}

          <div className="tab-content">
            {tab === "sky" && (
              <SkyPreviewTab
                preview={preview}
                busy={busyPreview}
                view={view}
                onViewChange={setView}
                channel={activeChannel}
                nChannels={nChannels}
                onChannelChange={setChannel}
                size={previewSize}
                onSizeChange={setPreviewSize}
                zoom={zoom}
                centerL={centerL}
                centerM={centerM}
                onZoomPan={(z, l, m) => {
                  setZoom(z);
                  setCenterL(l);
                  setCenterM(m);
                }}
                onNewNoise={() => setNoiseSeed((s) => s + 1)}
                display={skyDisplay}
                onDisplayChange={setSkyDisplay}
                onResetView={resetSkyView}
              />
            )}

            {tab === "spectrum" && (
              <SpectrumTab
                estimate={estimate}
                bands={bands[currentTel?.instrument ?? "MID"] ?? []}
                freqRange={currentTel?.freq_range_mhz ?? [350, 15400]}
                presets={presets}
                lineName={lineName}
                theme={theme}
                activeChannel={activeChannel}
                onSelectChannel={(ch) => setChannel(Math.max(0, Math.min(nChannels - 1, ch)))}
                frequencyMhz={state.config.observation.frequency_mhz}
                onRetuneFreq={(f) =>
                  updateReceiver((prev) => ({
                    ...prev,
                    config: {
                      ...prev.config,
                      observation: { ...prev.config.observation, frequency_mhz: f },
                    },
                  }))
                }
              />
            )}

            {tab === "array" && (
              <ArrayPsfTab
                telescope={currentTel}
                psf={psf}
                uv={uv}
                estimate={estimate}
                theme={theme}
                robust={activePass?.robust ?? 0}
                exact={state.exact}
                onRobustChange={(r) =>
                  updateState((prev) => ({
                    ...prev,
                    config: {
                      ...prev.config,
                      imaging: prev.config.imaging.map((p) =>
                        p.tag === prev.active_tag ? { ...p, robust: r } : p,
                      ),
                    },
                  }))
                }
                onExactChange={(exact) => updateState((prev) => ({ ...prev, exact }))}
              />
            )}

            {tab === "beam" && (
              <BeamTrackTab
                estimate={estimate}
                telescope={currentTel}
                theme={theme}
                minElDeg={state.min_el_deg}
                startTime={state.config.observation.start_time}
                focusStartTime={focusedSection?.field === "start_time" || focusedSection?.field === "observation.start_time"}
                onStartTimeChange={(start_time) => updateState((prev) => ({
                  ...prev,
                  track_mode: "centred",
                  config: { ...prev.config, observation: { ...prev.config.observation, start_time } },
                }))}
                onMinElChange={(minEl) => updateState((prev) => ({ ...prev, min_el_deg: minEl }))}
              />
            )}

            {tab === "config" && (
              <ConfigTab
                state={state}
                estimate={estimate}
                sessionId={sessionId}
                modelIds={enabledModelIds}
                onChange={updateState}
                onImportConfig={async (raw) => {
                  const res = await api.importConfig(raw);
                  const config = editableConfig(res.config);
                  updateState((prev) => ({
                    ...prev,
                    active_tag: config.imaging[0].tag,
                    config,
                    extra_flags: res.extra_flags,
                  }));
                  return res.checks;
                }}
                onExportSummaryMd={() => void handleExportSummary("markdown")}
                onExportSummaryJson={() => void handleExportSummary("json")}
                onExportSession={() => void handleExportSession()}
              />
            )}
          </div>
        </main>

        {drawerOpen && (
          <DetailsDrawer
            estimate={estimate}
            showProvText={showProvText}
            onFocusField={(field) => {
              if (!field) return;
              const root = field.split(/[.\[]/, 1)[0];
              const section = checkSections[root];
              if (!section) return;
              if (field === "start_time" || field === "observation.start_time") setTab("beam");
              const passIndex = field.match(/^imaging\[(\d+)\]/)?.[1];
              if (passIndex != null) {
                const tag = state.config.imaging[Number(passIndex)]?.tag;
                if (tag) updateState((prev) => ({ ...prev, active_tag: tag }));
              }
              setFocusedSection({ section, field });
              window.clearTimeout(focusTimer.current);
              focusTimer.current = window.setTimeout(() => setFocusedSection(null), 1800);
            }}
          />
        )}
      </div>

      {builderTarget && (
        <SourceBuilderModal
          initialName={builderTarget === "new" ? "Custom sources" : builderTarget.name}
          initialSources={
            builderTarget === "new" ? undefined : (builderTarget.inline_sources ?? undefined)
          }
          refFreqMhz={state.config.observation.frequency_mhz}
          onClose={() => setBuilderTarget(null)}
          onSave={handleSaveBuilder}
        />
      )}
    </div>
  );
}
