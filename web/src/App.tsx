import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import {
  api,
  ApiError,
  DEFAULT_CALIBRATION,
  type BackgroundSourcesSummary,
  type CalibrationParams,
  type DiagnosticCheck,
  type EstimateResponse,
  type ImagingPassConfig,
  type InlineSourceInput,
  type PlannerState,
  type PresetsResponse,
  type PreviewResult,
  type PreviewView,
  type ReceiverBand,
  type SimConfigPayload,
  type PsfResponse,
  type SolveMode,
  type SolveOutcome,
  type StoredModelInfo,
  type TelescopeInfo,
  type UvResponse,
} from "./api/client";
import { Header, type HeaderTab, type SyncStatus } from "./components/Header";
import { ResultsBand, ResultsRail, type PlanInfo } from "./components/Results";
import { SetupPanel, type QuickPresetKind, type SetupSection } from "./components/SetupPanel";
import { SourceBuilderModal } from "./components/SourceBuilderModal";
import { ArrayPsfTab } from "./components/tabs/ArrayPsfTab";
import { BeamTrackTab } from "./components/tabs/BeamTrackTab";
import { ConfigTab, type ConfigDraft } from "./components/tabs/ConfigTab";
import {
  DEFAULT_SKY_DISPLAY,
  MAX_SKY_ZOOM,
  MIN_SKY_ZOOM,
  SkyPreviewTab,
  clampSkyPanDeg,
  type SkyDisplay,
} from "./components/tabs/SkyPreviewTab";
import { SpectrumTab } from "./components/tabs/SpectrumTab";
import { downloadBlob, downloadTextFile } from "./utils/canvasExport";
import { holdSession, takeSession } from "./utils/sessionLock";
import { fmtSkasimCenter } from "./utils/format";
import { useUvRange } from "./utils/uvRange";
import {
  ALL_MANAGED_KEYS,
  DEFAULT_PB_CUTOFF,
  editableConfig,
  effectiveOutputChannels,
  effectivePassPbCutoff,
  findTelescope,
  displayBandsFor,
  generatedSefdName,
  observatoryOf,
  resolveBandExcluded,
  skaInstrumentOf,
  spectralGrid,
  spectralPair,
  stripManagedWscleanFlags,
  syncExtraWscleanFlags,
  telescopeKey as keyOfTelescope,
  updateSefdForReceiver,
  withUvCut,
  activeBaselineRange,
  parseUvCut,
  PRESET_TITLES,
  QUICK_SETUP_TITLES,
  titleForTelescope,
} from "./utils/planner";
import {
  DEFAULT_ARRAY_VIEW,
  DEFAULT_LINE_NAME,
  DEFAULT_SESSION_UI,
  DEFAULT_SETUP_UI,
  readSessionModels,
  readSessionUi,
  writeSessionModels,
  writeSessionUi,
  type ArrayView,
  type FluxUnitId,
  type SessionSkyModel,
  type SessionUi,
  type SetupUi,
  type TabId,
  SESSION_FORMAT_VERSION,
} from "./utils/session";
import { forgetReloadedPlan, keepPlan, lastPlan, reloadedPlan, type SavedPlan } from "./utils/autosave";
import { emptyHistory, pushHistory, redoHistory, undoHistory, type HistoryState } from "./utils/history";
import { sameJson } from "./utils/mergeConfig";
import { looksLikeCoordinates, lowTarget, type LowTarget } from "./utils/target";

const SETUP_MIN_W = 270;
const SETUP_MAX_W = 560;
const SETUP_DEFAULT_W = 368;
/** SKASim 0.5 pipeline correlator dump time (s). */
const DEFAULT_DUMP_S = 8;
const SETUP_W_KEY = "skasim-planner.setupWidth";
const THEME_KEY = "skasim-planner.theme";
const clampSetupWidth = (w: number) => Math.round(Math.min(SETUP_MAX_W, Math.max(SETUP_MIN_W, w)));
const DEMO_CENTER: [number, number] = [150, -30];
const NO_FLAGS: number[] = [];
/** SKASim's largest image side (pixels). */
const MAX_IMAGE_PX = 16384;
/** COSMOS field: equatorial, transits high for both hemispheres (VLA at +34°). */
const COSMOS_CENTER = "10h00m28.60s +02d12m21.0s";
const COSMOS_RADEC: [number, number] = [150.11917, 2.20583];

/** Results shown for the plan, each with its own request ("aux": PSF and uv coverage). */
type ResultKind = "estimate" | "preview" | "aux";
type ErrorSource = ResultKind | "other";
/** Give a model on the server the position and the on/off state it was saved with. */
async function placeModel(
  sid: string,
  model: StoredModelInfo,
  saved: { enabled: boolean; moved_to?: [number, number] | null },
): Promise<void> {
  if (saved.moved_to) {
    await api.moveModel(model.model_id, {
      session_id: sid, target_ra_deg: saved.moved_to[0], target_dec_deg: saved.moved_to[1],
    });
  } else if (saved.moved_to === null && model.moved) {
    await api.moveModel(model.model_id, { session_id: sid, restore: true });
  }
  if (model.enabled !== saved.enabled) await api.toggleModel(model.model_id, sid, saved.enabled);
}

/** Where a SKASim config names its sky models. */
const CONFIG_SKY_FIELDS = ["models", "sky_file", "catalog", "fits_image"];

/** A sky model to rebuild; after a lost session, builder catalogues keep their ID. */
type SavedModel = SessionSkyModel & { model_id?: string };
/** A sky-model file the user must add again, and what to do with it then. */
interface MissingFile {
  name: string;
  label: string;
  enabled: boolean;
  moved_to?: [number, number] | null;
  /** Its entry in the session it was missing from. */
  saved?: SavedModel;
}
/** Banner about sky models: `intro`, the files still missing, then `tail`. Until it is dismissed,
 * the missing files stay in the plan that is kept for the next reload. */
interface ModelNotice {
  title: string;
  intro: string;
  files: MissingFile[];
  tail: string;
}
const fileList = (files: MissingFile[]) => files.map((f) => f.label).join(", ");
interface ModelResponse {
  session_id: string;
  model: StoredModelInfo;
  models?: StoredModelInfo[];
}
interface RebuiltModels {
  /** The page's models on the server now. */
  models: StoredModelInfo[];
  /** Files the user must add again. */
  missing: MissingFile[];
  problems: string[];
}

const NO_FAILURES: Record<ResultKind, string | null> = { estimate: null, preview: null, aux: null };

/** What the beam and the track depend on (everything in a config but the imaging passes). */
const beamKey = (c: SimConfigPayload) =>
  JSON.stringify([c.telescope, c.telescope_version ?? null, c.observation, c.center ?? null]);

/* View-priority request scheduling (debounce, ms). The visible tab is served first;
 * everything a hidden tab needs is computed lazily when that tab is opened. */
const DEBOUNCE = {
  skyPreview: 70,
  skyEstimate: 180,
  skyEstimateChannel: 450,
  arrayAux: 70,
  arrayEstimate: 150,
  otherEstimate: 70,
} as const;

const MAX_PREVIEW_LRU_ENTRIES = 32;
const MAX_PREVIEW_LRU_BYTES = 32 * 1024 * 1024;
const PREFETCH_IDLE_MS = 120;

class PreviewLruCache {
  private readonly map = new Map<string, PreviewResult>();
  private totalBytes = 0;

  has(key: string): boolean {
    return this.map.has(key);
  }

  get(key: string): PreviewResult | undefined {
    const val = this.map.get(key);
    if (!val) return undefined;
    this.map.delete(key);
    this.map.set(key, val);
    return val;
  }

  set(key: string, val: PreviewResult): void {
    const prev = this.map.get(key);
    if (prev) {
      this.totalBytes -= prev.data.byteLength;
      this.map.delete(key);
    }
    const bytes = val.data.byteLength;
    if (bytes > MAX_PREVIEW_LRU_BYTES) return;
    this.map.set(key, val);
    this.totalBytes += bytes;
    while (
      this.map.size > MAX_PREVIEW_LRU_ENTRIES ||
      this.totalBytes > MAX_PREVIEW_LRU_BYTES
    ) {
      const oldestKey = this.map.keys().next().value;
      if (oldestKey === undefined) break;
      const oldest = this.map.get(oldestKey);
      if (oldest) this.totalBytes -= oldest.data.byteLength;
      this.map.delete(oldestKey);
    }
  }

  clear(): void {
    this.map.clear();
    this.totalBytes = 0;
  }
}

const makePreviewBaseSig = (
  coreId: number,
  view: PreviewView,
  size: number,
  zoom: number,
  l: number,
  m: number,
  seed: number,
  residuals: boolean,
  smearing: boolean,
  calibrationKey: string,
  pbCorrected: boolean,
  pbCutoff: number,
) => `${coreId}|${view}|${size}|${zoom.toFixed(6)}|${l.toFixed(7)}|${m.toFixed(7)}|${seed}|${residuals ? "r" : ""}|${smearing ? "s" : ""}|${calibrationKey}|${pbCorrected}|${pbCutoff}`;

const makePreviewCacheKey = (baseSig: string, ch: number | null) =>
  `${baseSig}|${ch ?? "mfs"}`;

interface PreviewKey {
  core: object;
  channel: number | null;
  view: PreviewView;
  size: number;
  zoom: number;
  l: number;
  m: number;
  seed: number;
  residuals: boolean;
  smearing: boolean;
  calibrationKey: string;
  pbCorrected: boolean;
  pbCutoff: number;
}

/** Run `reset` whenever `key` changes (not on mount). Returns the key ref: restoring a session
 * seeds it with the imported key, so the restore itself does not count as a change. */
function useResetOnKeyChange(key: string, reset: () => void) {
  const keyRef = useRef(key);
  const resetRef = useRef(reset);
  resetRef.current = reset;
  useEffect(() => {
    if (keyRef.current === key) return;
    keyRef.current = key;
    resetRef.current();
  }, [key]);
  return keyRef;
}

/** Key of the observed band: a change resets the uv-coverage zoom. */
const uvZoomKey = (telescopeKey: string | null, obs: SimConfigPayload["observation"] | undefined) =>
  obs ? `${telescopeKey}|${obs.frequency_mhz}|${spectralGrid(obs).bandwidth}` : `${telescopeKey}`;

const sameExceptChannel = (a: PreviewKey, b: PreviewKey) =>
  a.core === b.core && a.view === b.view && a.size === b.size && a.zoom === b.zoom &&
  a.l === b.l && a.m === b.m && a.seed === b.seed && a.residuals === b.residuals &&
  a.smearing === b.smearing && a.calibrationKey === b.calibrationKey && a.pbCorrected === b.pbCorrected && a.pbCutoff === b.pbCutoff;

/** Move WSClean flags that map onto structured pass fields into those fields (imports and edits). */
function withSyncedWscleanFlags(
  base: SimConfigPayload,
  flags: Record<string, string> | undefined,
): { config: SimConfigPayload; extraFlags: Record<string, string> } {
  const extraFlags: Record<string, string> = {};
  const patchesByTag: Record<string, Partial<ImagingPassConfig>> = {};
  for (const [k, v] of Object.entries(flags ?? {})) {
    const { patch, cleanedExtra } = syncExtraWscleanFlags(v);
    patchesByTag[k] = patch;
    extraFlags[k] = stripManagedWscleanFlags(cleanedExtra, ALL_MANAGED_KEYS);
  }
  return {
    config: {
      ...base,
      imaging: base.imaging.map((p) => (patchesByTag[p.tag] ? { ...p, ...patchesByTag[p.tag] } : p)),
    },
    extraFlags,
  };
}

const TABS: Array<HeaderTab<TabId>> = [
  { id: "sky", label: "Sky", icon: "sky" },
  { id: "spectrum", label: "Spectrum", icon: "spectrum" },
  { id: "array", label: "Array & PSF", icon: "array" },
  { id: "beam", label: "Beam & track", icon: "track" },
  { id: "config", label: "Config", icon: "code" },
];

/** Below this window width the results column starts hidden (the results band takes its place). */
const RAIL_MIN_WINDOW_W = 1440;

const checkSections: Partial<Record<string, SetupSection>> = {
  noise_injection: "noise", rms: "noise", noise_rms_start: "noise", noise_rms_end: "noise",
  telescope: "telescope", telescope_version: "telescope",
  observation: "observation", frequency_mhz: "observation",
  observation_time_s: "time", dump_time_s: "time", start_time: "time", min_el_deg: "time",
  imaging: "imaging", models: "models", sky_file: "models", catalog: "models", fits_image: "models",
  center: "models",
};

const NON_TEXT_INPUT_TYPES = new Set([
  "range",
  "checkbox",
  "radio",
  "button",
  "submit",
  "reset",
  "color",
  "file",
]);

function isTextEntryElement(target: HTMLElement | null): boolean {
  if (!target) return false;
  if (target.isContentEditable || target.tagName === "TEXTAREA") return true;
  if (target.tagName === "INPUT") {
    const t = ((target as HTMLInputElement).type || "text").toLowerCase();
    return !NON_TEXT_INPUT_TYPES.has(t);
  }
  return false;
}

interface FlagState {
  telescope: string | null;
  stations: number[];
}

interface PlanSnapshot {
  state: PlannerState;
  flagState: FlagState;
}

/** Identify rapid consecutive slider/title edits that should coalesce into one undo entry. */
function coalesceKeyForPlan(prev: PlanSnapshot, next: PlanSnapshot): string | null {
  if (prev.flagState !== next.flagState) return null;
  const a = prev.state;
  const b = next.state;
  if (a.title !== b.title && sameJson({ ...a, title: "" }, { ...b, title: "" })) return "title";
  if (
    a.config.observation.observation_time_s !== b.config.observation.observation_time_s &&
    sameJson(
      { ...a, config: { ...a.config, observation: { ...a.config.observation, observation_time_s: 0 } } },
      { ...b, config: { ...b.config, observation: { ...b.config.observation, observation_time_s: 0 } } },
    )
  ) {
    return "obs_time";
  }
  if (
    a.config.imaging.length === b.config.imaging.length &&
    a.active_tag === b.active_tag &&
    a.config.imaging.some((p, i) => p.robust !== b.config.imaging[i].robust) &&
    sameJson(
      { ...a, config: { ...a.config, imaging: a.config.imaging.map((p) => ({ ...p, robust: 0 })) } },
      { ...b, config: { ...b.config, imaging: b.config.imaging.map((p) => ({ ...p, robust: 0 })) } },
    )
  ) {
    return "robust";
  }
  return null;
}

export function App() {
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    try {
      return window.localStorage.getItem(THEME_KEY) === "dark" ? "dark" : "light";
    } catch {
      return "light";
    }
  });
  const [railOpen, setRailOpen] = useState(() => window.innerWidth >= RAIL_MIN_WINDOW_W);
  const [checksPing, setChecksPing] = useState(0);
  const [showProvText, setShowProvText] = useState(false);
  const [tab, setTab] = useState<TabId>("sky");
  const [focusedSection, setFocusedSection] = useState<{ section: SetupSection; field: string } | null>(null);
  const focusTimer = useRef<number | undefined>(undefined);

  const [allowLocalPaths, setAllowLocalPaths] = useState(false);
  const [telescopes, setTelescopes] = useState<TelescopeInfo[]>([]);
  const [bands, setBands] = useState<Record<string, ReceiverBand[]>>({
    MID: [],
    LOW: [],
  });
  const [presets, setPresets] = useState<PresetsResponse | null>(null);
  const resolveSeq = useRef(0);
  const [planHist, setPlanHist] = useState<HistoryState<PlanSnapshot>>(() =>
    emptyHistory<PlanSnapshot>(),
  );
  const state = planHist.present?.state ?? null;
  const flagState: FlagState = planHist.present?.flagState ?? { telescope: null, stations: NO_FLAGS };
  const canUndo = planHist.past.length > 0;
  const canRedo = planHist.future.length > 0;
  const resetState = useCallback((next: PlannerState, flags?: FlagState) => {
    setPlanHist(
      emptyHistory({
        state: next,
        flagState: flags ?? { telescope: null, stations: NO_FLAGS },
      }),
    );
  }, []);
  const handleUndo = useCallback(() => {
    resolveSeq.current++;
    setPlanHist((h) => {
      if (!h.present) return h;
      const res = undoHistory(h, h.present);
      return res ? { present: res.current, ...res.stack } : h;
    });
  }, []);
  const handleRedo = useCallback(() => {
    resolveSeq.current++;
    setPlanHist((h) => {
      if (!h.present) return h;
      const res = redoHistory(h, h.present);
      return res ? { present: res.current, ...res.stack } : h;
    });
  }, []);

  const [sessionId, setSessionIdState] = useState<string | null>(null);
  /** The same ID without waiting for the next render: several requests can follow each other. */
  const sessionRef = useRef<string | null>(null);
  const setSessionId = useCallback((sid: string | null) => {
    sessionRef.current = sid;
    setSessionIdState(sid);
  }, []);
  const [models, setModels] = useState<StoredModelInfo[]>([]);
  const [demoCenter, setDemoCenter] = useState<[number, number]>([150, -30]);
  const [builderTarget, setBuilderTarget] = useState<StoredModelInfo | null | "new">(null);

  const [estimate, setEstimate] = useState<EstimateResponse | null>(null);
  const [psf, setPsf] = useState<PsfResponse | null>(null);
  const [uv, setUv] = useState<UvResponse | null>(null);
  const [preview, setPreview] = useState<PreviewResult | null>(null);

  const [busyEstimate, setBusyEstimate] = useState(false);
  const [busyPreview, setBusyPreview] = useState(false);
  const [errorBanner, setErrorBannerRaw] = useState<string | null>(null);
  // Which request produced the banner, so a later success of that same request clears it
  // (e.g. zooming recovers after a geometry error without waiting for /api/estimate).
  const errorSource = useRef<ErrorSource | null>(null);
  /** The banner's request can simply be repeated ("Try again"): the server was away or failed. */
  const [canRetry, setCanRetry] = useState(false);
  const showError = useCallback((source: ErrorSource, e: unknown) => {
    errorSource.current = source;
    setCanRetry(source !== "other" && e instanceof ApiError && e.temporary);
    setErrorBannerRaw(e instanceof Error ? e.message : String(e));
  }, []);
  const clearError = useCallback((source?: ErrorSource) => {
    if (source && errorSource.current !== source) return;
    errorSource.current = null;
    setErrorBannerRaw(null);
  }, []);
  const setErrorBanner = useCallback((msg: string | null) => {
    errorSource.current = msg == null ? null : "other";
    setCanRetry(false);
    setErrorBannerRaw(msg);
  }, []);

  /** Starts restoring the sky models if `e` says that the server lost them (see restoreModels). */
  const restoreRef = useRef<((e: unknown, onError: (err: unknown) => void) => boolean) | null>(null);
  const [restoringModels, setRestoringModels] = useState(false);

  // Why a result is missing for the current plan (null: up to date, or on its way).
  const [failures, setFailures] = useState(NO_FAILURES);
  const resultRequested = useCallback((kind: ResultKind) =>
    setFailures((prev) => (prev[kind] == null ? prev : { ...prev, [kind]: null })), []);
  /** A request for the current plan failed. The earlier result belongs to another plan, so it is
   * dropped instead of staying on screen under the new plan's name. */
  const resultFailed = useCallback((kind: ResultKind, e: unknown) => {
    // Sky models gone from the server: once they are restored, the new list repeats the request.
    if (restoreRef.current?.(e, (err) => resultFailed(kind, err))) return;
    setFailures((prev) => ({ ...prev, [kind]: e instanceof Error ? e.message : String(e) }));
    if (kind === "estimate") setEstimate(null);
    else if (kind === "preview") setPreview(null);
    else {
      setPsf(null);
      setUv(null);
    }
    showError(kind, e);
  }, [showError]);
  const resultArrived = useCallback((kind: ResultKind) => {
    resultRequested(kind); // a preview from the cache arrives without a request
    clearError(kind);
  }, [resultRequested, clearError]);

  // Sky preview local view controls
  const [view, setView] = useState<PreviewView>("restored");
  const [pbCorrected, setPbCorrected] = useState(false);
  const [pbCutoff, setPbCutoff] = useState(DEFAULT_PB_CUTOFF);
  const activePassForPb = state?.config.imaging.find((p) => p.tag === state.active_tag) ?? state?.config.imaging[0];
  const { value: passPbCutoff, fromFlag: pbCutoffFromFlag } = effectivePassPbCutoff(
    activePassForPb,
    activePassForPb ? state?.extra_flags[activePassForPb.tag] : null,
  );
  const effectivePbCutoff = pbCutoffFromFlag ? passPbCutoff : pbCutoff;
  const observedView = view === "restored" || view === "dirty";
  const correctPreview = pbCorrected && observedView;
  const requestPbCutoff = correctPreview ? effectivePbCutoff : passPbCutoff;
  const [channel, setChannel] = useState<number | null>(null);
  const [previewSize, setPreviewSize] = useState(256);
  const [zoom, setZoom] = useState(1.0);
  const [centerL, setCenterL] = useState(0.0);
  const [centerM, setCenterM] = useState(0.0);
  const [lineName, setLineName] = useState(DEFAULT_LINE_NAME);
  const [noiseSeed, setNoiseSeed] = useState(1);
  /** Sky preview: draw what CLEAN leaves behind (outside sources, flux below the CLEAN depth). */
  const [residuals, setResiduals] = useState(false);
  /** Sky preview: include realistic anisotropic bandwidth and time-average smearing. */
  const [smearing, setSmearing] = useState(false);
  const [calibrationOn, setCalibrationOn] = useState(false);
  const [calibration, setCalibration] = useState<CalibrationParams>(DEFAULT_CALIBRATION);
  const [skyDisplay, setSkyDisplay] = useState<SkyDisplay>(DEFAULT_SKY_DISPLAY);
  // Tab-local view settings, held here so they survive tab switches and are saved in a session.
  const [skyFluxUnit, setSkyFluxUnit] = useState<FluxUnitId | null>(null);
  const [showOH, setShowOH] = useState(false);
  const [arrayView, setArrayView] = useState<ArrayView>(DEFAULT_ARRAY_VIEW);
  const [setupUi, setSetupUi] = useState<SetupUi>(DEFAULT_SETUP_UI);
  /** The sky models the user must add again (uploads, server paths), and why. */
  const [modelNotice, setModelNotice] = useState<ModelNotice | null>(null);
  const modelNoticeRef = useRef(modelNotice);
  modelNoticeRef.current = modelNotice;
  const handleArrayViewChange = useCallback((patch: Partial<ArrayView>) =>
    setArrayView((v) => ({ ...v, ...patch })), []);
  const handleSetupUiChange = useCallback((patch: Partial<SetupUi>) =>
    setSetupUi((v) => ({ ...v, ...patch })), []);
  const [configDraft, setConfigDraft] = useState<ConfigDraft | null>(null);
  const [resetKey, setResetKey] = useState(0);
  // Bumped by "Reset all" so every view refetches even if the state identity is unchanged.
  const [requestEpoch, setRequestEpoch] = useState(0);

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
  const previewCacheRef = useRef<PreviewLruCache | null>(null);
  if (!previewCacheRef.current) previewCacheRef.current = new PreviewLruCache();
  const coreIdMapRef = useRef(new WeakMap<object, number>());
  const nextCoreIdRef = useRef(1);
  const inFlightPrevRef = useRef<{
    ctrl: AbortController;
    baseSig: string;
    channel: number | null;
  } | null>(null);
  const queuedChannelRef = useRef<number | null | undefined>(undefined);
  const prevActiveChannelRef = useRef<number | null>(null);
  const prefetchTimerRef = useRef<number | undefined>(undefined);
  const prefetchAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      estAbort.current?.abort();
      prevAbort.current?.abort();
      auxAbort.current?.abort();
      prefetchAbortRef.current?.abort();
      window.clearTimeout(prefetchTimerRef.current);
      window.clearTimeout(focusTimer.current);
    };
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem(THEME_KEY, theme);
    } catch {
      // storage unavailable (private mode): the theme just isn't remembered
    }
  }, [theme]);

  // Initial bootstrap: health, telescopes, presets, default state + 3 demo models
  const [bootAttempt, setBootAttempt] = useState(0);
  /** Plan of this tab before the page was reloaded, while it is being opened. */
  const [reopening, setReopening] = useState<SavedPlan | null>(null);
  /** Plan of an earlier visit, offered in a banner. */
  const [offeredPlan, setOfferedPlan] = useState<SavedPlan | null>(null);
  useEffect(() => {
    let active = true;
    const kept = reloadedPlan();
    Promise.all([
      api.health(), api.telescopes(), api.presets(), kept ? null : api.loadDemos(null, ...DEMO_CENTER),
      // A duplicated tab has the same plan as the first one, which goes on using the session.
      takeSession(kept?.sessionId ?? null),
    ])
      .then(([health, tel, pre, demoRes, keptSession]) => {
        if (!active) return;
        setAllowLocalPaths(health.allow_local_paths);
        setTelescopes(tel.telescopes);
        setBands(tel.bands);
        setPresets(pre);
        for (const s of [pre.default_state, pre.hi_state]) if (s) PRESET_TITLES.add(s.title);
        if (kept) {
          // The page was reloaded: the effect below opens the plan it had.
          setSessionId(keptSession);
          setReopening(kept);
          return;
        }
        if (demoRes) {
          setSessionId(demoRes.session_id);
          setModels(demoRes.models);
        }
        resetState(pre.default_state);
        setOfferedPlan(lastPlan());
      })
      .catch((e) => {
        if (active) setErrorBanner(e instanceof Error ? e.message : String(e));
      });
    return () => {
      active = false;
    };
  }, [bootAttempt]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (builderTarget) return;
      const target = e.target as HTMLElement | null;
      if ((e.ctrlKey || e.metaKey) && !e.altKey) {
        if (isTextEntryElement(target)) return;
        const k = e.key.toLowerCase();
        if (k === "z" && !e.shiftKey) {
          e.preventDefault();
          handleUndo();
        } else if ((k === "z" && e.shiftKey) || (k === "y" && !e.shiftKey)) {
          e.preventDefault();
          handleRedo();
        }
        return;
      }
      const inControl =
        !!target &&
        (["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) || target.isContentEditable);
      if (e.altKey || inControl) return;
      if (e.key >= "1" && e.key <= "5") {
        setTab(TABS[Number(e.key) - 1].id);
      } else if (e.key.toLowerCase() === "r") {
        setRailOpen((o) => !o);
      } else if (tab !== "sky") {
        return; // the keys below belong to the Sky view
      } else if (e.key === "+" || e.key === "=") {
        setZoom((z) => Math.min(MAX_SKY_ZOOM, z * 2));
      } else if (e.key === "-") {
        setZoom((z) => Math.max(MIN_SKY_ZOOM, z / 2));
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
  }, [tab, builderTarget, handleUndo, handleRedo]);

  const enabledModelIds = useMemo(
    () => models.filter((m) => m.enabled).map((m) => m.model_id),
    [models],
  );

  // An imported config whose files could not be loaded keeps its own model list. The page's sky
  // models replace it as soon as there are any: a config cannot use both.
  useEffect(() => {
    if (!models.length) return;
    setPlanHist((h) => {
      const prev = h.present?.state;
      if (!prev || !CONFIG_SKY_FIELDS.some((k) => k in prev.config)) return h;
      const config = { ...prev.config } as Record<string, unknown>;
      for (const k of CONFIG_SKY_FIELDS) delete config[k];
      return {
        ...h,
        present: {
          ...h.present!,
          state: { ...prev, config: config as unknown as PlannerState["config"] },
        },
      };
    });
  }, [models]);

  const currentTel = useMemo(
    () => (state ? findTelescope(telescopes, state.config.telescope, state.config.telescope_version) ?? null : null),
    [state, telescopes],
  );

  /** Flag-state key of a config: the unique telescope configuration key (e.g. "VLA:a"). */
  const flagKeyFor = useCallback((config: { telescope: string; telescope_version?: string | null }) => {
    const tel = findTelescope(telescopes, config.telescope, config.telescope_version);
    return tel ? keyOfTelescope(tel) : config.telescope;
  }, [telescopes]);

  // Station flags belong to one configuration: align key without creating a history step.
  const telescopeName = currentTel ? keyOfTelescope(currentTel) : state?.config.telescope ?? null;
  useEffect(() => {
    setPlanHist((h) => {
      if (!h.present || h.present.flagState.telescope === telescopeName) return h;
      return {
        ...h,
        present: {
          ...h.present,
          flagState: { telescope: telescopeName, stations: NO_FLAGS },
        },
      };
    });
  }, [telescopeName]);
  const nStationsTel = currentTel?.e.length ?? null;
  const flaggedStations = useMemo(() => {
    if (!telescopeName || flagState.telescope !== telescopeName || !flagState.stations.length) return NO_FLAGS;
    const valid = flagState.stations.filter((i) => Number.isInteger(i) && i >= 0 && (nStationsTel == null || i < nStationsTel));
    // The backend needs ≥ 2 active stations; never send an impossible flag set.
    if (nStationsTel != null && nStationsTel - valid.length < 2) return NO_FLAGS;
    return valid.length === flagState.stations.length ? flagState.stations : valid;
  }, [flagState, telescopeName, nStationsTel]);

  const nChannels = state ? effectiveOutputChannels(state) : 1;
  const activeChannel = channel == null ? null : Math.min(channel, nChannels - 1);
  // Everything except the channel index (and the title, which only the summary export
  // uses): its identity changes only when a physics-relevant input changes, so effects
  // can tell "channel scrubbing" apart from real parameter edits.
  const coreRequest = useMemo(() => {
    if (!state) return null;
    return {
      config: state.config,
      active_tag: state.active_tag,
      track_mode: state.track_mode,
      beam_model: state.beam_model ?? "physical",
      dump_time_s: state.dump_time_s ?? DEFAULT_DUMP_S,
      low_model: state.low_model,
      gridding: state.gridding,
      exact: state.exact,
      min_el_deg: state.min_el_deg,
      legacy_half_channel_offset: state.legacy_half_channel_offset,
      session_id: sessionId,
      model_ids: enabledModelIds,
      extra_flags: state.extra_flags,
      flagged_stations: flaggedStations,
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    state?.config, state?.active_tag, state?.track_mode, state?.beam_model, state?.dump_time_s, state?.low_model, state?.gridding,
    state?.exact, state?.min_el_deg, state?.legacy_half_channel_offset, state?.extra_flags, sessionId, enabledModelIds,
    flaggedStations, requestEpoch,
  ]);
  const coreRequestRef = useRef(coreRequest);
  coreRequestRef.current = coreRequest;
  const coreId = useMemo(() => {
    if (!coreRequest) return 0;
    let id = coreIdMapRef.current.get(coreRequest);
    if (id === undefined) {
      id = nextCoreIdRef.current++;
      coreIdMapRef.current.set(coreRequest, id);
    }
    return id;
  }, [coreRequest]);
  const nChannelsRef = useRef(nChannels);
  nChannelsRef.current = nChannels;
  const baseRequest = useMemo(
    () => (coreRequest ? { ...coreRequest, channel: activeChannel } : null),
    [coreRequest, activeChannel],
  );
  const wscleanRequest = useMemo(
    () => (coreRequest ? { ...coreRequest, title: state?.title } : null),
    [coreRequest, state?.title],
  );

  useEffect(() => {
    if (channel !== activeChannel) setChannel(activeChannel);
  }, [channel, activeChannel]);

  // What each endpoint was last asked for (skip refetching unchanged views on tab switches).
  const lastEst = useRef<{ core: object; channel: number | null } | null>(null);
  const lastPrev = useRef<PreviewKey | null>(null);
  const lastAux = useRef<{ core: object } | null>(null);
  const forgetRequests = () => {
    lastEst.current = null;
    lastPrev.current = null;
    lastAux.current = null;
    inFlightPrevRef.current = null;
    queuedChannelRef.current = undefined;
    prefetchAbortRef.current?.abort();
    prefetchAbortRef.current = null;
    window.clearTimeout(prefetchTimerRef.current);
    previewCacheRef.current?.clear();
  };

  // Requests are skipped (with a calm note instead of a red 422 banner) while the plan
  // cannot be computed: no station layout for the telescope, or an imaging pass whose
  // FoV + cell needs more than SKASim's 16384 pixels.
  const noLayout = !!currentTel && currentTel.has_layout === false;
  const geometryIssue = useMemo(() => {
    if (!state) return null;
    for (const p of state.config.imaging) {
      if (p.fov_deg != null && p.cell_size_arcsec != null && p.cell_size_arcsec > 0) {
        const px = (p.fov_deg * 3600) / p.cell_size_arcsec;
        if (px > MAX_IMAGE_PX) return { tag: p.tag, pixels: Math.ceil(px) };
      }
    }
    return null;
  }, [state]);
  const blocked = noLayout || geometryIssue != null;
  useEffect(() => {
    if (!blocked) return;
    estAbort.current?.abort();
    prevAbort.current?.abort();
    auxAbort.current?.abort();
    inFlightPrevRef.current = null;
    queuedChannelRef.current = undefined;
    prefetchAbortRef.current?.abort();
    prefetchAbortRef.current = null;
    window.clearTimeout(prefetchTimerRef.current);
    lastEst.current = null;
    lastPrev.current = null;
    lastAux.current = null;
    setBusyEstimate(false);
    setBusyPreview(false);
    setFailures(NO_FAILURES);
    // A request error from before the block is superseded by the calm note.
    if (errorSource.current && errorSource.current !== "other") clearError();
  }, [blocked, coreRequest, clearError]);
  // Results computed for another telescope are meaningless for a layout-less one.
  useEffect(() => {
    if (!noLayout) return;
    setEstimate(null);
    setPreview(null);
    setPsf(null);
    setUv(null);
  }, [noLayout]);
  // While an imaging pass is too large the results are hidden, but the setup panel keeps the last
  // estimate because its Fix button needs the beam. That beam must be of the same setup.
  const estimateFor = useRef<string | null>(null);
  useEffect(() => {
    if (geometryIssue && state && estimateFor.current !== beamKey(state.config)) setEstimate(null);
  }, [geometryIssue, state]);

  // Reset sky pan/zoom only when the target phase centre changes; preserve viewer status
  // across telescope, configuration, band, and imaging-pass switches.
  const centreResetKey = useResetOnKeyChange(state?.config.center ?? "", () => {
    setZoom(1.0);
    setCenterL(0.0);
    setCenterM(0.0);
  });
  // Array & PSF zooms: the layout zoom follows the telescope, the uv zoom also the band.
  const layoutResetKey = useResetOnKeyChange(telescopeName ?? "", () =>
    setArrayView((v) => (v.layoutSpan === "full" ? v : { ...v, layoutSpan: "full" })));
  const uvResetKey = useResetOnKeyChange(uvZoomKey(telescopeName, state?.config.observation), () =>
    setArrayView((v) => (v.uvSpan === "full" ? v : { ...v, uvSpan: "full" })));

  // /api/estimate — immediate on Spectrum/Beam/Config, right after the plots on Sky/Array,
  // and deferred while only the channel index changes (channel scrubbing in Sky preview).
  useEffect(() => {
    if (!coreRequest || !baseRequest || blocked) return;
    const last = lastEst.current;
    if (last && last.core === coreRequest && last.channel === activeChannel) return;
    const channelOnly = !!last && last.core === coreRequest;
    const delay = tab === "sky"
      ? channelOnly ? DEBOUNCE.skyEstimateChannel : DEBOUNCE.skyEstimate
      : tab === "array" ? DEBOUNCE.arrayEstimate : DEBOUNCE.otherEstimate;
    const timer = window.setTimeout(() => {
      lastEst.current = { core: coreRequest, channel: activeChannel };
      estAbort.current?.abort();
      const ctrl = new AbortController();
      estAbort.current = ctrl;
      setBusyEstimate(true);
      resultRequested("estimate");
      api
        .estimate(baseRequest, ctrl.signal)
        .then((res) => {
          if (ctrl.signal.aborted || estAbort.current !== ctrl) return;
          estimateFor.current = beamKey(coreRequest.config);
          setEstimate(res);
          resultArrived("estimate");
        })
        .catch((e) => {
          if (ctrl.signal.aborted || (e instanceof DOMException && e.name === "AbortError")) return;
          if (lastEst.current?.core === coreRequest) lastEst.current = null; // allow a retry
          if (estAbort.current === ctrl) resultFailed("estimate", e);
        })
        .finally(() => {
          if (estAbort.current === ctrl) setBusyEstimate(false);
        });
    }, delay);
    return () => window.clearTimeout(timer);
  }, [coreRequest, baseRequest, activeChannel, tab, blocked, resultRequested, resultFailed, resultArrived]);

  // /api/preview — 32-MiB LRU cache + non-starving channel scrubbing + 120 ms idle adjacent prefetch.
  useEffect(() => {
    window.clearTimeout(prefetchTimerRef.current);
    prefetchAbortRef.current?.abort();
    prefetchAbortRef.current = null;

    let stepDir = 1;
    if (
      activeChannel != null &&
      prevActiveChannelRef.current != null &&
      activeChannel !== prevActiveChannelRef.current
    ) {
      stepDir = activeChannel > prevActiveChannelRef.current ? 1 : -1;
    }
    prevActiveChannelRef.current = activeChannel;

    if (!coreRequest || tab !== "sky" || blocked) {
      if (inFlightPrevRef.current) {
        inFlightPrevRef.current.ctrl.abort();
        inFlightPrevRef.current = null;
      }
      queuedChannelRef.current = undefined;
      setBusyPreview(false);
      return;
    }

    const cReq = coreRequest;
    // The switch only changes the restored view: other views share one cache entry.
    const residualsOn = residuals && view === "restored";
    const smearingOn = smearing && (view === "restored" || view === "dirty");
    const calibrationParams = calibrationOn && (view === "restored" || view === "dirty") ? calibration : null;
    const calibrationKey = calibrationParams ? JSON.stringify(calibrationParams) : "";
    const baseSig = makePreviewBaseSig(
      coreId,
      view,
      previewSize,
      zoom,
      centerL,
      centerM,
      noiseSeed,
      residualsOn,
      smearingOn,
      calibrationKey,
      correctPreview,
      requestPbCutoff,
    );
    if (inFlightPrevRef.current && inFlightPrevRef.current.baseSig !== baseSig) {
      inFlightPrevRef.current.ctrl.abort();
      inFlightPrevRef.current = null;
      queuedChannelRef.current = undefined;
      setBusyPreview(false);
    }
    const cache = previewCacheRef.current!;

    const scheduleAdjacentPrefetch = (settledCh: number | null, dir: number) => {
      const totalCh = nChannelsRef.current;
      // Avoid speculative cold calibration grids while the user is scrubbing channels.
      if (settledCh == null || totalCh <= 1 || calibrationParams?.amp_rms_pct ||
          calibrationParams?.phase_rms_deg) return;
      const nextCh = Math.max(0, Math.min(totalCh - 1, settledCh + dir));
      if (nextCh === settledCh) return;
      const pfKey = makePreviewCacheKey(baseSig, nextCh);
      if (cache.has(pfKey)) return;
      window.clearTimeout(prefetchTimerRef.current);
      prefetchTimerRef.current = window.setTimeout(() => {
        if (inFlightPrevRef.current || cache.has(pfKey)) return;
        if (coreRequestRef.current !== cReq) return;
        prefetchAbortRef.current?.abort();
        const pfCtrl = new AbortController();
        prefetchAbortRef.current = pfCtrl;
        api
          .preview(
            {
              ...cReq,
              channel: nextCh,
              view,
              size: previewSize,
              zoom,
              center_l_deg: centerL,
              center_m_deg: centerM,
              seed: noiseSeed,
              residuals: residualsOn,
              smearing: smearingOn,
              calibration: calibrationParams,
              pb_corrected: correctPreview,
              pb_cutoff: requestPbCutoff,
            },
            pfCtrl.signal,
          )
          .then((pfRes) => {
            if (pfCtrl.signal.aborted) return;
            cache.set(pfKey, pfRes);
          })
          .catch(() => {
            // Silent idle prefetch
          })
          .finally(() => {
            if (prefetchAbortRef.current === pfCtrl) prefetchAbortRef.current = null;
          });
      }, PREFETCH_IDLE_MS);
    };

    const key: PreviewKey = {
      core: cReq,
      channel: activeChannel,
      view,
      size: previewSize,
      zoom,
      l: centerL,
      m: centerM,
      seed: noiseSeed,
      residuals: residualsOn,
      smearing: smearingOn,
      calibrationKey,
      pbCorrected: correctPreview,
      pbCutoff: requestPbCutoff,
    };

    // 0 ms client LRU cache hit
    const cacheKey = makePreviewCacheKey(baseSig, activeChannel);
    const cached = cache.get(cacheKey);
    if (cached) {
      if (inFlightPrevRef.current) {
        inFlightPrevRef.current.ctrl.abort();
        inFlightPrevRef.current = null;
      }
      queuedChannelRef.current = undefined;
      setBusyPreview(false);
      lastPrev.current = key;
      setPreview(cached);
      resultArrived("preview");
      scheduleAdjacentPrefetch(activeChannel, stepDir);
      return;
    }

    const last = lastPrev.current;
    if (
      last &&
      sameExceptChannel(last, key) &&
      last.channel === key.channel &&
      !inFlightPrevRef.current
    ) {
      return;
    }

    // Non-starving channel scrubbing: if a channel preview for the exact same baseSig is already
    // in flight, let it finish and render instead of aborting, queuing only the latest channel.
    const inFlight = inFlightPrevRef.current;
    if (inFlight && inFlight.baseSig === baseSig) {
      if (inFlight.channel === activeChannel) {
        queuedChannelRef.current = undefined;
      } else {
        queuedChannelRef.current = activeChannel;
      }
      return;
    }

    const startPreviewFetch = (targetCh: number | null, dir: number) => {
      prevAbort.current?.abort();
      const ctrl = new AbortController();
      prevAbort.current = ctrl;
      inFlightPrevRef.current = { ctrl, baseSig, channel: targetCh };
      queuedChannelRef.current = undefined;
      const targetKey: PreviewKey = { ...key, channel: targetCh };
      const targetCacheKey = makePreviewCacheKey(baseSig, targetCh);
      setBusyPreview(true);
      resultRequested("preview");
      api
        .preview(
          {
            ...cReq,
            channel: targetCh,
            view,
            size: previewSize,
            zoom,
            center_l_deg: centerL,
            center_m_deg: centerM,
            seed: noiseSeed,
            residuals: residualsOn,
            smearing: smearingOn,
            calibration: calibrationParams,
            pb_corrected: correctPreview,
            pb_cutoff: requestPbCutoff,
          },
          ctrl.signal,
        )
        .then((res) => {
          if (ctrl.signal.aborted || inFlightPrevRef.current?.ctrl !== ctrl) return;
          cache.set(targetCacheKey, res);
          lastPrev.current = targetKey;
          setPreview(res);
          resultArrived("preview");

          const queuedCh = queuedChannelRef.current;
          queuedChannelRef.current = undefined;
          if (queuedCh !== undefined && queuedCh !== targetCh) {
            const nextDir =
              queuedCh != null && targetCh != null && queuedCh !== targetCh
                ? queuedCh > targetCh
                  ? 1
                  : -1
                : dir;
            const qCacheKey = makePreviewCacheKey(baseSig, queuedCh);
            const qCached = cache.get(qCacheKey);
            if (qCached) {
              inFlightPrevRef.current = null;
              setBusyPreview(false);
              lastPrev.current = { ...key, channel: queuedCh };
              setPreview(qCached);
              scheduleAdjacentPrefetch(queuedCh, nextDir);
            } else {
              startPreviewFetch(queuedCh, nextDir);
            }
          } else {
            inFlightPrevRef.current = null;
            setBusyPreview(false);
            scheduleAdjacentPrefetch(targetCh, dir);
          }
        })
        .catch((e) => {
          if (ctrl.signal.aborted || (e instanceof DOMException && e.name === "AbortError")) return;
          if (inFlightPrevRef.current?.ctrl === ctrl) {
            const queuedCh = queuedChannelRef.current;
            queuedChannelRef.current = undefined;
            if (queuedCh !== undefined && queuedCh !== targetCh) {
              startPreviewFetch(queuedCh, dir);
              return;
            }
            inFlightPrevRef.current = null;
            lastPrev.current = null;
            setBusyPreview(false);
            resultFailed("preview", e);
          }
        });
    };

    const channelOnly = !!last && sameExceptChannel(last, key);
    if (channelOnly) {
      // Launch the first scrub request immediately (0 ms) so continuous 60 Hz slider
      // drags never starve behind a resetting debounce timer; subsequent events while
      // in flight coalesce into `queuedChannelRef`.
      startPreviewFetch(activeChannel, stepDir);
      return;
    }
    const timer = window.setTimeout(
      () => startPreviewFetch(activeChannel, stepDir),
      DEBOUNCE.skyPreview,
    );
    return () => window.clearTimeout(timer);
  }, [coreRequest, coreId, activeChannel, tab, view, previewSize, zoom, centerL, centerM, noiseSeed, residuals, smearing, calibrationOn, calibration, correctPreview, requestPbCutoff, blocked, resultRequested, resultFailed, resultArrived]);

  // /api/psf + /api/uv — only while Array & PSF is visible (independent of activeChannel).
  useEffect(() => {
    if (!coreRequest || tab !== "array" || blocked) return;
    const last = lastAux.current;
    if (last && last.core === coreRequest) return;
    const timer = window.setTimeout(() => {
      const key = { core: coreRequest };
      lastAux.current = key;
      auxAbort.current?.abort();
      const ctrl = new AbortController();
      auxAbort.current = ctrl;
      resultRequested("aux");
      Promise.all([api.psf(coreRequest, ctrl.signal), api.uv(coreRequest, ctrl.signal)])
        .then(([pRes, uRes]) => {
          if (ctrl.signal.aborted || auxAbort.current !== ctrl) return;
          setPsf(pRes);
          setUv(uRes);
          resultArrived("aux");
        })
        .catch((e) => {
          if (ctrl.signal.aborted || (e instanceof DOMException && e.name === "AbortError")) return;
          if (lastAux.current === key) lastAux.current = null;
          if (auxAbort.current === ctrl) resultFailed("aux", e);
        });
    }, DEBOUNCE.arrayAux);
    return () => window.clearTimeout(timer);
  }, [coreRequest, tab, blocked, resultRequested, resultFailed, resultArrived]);

  const updateState = useCallback(
    (updater: (prev: PlannerState) => PlannerState, opts?: { resetFlags?: boolean }) => {
      setPlanHist((h) => {
        if (!h.present) return h;
        const prevSnap = h.present;
        const nextState = updater(prevSnap.state);
        const telChanged =
          nextState.config.telescope !== prevSnap.state.config.telescope ||
          nextState.config.telescope_version !== prevSnap.state.config.telescope_version;
        const nextFlagState: FlagState =
          opts?.resetFlags || telChanged
            ? { telescope: flagKeyFor(nextState.config), stations: NO_FLAGS }
            : prevSnap.flagState;
        if (nextState === prevSnap.state && nextFlagState === prevSnap.flagState) return h;
        const nextSnap: PlanSnapshot = { state: nextState, flagState: nextFlagState };
        const key = coalesceKeyForPlan(prevSnap, nextSnap);
        return {
          present: nextSnap,
          ...pushHistory(h, prevSnap, nextSnap, undefined, { key, now: performance.now() }),
        };
      });
    },
    [flagKeyFor],
  );

  const updateReceiver = useCallback((updater: (prev: PlannerState) => PlannerState) => {
    updateState((prev) => {
      const next = updateSefdForReceiver(prev, updater(prev), bands);
      if (next.config.telescope === prev.config.telescope &&
          next.config.telescope_version === prev.config.telescope_version) return next;
      const arr = findTelescope(telescopes, next.config.telescope, next.config.telescope_version ?? undefined);
      return { ...next, title: titleForTelescope(next.title, arr, telescopes) };
    });
  }, [updateState, bands, telescopes]);

  const setFlaggedStations = useCallback((next: number[]) => {
    setPlanHist((h) => {
      if (!h.present) return h;
      const prevSnap = h.present;
      const nextFlagState: FlagState = {
        telescope: prevSnap.flagState.telescope ?? telescopeName,
        stations: next.length ? next : NO_FLAGS,
      };
      const nextSnap: PlanSnapshot = { state: prevSnap.state, flagState: nextFlagState };
      return {
        present: nextSnap,
        ...pushHistory(h, prevSnap, nextSnap),
      };
    });
  }, [telescopeName]);

  /** Update (or strip) -minuv-l / -maxuv-l of the active pass, keeping every other WSClean flag. */
  const setUvCut = useCallback((minUvLambda: number | null, maxUvLambda: number | null) => {
    updateState((prev) => {
      const tag = prev.active_tag;
      const current = prev.extra_flags[tag] ?? "";
      const next = withUvCut(current, minUvLambda, maxUvLambda);
      return next === current ? prev : { ...prev, extra_flags: { ...prev.extra_flags, [tag]: next } };
    });
  }, [updateState]);

  // Stations without the selected band's receiver (e.g. MeerKAT dishes in SKA-MID Bands 3-5b).
  const obsFreqMhz = state?.config.observation.frequency_mhz ?? 0;
  const bandExcludedStations = useMemo(
    () => resolveBandExcluded(currentTel, obsFreqMhz, estimate),
    [currentTel, obsFreqMhz, estimate],
  );
  const activeStations = useMemo(() => {
    if (!currentTel) return null;
    const off = new Set([...flaggedStations, ...bandExcludedStations]);
    return currentTel.e.length - off.size;
  }, [currentTel, flaggedStations, bandExcludedStations]);

  // uv-range cut of the active pass, shared by the Array & PSF toolbar and the Imaging passes section.
  const activePassFlags = state ? state.extra_flags[state.active_tag] ?? "" : "";
  const uvCut = useMemo(() => parseUvCut(activePassFlags), [activePassFlags]);
  const activeBaselines = useMemo(() => {
    const off = new Set([...flaggedStations, ...bandExcludedStations]);
    return activeBaselineRange(currentTel, (i) => off.has(i));
  }, [currentTel, flaggedStations, bandExcludedStations]);
  const obsBwMhz = state?.config.observation.bandwidth_mhz ?? 0;
  const [uvBandLoMhz, uvBandHiMhz] =
    estimate?.grid.band_edges_mhz ?? [obsFreqMhz - obsBwMhz / 2, obsFreqMhz + obsBwMhz / 2];
  const uvRange = useUvRange({
    telescope: currentTel,
    bminM: activeBaselines?.bminM ?? uv?.bmin_m ?? currentTel?.bmin_m ?? 0,
    bmaxM: activeBaselines?.bmaxM ?? uv?.bmax_m ?? currentTel?.bmax_m ?? 0,
    bandLoMhz: uvBandLoMhz,
    bandHiMhz: uvBandHiMhz,
    uv,
    cut: uvCut,
  });
  const uvFreqMhz = estimate?.grid.mean_freq_mhz ?? obsFreqMhz;
  const uvLambdaM = uvFreqMhz > 0 ? 299792458 / (uvFreqMhz * 1e6) : 0;

  // What the results are for (telescope + observation), shown in the results rail and band.
  const planObservation = state?.config.observation;
  const planDump = state?.dump_time_s;
  const planInfo = useMemo<PlanInfo | null>(
    () =>
      planObservation
        ? { telescope: currentTel, activeStations, observation: planObservation, dumpTimeS: planDump }
        : null,
    [currentTel, activeStations, planObservation, planDump],
  );

  // Ref snapshot so memoized Header / SetupPanel / DetailsDrawer callbacks keep stable identities
  // across Sky Preview display, channel scrubbing, pan/zoom and tab switches.
  const cbDepsRef = useRef({
    state,
    baseRequest,
    coreRequest,
    sessionId,
    models,
    enabledModelIds,
    flaggedStations,
    presets,
    estimate,
    telescopes,
    demoCenter,
    noLayout,
    currentTel,
    geometryIssue,
  });
  cbDepsRef.current = {
    state,
    baseRequest,
    coreRequest,
    sessionId,
    models,
    enabledModelIds,
    flaggedStations,
    presets,
    estimate,
    telescopes,
    demoCenter,
    noLayout,
    currentTel,
    geometryIssue,
  };
  // What a saved session restores of the display (read by the export handler).
  const sessionUiRef = useRef<SessionUi | null>(null);
  sessionUiRef.current = {
    tab,
    view,
    pbCorrected,
    pbCutoff,
    channel: activeChannel,
    previewSize,
    zoom,
    centerL,
    centerM,
    noiseSeed,
    residuals,
    smearing,
    calibrationOn,
    calibration,
    skyDisplay,
    lineName,
    skyFluxUnit,
    showOH,
    arrayView,
    setup: setupUi,
  };

  /** Apply a whole display state (session import, Reset all). */
  const applySessionUi = useCallback((ui: SessionUi) => {
    setTab(ui.tab);
    setView(ui.view);
    setPbCorrected(ui.pbCorrected);
    setPbCutoff(ui.pbCutoff);
    setChannel(ui.channel);
    setPreviewSize(ui.previewSize);
    setZoom(ui.zoom);
    setCenterL(ui.centerL);
    setCenterM(ui.centerM);
    setNoiseSeed(ui.noiseSeed);
    setResiduals(ui.residuals);
    setSmearing(ui.smearing);
    setCalibrationOn(ui.calibrationOn);
    setCalibration(ui.calibration);
    setSkyDisplay(ui.skyDisplay);
    setLineName(ui.lineName);
    setSkyFluxUnit(ui.skyFluxUnit);
    setShowOH(ui.showOH);
    setArrayView(ui.arrayView);
    setSetupUi(ui.setup);
  }, []);

  /** Rebuild the sky models a session file lists, in the current server session: demos (centre,
   * enabled, moves), builder catalogues and the synthetic background (from its exact recipe).
   * Uploaded files and server paths are only referenced: one still loaded with the same name
   * is kept, the others are returned so the user can add them again. The model list is
   * refreshed once, at the end. */
  const rebuildModels = useCallback(async (saved: SavedModel[]): Promise<RebuiltModels> => {
    // What the server really has: nothing if the session ended, and then a new one is started.
    let sid = sessionRef.current;
    const current = sid ? (await api.listModels(sid)).models : [];
    if (!current.length) sid = null;
    const problems: string[] = [];
    const missing: MissingFile[] = [];
    const note = (what: string, e: unknown) =>
      problems.push(`${what}: ${e instanceof Error ? e.message : String(e)}`);

    // Uploaded / server-path models still in this session are reused when the file names match.
    const kept = new Map<SessionSkyModel, StoredModelInfo>();
    const used = new Set<string>();
    for (const ref of saved) {
      if (ref.origin !== "upload" && ref.origin !== "local") continue;
      const hit = current.find((m) =>
        !used.has(m.model_id) &&
        (m.origin === "upload" || m.origin === "local") &&
        m.name === ref.name &&
        (ref.origin !== "local" || !ref.path || m.source_path === ref.path));
      if (hit) {
        kept.set(ref, hit);
        used.add(hit.model_id);
      }
    }
    if (sid) {
      for (const m of current) {
        if (used.has(m.model_id)) continue;
        try {
          await api.deleteModel(m.model_id, sid);
        } catch {
          // already gone (e.g. replaced on the server): nothing to remove
        }
      }
    }

    const finish = async (modelId: string, enabled: boolean, movedTo: [number, number] | null, label: string) => {
      if (!sid) return;
      try {
        if (movedTo) {
          await api.moveModel(modelId, { session_id: sid, target_ra_deg: movedTo[0], target_dec_deg: movedTo[1] });
        }
        if (!enabled) await api.toggleModel(modelId, sid, false);
      } catch (e) {
        note(label, e);
      }
    };

    let demoCentre: [number, number] | null = null;
    let demosFailed = false;
    const savedDemoIds = new Set(saved.flatMap((m) => (m.origin === "demo" ? [m.model_id] : [])));
    for (const m of saved) {
      if (m.origin === "demo") {
        if (demosFailed) continue; // one note for the whole demo field
        if (!demoCentre) {
          try {
            const res = await api.loadDemos(sid, m.center[0], m.center[1]);
            sid = res.session_id;
            demoCentre = m.center;
            // Demos the saved session had deleted.
            for (const d of res.models) {
              if (!savedDemoIds.has(d.model_id)) await api.deleteModel(d.model_id, sid).catch(() => undefined);
            }
          } catch (e) {
            note("Demo sky models", e);
            demosFailed = true;
            continue;
          }
        }
        await finish(m.model_id, m.enabled, m.moved_to, m.model_id);
      } else if (m.origin === "builder") {
        try {
          const res = await api.upsertBuilderModel({
            session_id: sid,
            model_id: m.model_id ?? null,
            name: m.name,
            center_ra_deg: m.center[0],
            center_dec_deg: m.center[1],
            sources: m.sources,
          });
          sid = res.session_id;
          await finish(res.model.model_id, m.enabled, m.moved_to, m.name);
        } catch (e) {
          note(m.name, e);
        }
      } else if (m.origin === "background") {
        const r = m.recipe;
        try {
          const res = await api.generateBackgroundSources({
            session_id: sid,
            center_ra_deg: r.center_ra_deg,
            center_dec_deg: r.center_dec_deg,
            frequency_mhz: r.frequency_mhz,
            ...(r.pb_fwhm_deg != null ? { pb_fwhm_deg: r.pb_fwhm_deg } : {}),
            ...(r.pb_fraction != null ? { pb_fraction: r.pb_fraction } : {}),
            ...(r.field_diameter_deg != null ? { field_diameter_deg: r.field_diameter_deg } : {}),
            ...(r.n_sources != null ? { n_sources: r.n_sources } : {}),
            ...(r.density_per_deg2 != null ? { density_per_deg2: r.density_per_deg2 } : {}),
            extended_agn: r.extended_agn,
            seed: r.seed,
          });
          sid = res.session_id;
          if (res.model) await finish(res.model.model_id, m.enabled, m.moved_to, "Background sources");
        } catch (e) {
          note("Background sources", e);
        }
      } else {
        const hit = kept.get(m);
        if (hit && sid) {
          await placeModel(sid, hit, m).catch((e) => note(m.name, e));
        } else {
          const label = m.origin === "local" && m.path ? `${m.name} (${m.path})` : m.name;
          missing.push({ name: m.name, label, enabled: m.enabled, moved_to: m.moved_to, saved: m });
        }
      }
    }

    const models = sid ? (await api.listModels(sid)).models : [];
    setSessionId(sid);
    setModels(models);
    if (demoCentre) setDemoCenter(demoCentre);
    return { models, missing, problems };
  }, [setSessionId]);
  /** One rebuild at a time: requests that fail meanwhile wait for it instead of starting another. */
  const rebuilding = useRef<Promise<RebuiltModels> | null>(null);
  const rebuiltAt = useRef(-Infinity);
  const rebuildSessionModels = useCallback((saved: SavedModel[]): Promise<RebuiltModels> => {
    setRestoringModels(true);
    const run = rebuildModels(saved).finally(() => {
      rebuiltAt.current = performance.now();
      rebuilding.current = null;
      setRestoringModels(false);
    });
    rebuilding.current = run;
    return run;
  }, [rebuildModels]);

  /** The server lost this page's sky models (its session ended, or it was restarted): rebuild the
   * demo, builder and background models under the same IDs and name the files to load again. */
  const restoreModels = useCallback((): Promise<RebuiltModels> => {
    if (rebuilding.current) return rebuilding.current;
    const { models: listed, demoCenter: dc } = cbDepsRef.current;
    const saved = writeSessionModels(listed, dc).map((m, i): SavedModel =>
      m.origin === "builder" ? { ...m, model_id: listed[i].model_id } : m);
    // Files this plan was already waiting for are still missing.
    const waiting = (modelNoticeRef.current?.files ?? []).flatMap((f) => (f.saved ? [f.saved] : []));
    return rebuildSessionModels([...saved, ...waiting]).then((res) => {
      if (res.missing.length || res.problems.length) {
        setModelNotice({
          title: "Sky models lost.",
          intro: "The page's session ended on the server (idle for too long, or the server was restarted)." +
            (res.missing.length ? " Load these files again: " : ""),
          files: res.missing,
          tail: res.problems.length ? `Not restored: ${res.problems.join("; ")}.` : "",
        });
      }
      return res;
    });
  }, [rebuildSessionModels]);
  /** Restoring helps against this error. Not again right after a rebuild, which cannot have helped. */
  const canRestore = (e: unknown) =>
    e instanceof ApiError && e.sessionGone &&
    (rebuilding.current != null || performance.now() - rebuiltAt.current > 5000);
  restoreRef.current = (e, onError) => {
    if (!canRestore(e)) return false;
    restoreModels().catch(onError);
    return true;
  };

  /** Make a request on this page's session with its enabled models. If the server no longer has
   * them, restore them and ask once more. An export stops when files are missing after that. */
  const inSession = useCallback(async <T,>(
    call: (sid: string | null, modelIds: string[]) => Promise<T>,
    exporting = false,
  ): Promise<T> => {
    try {
      const res = await call(sessionRef.current, cbDepsRef.current.enabledModelIds);
      if (exporting) clearError("other"); // an earlier attempt's error
      return res;
    } catch (e) {
      if (!canRestore(e)) throw e;
      const { models: restored, missing } = await restoreModels();
      if (exporting && missing.length) {
        throw new Error(`Nothing was exported, because these sky models must be loaded again first: ${fileList(missing)}. To go without them, export again.`);
      }
      return call(sessionRef.current, restored.filter((m) => m.enabled).map((m) => m.model_id));
    }
  }, [restoreModels, clearError]);

  /** The user went back to the current target: a lookup still running must not change it. */
  const handleCancelResolve = useCallback(() => {
    resolveSeq.current++;
  }, []);
  const handleResolveTarget = useCallback(async (query: string, online = false) => {
    const trimmed = query.trim();
    const seq = ++resolveSeq.current;
    const centreBefore = cbDepsRef.current.state?.config.center;
    if (!trimmed) {
      updateState((prev) => ({
        ...prev,
        config: { ...prev.config, center: null },
      }));
      return null;
    }
    const res = await api.resolveName(trimmed, online);
    if (!res.resolved || !res.formatted) {
      const example = "RA/Dec (e.g. 10h00m00s -30d00m00s or 150.0 -30.0)";
      throw new Error(
        looksLikeCoordinates(trimmed) ? `“${trimmed}” is not a valid position. Enter ${example}.`
          : online ? `“${trimmed}” was not found online, or there is no connection. Enter ${example}.`
            : `“${trimmed}” is not one of the built-in names. Press Enter in Phase centre to look it up online, or enter ${example}.`,
      );
    }
    const formatted = res.formatted;
    // An online lookup can take seconds: a target chosen in the meantime stays.
    if (seq !== resolveSeq.current || cbDepsRef.current.state?.config.center !== centreBefore) return formatted;
    updateState((prev) => ({
      ...prev,
      config: { ...prev.config, center: formatted },
    }));
    return formatted;
  }, [updateState]);

  const handleSolveTime = useCallback(async (targetRmsJy: number, mode: SolveMode): Promise<SolveOutcome> => {
    const { baseRequest: bReq, coreRequest: cReq, noLayout: nl, currentTel: cTel, geometryIssue: gIssue } = cbDepsRef.current;
    if (!bReq || !cReq) return { ok: false, error: "The planner is still loading." };
    if (nl) {
      return { ok: false, error: `${cTel?.label ?? "This telescope"} has no station layout yet, so the duration cannot be solved.` };
    }
    if (gIssue) {
      return { ok: false, error: `Imaging pass “${gIssue.tag}” exceeds ${MAX_IMAGE_PX.toLocaleString()} px: fix its FoV or cell first.` };
    }
    const reqCore = cReq;
    try {
      const res = await inSession((sid, ids) =>
        api.solveTime({ ...bReq, session_id: sid, model_ids: ids, target_rms_jy: targetRmsJy, mode }));
      if (coreRequestRef.current !== reqCore) {
        return { ok: false, error: "Observation parameters changed while solving; try again." };
      }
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
      return { ok: true, durationS: res.duration_s, mode: effective, targetRmsJy, onSourceS: res.on_source_time_s,
        reachedRmsJy: res.reached_rms_jy, reached: res.reached };
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      return {
        ok: false,
        error: /known positive noise/i.test(msg)
          ? "Cannot solve: the current setup is noiseless. Enable SEFD noise in “6. Noise & engine”."
          : `Solve failed: ${msg}`,
      };
    }
  }, [updateState]);

  /** Zoom / pan of the sky preview: always applied (never gated on a successful preview);
   * non-finite values from a stale preview fall back to the phase centre. */
  const handleZoomPan = useCallback((z: number, l: number, m: number) => {
    const nz = Number.isFinite(z) ? Math.min(MAX_SKY_ZOOM, Math.max(MIN_SKY_ZOOM, z)) : 1;
    setZoom(nz);
    setCenterL(clampSkyPanDeg(l));
    setCenterM(clampSkyPanDeg(m));
  }, []);

  // Keep the pan centre inside the active pass when its FoV shrinks (e.g. Fix trims the FoV).
  const activeFovDeg = useMemo(() => {
    const p = state?.config.imaging.find((q) => q.tag === state.active_tag) ?? state?.config.imaging[0];
    if (!p) return null;
    if (p.fov_deg != null) return p.fov_deg;
    return p.cell_size_arcsec != null && p.pixels != null ? (p.cell_size_arcsec * p.pixels) / 3600 : null;
  }, [state]);
  useEffect(() => {
    if (activeFovDeg == null || !(activeFovDeg > 0)) return;
    const half = activeFovDeg / 2;
    setCenterL((l) => (Math.abs(l) > half ? 0 : l));
    setCenterM((m) => (Math.abs(m) > half ? 0 : m));
  }, [activeFovDeg]);

  const [fitsBusy, setFitsBusy] = useState(false);

  const resetSkyView = useCallback(() => {
    setZoom(1);
    setCenterL(0);
    setCenterM(0);
    setSkyDisplay((d) => ({ ...d, scaleMode: "auto", gain: 1, lock: null }));
  }, []);

  const handleDownloadPreviewFits = useCallback(async () => {
    if (!baseRequest || blocked || fitsBusy) return;
    setFitsBusy(true);
    try {
      const { blob, filename } = await inSession((sid, ids) => api.previewFits({
        ...baseRequest,
        session_id: sid,
        model_ids: ids,
        view,
        size: previewSize,
        zoom,
        center_l_deg: centerL,
        center_m_deg: centerM,
        seed: noiseSeed,
        residuals: residuals && view === "restored",
        smearing: smearing && observedView,
        calibration: calibrationOn && observedView ? calibration : null,
        pb_corrected: correctPreview,
        pb_cutoff: effectivePbCutoff,
      }), true);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (e) {
      showError("other", e);
    } finally {
      setFitsBusy(false);
    }
  }, [baseRequest, blocked, fitsBusy, view, previewSize, zoom, centerL, centerM, noiseSeed, residuals, smearing, calibrationOn, calibration, observedView, correctPreview, effectivePbCutoff, showError]);

  const handleResetAll = useCallback(async () => {
    const pre = cbDepsRef.current.presets;
    if (!pre) return;
    if (!window.confirm(
      "Reset the whole plan to the default worked example?\n\n" +
      "This restores telescope, spectral setup, target, imaging passes, noise, demo sky models " +
      "(uploaded models are removed), view, zoom and channel.",
    )) return;
    estAbort.current?.abort();
    prevAbort.current?.abort();
    auxAbort.current?.abort();
    forgetRequests();
    setRequestEpoch((n) => n + 1);
    resetState(pre.default_state, { telescope: flagKeyFor(pre.default_state.config), stations: NO_FLAGS });
    applySessionUi(DEFAULT_SESSION_UI);
    setBuilderTarget(null);
    setConfigDraft(null);
    setErrorBanner(null);
    setModelNotice(null);
    setResetKey((k) => k + 1);
    try {
      const res = await api.loadDemos(null, ...DEMO_CENTER);
      setSessionId(res.session_id);
      setModels(res.models);
      setDemoCenter(DEMO_CENTER);
    } catch (e) {
      setErrorBanner(e instanceof Error ? e.message : String(e));
    }
  }, [flagKeyFor, setErrorBanner, applySessionUi]);

  const applyModelResponse = useCallback((res: ModelResponse) => {
    setSessionId(res.session_id);
    if (res.models) {
      setModels(res.models);
      return;
    }
    setModels((prev) => {
      const idx = prev.findIndex((m) => m.model_id === res.model.model_id);
      if (idx >= 0) return prev.map((m, i) => (i === idx ? res.model : m));
      return [...prev, res.model];
    });
  }, []);

  /** Phase centre of the plan (deg): from the estimate, or from the Phase centre field when the
   * estimate failed. null when the plan has neither. */
  const planCentre = useCallback(async (): Promise<[number, number] | null> => {
    const { estimate: est, state: st } = cbDepsRef.current;
    if (est && Number.isFinite(est.center_ra_deg) && Number.isFinite(est.center_dec_deg)) {
      return [est.center_ra_deg, est.center_dec_deg];
    }
    const text = st?.config.center?.trim();
    if (!text) return null;
    const res = await api.resolveName(text, false);
    return res.resolved && res.ra_deg != null && res.dec_deg != null ? [res.ra_deg, res.dec_deg] : null;
  }, []);

  /** Add files, folders or server paths one after the other. The ones that fail are reported
   * together, by name. Returns whether all were added. */
  const addModels = useCallback(async <T,>(
    items: T[],
    nameOf: (item: T) => string,
    add: (item: T, sid: string | null, centre: [number, number] | null) => Promise<ModelResponse>,
  ): Promise<boolean> => {
    // Images, cubes and catalogues before the maps that belong to them, so that they pair.
    const isCompanion = (item: T) =>
      /(?:alpha|spidx|sp_idx|spectral[_-]?index|(?:[._-]tt1)$)/i.test(nameOf(item).replace(/\/+$/, ""));
    const ordered = [...items].sort((x, y) => Number(isCompanion(x)) - Number(isCompanion(y)));
    const centre = await planCentre().catch(() => null);
    const errors: string[] = [];
    const added = new Map<string, StoredModelInfo>();
    for (const item of ordered) {
      try {
        const res = await inSession((sid) => add(item, sid, centre));
        applyModelResponse(res);
        added.set(res.model.model_id, res.model);
      } catch (e) {
        const text = e instanceof Error ? e.message : String(e);
        const name = nameOf(item).split("/").pop() || nameOf(item);
        errors.push(text.includes(name) ? text : `${name}: ${text}`);
      }
    }
    // Files a restored session was waiting for go back to where they were saved.
    let waiting = modelNoticeRef.current?.files ?? [];
    for (const model of added.values()) {
      const file = waiting.find((f) => f.name === model.name);
      const sid = sessionRef.current;
      if (!file || !sid) continue;
      try {
        await placeModel(sid, model, file);
        waiting = waiting.filter((f) => f !== file);
      } catch (e) {
        errors.push(`${model.name}: ${e instanceof Error ? e.message : String(e)}`);
      }
    }
    if (waiting.length !== (modelNoticeRef.current?.files.length ?? 0) && sessionRef.current) {
      setModels((await api.listModels(sessionRef.current)).models);
      setModelNotice((n) => (n && (waiting.length || n.tail) ? { ...n, files: waiting } : null));
    }
    if (errors.length === 1) setErrorBanner(errors[0]);
    else if (errors.length) setErrorBanner(`${errors.length} of ${items.length} files were not added. ${errors.join(" ")}`);
    return !errors.length;
  }, [applyModelResponse, planCentre, inSession, setErrorBanner]);

  const handleUploadFiles = useCallback(async (files: File[], attachToId?: string) => {
    await addModels(files, (file) => file.name, (file, sessionId, centre) => api.uploadModel(file, {
      sessionId, attachToModelId: attachToId, centerRaDeg: centre?.[0], centerDecDeg: centre?.[1],
    }));
  }, [addModels]);

  const handleUploadDirectories = useCallback(async (
    dirBatches: Array<Array<{ file: File; relpath: string }>>,
    attachToId?: string,
  ) => {
    await addModels(
      dirBatches.filter((entries) => entries.length > 0),
      (entries) => entries[0].relpath.split("/")[0] || entries[0].file.name,
      (entries, sessionId, centre) => api.uploadModelDirectory(entries, {
        sessionId, attachToModelId: attachToId, centerRaDeg: centre?.[0], centerDecDeg: centre?.[1],
      }),
    );
  }, [addModels]);

  const handleAttachLocalPath = useCallback(async (rawPath: string, attachToId?: string): Promise<boolean> => {
    const paths = rawPath.split(/[\n,]+/).map((s) => s.trim()).filter(Boolean);
    if (!paths.length) return false;
    return addModels(paths, (path) => path, (path, session_id) =>
      api.attachLocalModel({ session_id, path, attach_to_model_id: attachToId ?? null }));
  }, [addModels]);

  const handleSaveBuilder = async (name: string, sources: InlineSourceInput[]) => {
    const editId = builderTarget && builderTarget !== "new" ? builderTarget.model_id : null;
    const [centerRa, centerDec] = (await planCentre()) ?? DEMO_CENTER;
    const res = await inSession((sid) => api.upsertBuilderModel({
      session_id: sid,
      model_id: editId,
      name,
      center_ra_deg: centerRa,
      center_dec_deg: centerDec,
      sources,
    }));
    setSessionId(res.session_id);
    setModels((prev) => {
      const idx = prev.findIndex((m) => m.model_id === res.model.model_id);
      if (idx >= 0) return prev.map((m, i) => (i === idx ? res.model : m));
      return [...prev, res.model];
    });
  };

  /** SKASim config only (.json). */
  const handleExportConfig = useCallback(async () => {
    const { state: st } = cbDepsRef.current;
    if (!st) return;
    try {
      const res = await inSession((sid, ids) => api.exportConfig(st.config, st.extra_flags, sid, ids, true, st.low_model), true);
      downloadTextFile(res.json, "skasim-plan.json", "application/json");
    } catch (e) {
      setErrorBanner(e instanceof Error ? e.message : String(e));
    }
  }, [setErrorBanner]);

  /** Run bundle (.zip): the config plus every sky-model file it references. Throws on failure. */
  const downloadBundle = useCallback(async (opts: { mergeCatalogues?: boolean; configText?: string } = {}) => {
    const { state: st } = cbDepsRef.current;
    if (!st) return;
    const blob = await inSession((sid, ids) => api.exportBundle({
      config: st.config,
      extra_flags: st.extra_flags,
      session_id: sid,
      model_ids: ids,
      merge_catalogues: opts.mergeCatalogues ?? true,
      low_model: st.low_model,
      config_text: opts.configText,
    }), true);
    downloadBlob(blob, "skasim-plan.zip");
  }, []);
  const handleExportBundle = useCallback(async () => {
    try {
      await downloadBundle();
    } catch (e) {
      setErrorBanner(e instanceof Error ? e.message : String(e));
    }
  }, [downloadBundle, setErrorBanner]);

  const handleExportSummary = useCallback(async (format: "markdown" | "json") => {
    const { baseRequest: bReq, state: st } = cbDepsRef.current;
    if (!bReq) return;
    try {
      const txt = await inSession((sid, ids) =>
        api.exportSummary({ ...bReq, session_id: sid, model_ids: ids, title: st?.title, format }), true);
      downloadTextFile(
        txt,
        format === "markdown" ? "observation-summary.md" : "observation-summary.json",
        format === "markdown" ? "text/markdown" : "application/json",
      );
    } catch (e) {
      showError("other", e);
    }
  }, [showError]);

  /** wsclean_commands.sh: the WSClean command SKASim runs for each imaging pass. */
  const handleExportWsclean = useCallback(async () => {
    const { baseRequest: bReq, state: st } = cbDepsRef.current;
    if (!bReq) return;
    try {
      const res = await inSession((sid, ids) =>
        api.wscleanCommands({ ...bReq, session_id: sid, model_ids: ids, title: st?.title }), true);
      downloadTextFile(res.script, res.filename, "text/x-shellscript");
    } catch (e) {
      showError("other", e);
    }
  }, [showError]);

  const handleExportSession = useCallback(async () => {
    const { state: st, flaggedStations: fSt, models: ms, demoCenter: dc } = cbDepsRef.current;
    const ui = sessionUiRef.current;
    if (!st || !ui) return;
    try {
      const res = await api.exportSession({
        state: { ...st, flagged_stations: fSt } as unknown as Record<string, unknown>,
        ui: writeSessionUi(ui),
        sky_models: writeSessionModels(ms, dc),
      });
      downloadTextFile(res.json, "skasim-planner-session.json", "application/json");
    } catch (e) {
      showError("other", e);
    }
  }, [showError]);

  const applyImportedConfig = useCallback(async (
    payload:
      | string
      | { raw_json?: string; filename?: string; config_path?: string; session_id?: string | null },
  ) => {
    const sid = cbDepsRef.current.sessionId;
    const reqPayload =
      typeof payload === "string"
        ? { raw_json: payload, session_id: sid }
        : { session_id: sid, ...payload };
    const res = await api.importConfig(reqPayload);
    rebuiltAt.current = performance.now(); // a late request on the replaced session needs no rebuild
    const rawTitle = (res.config as { title?: string }).title;
    const baseConfig = editableConfig(res.config);
    if (res.session_id != null) {
      setSessionId(res.session_id);
      setModels(res.models ?? []);
    } else {
      setModels((prev) => prev.filter((m) => !m.demo));
    }
    clearError("other");
    setConfigDraft(null);
    const lost = res.models_not_loaded ?? [];
    setModelNotice(lost.length ? {
      title: "Sky models not loaded.",
      intro: "An exported config keeps its own model list until you add a sky model here. The config names: ",
      files: lost.map((m) => ({
        name: m.name.split("/").pop() || m.name, label: `${m.name} (${m.reason})`, enabled: true,
      })),
      tail: "",
    } : null);
    setChannel(null);
    resetSkyView();
    const { config, extraFlags: cleanedFlags } = withSyncedWscleanFlags(baseConfig, res.extra_flags);
    updateState(
      (prev) => ({
        ...prev,
        title: rawTitle || prev.title,
        dump_time_s: res.dump_time_s ?? DEFAULT_DUMP_S,
        active_tag: config.imaging[0].tag,
        config,
        extra_flags: cleanedFlags,
      }),
      { resetFlags: true },
    );
    return res.checks;
  }, [resetSkyView, updateState, clearError]);

  /** Config editor: apply an edited SKASim JSON to the current plan. Unlike a config import it
   * keeps the session's sky models, station flags, active pass, channel and sky view. */
  const applyConfigEdits = useCallback(async (raw: string) => {
    const res = await api.importConfig({ raw_json: raw, parse_only: true });
    const { config, extraFlags } = withSyncedWscleanFlags(editableConfig(res.config), res.extra_flags);
    updateState((prev) => {
      const keepLofarVer =
        config.telescope.toUpperCase() === "LOFAR" &&
        !config.telescope_version &&
        prev.config.telescope.toUpperCase() === "LOFAR" &&
        prev.config.telescope_version;
      return {
        ...prev,
        dump_time_s: res.dump_time_s ?? prev.dump_time_s,
        active_tag: config.imaging.some((p) => p.tag === prev.active_tag)
          ? prev.active_tag
          : config.imaging[0].tag,
        config: {
          ...config,
          ...(keepLofarVer ? { telescope_version: prev.config.telescope_version } : {}),
          models: prev.config.models,
        },
        extra_flags: extraFlags,
      };
    });
    return res.checks;
  }, [updateState]);

  /** Restore a saved planner session (throws on failure). The plan and the whole display are
   * applied in one batch, then the sky models are rebuilt. */
  const importSessionText = useCallback(async (txt: string) => {
    const res = await api.importSession(txt);
    const { flagged_stations: savedFlags, ...saved } = res.state;
    const config = editableConfig(saved.config);
    const ui = readSessionUi(res.ui);
    const telKey = flagKeyFor(config);
    // The imported centre, telescope and band are not "changes": keep the imported zooms.
    centreResetKey.current = config.center ?? "";
    layoutResetKey.current = telKey ?? "";
    uvResetKey.current = uvZoomKey(telKey, config.observation);
    resetState(
      {
        ...saved,
        beam_model: saved.beam_model === "skasim" ? "skasim" : "physical",
        track_mode: saved.track_mode && saved.track_mode !== "explicit_start" ? saved.track_mode : "centred",
        dump_time_s: saved.dump_time_s ?? DEFAULT_DUMP_S,
        config,
        active_tag: config.imaging.some((pass) => pass.tag === saved.active_tag)
          ? saved.active_tag : config.imaging[0].tag,
      },
      {
        telescope: telKey,
        stations: Array.isArray(savedFlags) ? savedFlags.filter((i) => Number.isInteger(i) && i >= 0) : NO_FLAGS,
      },
    );
    applySessionUi(ui);
    setBuilderTarget(null);
    setConfigDraft(null);
    setModelNotice(null);
    clearError("other");
    // Version-1 files never listed models: keep the current ones.
    if (res.sky_models == null) return;
    const { missing, problems } = await rebuildSessionModels(readSessionModels(res.sky_models));
    setModelNotice(missing.length || problems.length ? {
      title: "Session restored.",
      intro: missing.length
        ? "Add these sky models again (a session file names uploaded files and server paths but does not contain them): "
        : "",
      files: missing,
      tail: problems.length ? `Not restored: ${problems.join("; ")}.` : "",
    } : null);
  }, [flagKeyFor, applySessionUi, rebuildSessionModels, centreResetKey, layoutResetKey, uvResetKey, clearError]);

  // After a reload: the plan this tab had. If it cannot be opened, the default plan.
  useEffect(() => {
    if (!reopening || !telescopes.length) return;
    let active = true;
    importSessionText(reopening.text)
      .catch(async (e) => {
        forgetReloadedPlan();
        const res = await api.loadDemos(null, ...DEMO_CENTER);
        if (!active) return;
        setSessionId(res.session_id);
        setModels(res.models);
        resetState(cbDepsRef.current.presets!.default_state);
        setErrorBanner(`The plan of this tab could not be opened again: ${e instanceof Error ? e.message : String(e)}`);
      })
      .catch((e) => active && setErrorBanner(e instanceof Error ? e.message : String(e)))
      .finally(() => active && setReopening(null));
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reopening, telescopes]);

  useEffect(() => {
    if (sessionId) void holdSession(sessionId);
  }, [sessionId]);

  const keepCurrentPlan = useCallback(() => {
    const { state: st, flaggedStations: fSt, models: ms, demoCenter: dc, presets: pre } = cbDepsRef.current;
    const ui = sessionUiRef.current;
    if (!st || !ui) return;
    const changed = !sameJson(st.config, pre?.default_state.config) || st.title !== pre?.default_state.title ||
      ms.some((m) => !m.demo);
    keepPlan({
      sessionId: sessionRef.current,
      title: st.title,
      savedAt: Date.now(),
      text: JSON.stringify({
        format: "skasim-planner-session",
        format_version: SESSION_FORMAT_VERSION,
        state: { ...st, flagged_stations: fSt },
        ui: writeSessionUi(ui),
        sky_models: [
          ...writeSessionModels(ms, dc),
          ...(modelNoticeRef.current?.files ?? []).flatMap((f) => (f.saved ? [f.saved] : [])),
        ],
      }),
    }, changed);
  }, []);
  // Shortly after every change of the plan, and with the final view when the page goes away.
  useEffect(() => {
    if (!state || reopening) return;
    const timer = window.setTimeout(keepCurrentPlan, 500);
    window.addEventListener("pagehide", keepCurrentPlan);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("pagehide", keepCurrentPlan);
    };
  }, [state, flaggedStations, models, modelNotice, sessionId, reopening, keepCurrentPlan]);

  const openOfferedPlan = async (plan: SavedPlan) => {
    setOfferedPlan(null);
    // Its uploaded files, if the server still has them and the plan is not open in another tab.
    const kept = await takeSession(plan.sessionId);
    if (kept) setSessionId(kept);
    try {
      await importSessionText(plan.text);
    } catch (e) {
      showError("other", e);
    }
  };

  /** Open a planner session or a SKASim config, telling them apart by the session envelope. */
  const openPlannerFile = useCallback(async (file: File): Promise<{ kind: "session" | "config"; checks: DiagnosticCheck[] }> => {
    const txt = await file.text();
    let isSession = false;
    try {
      isSession = (JSON.parse(txt) as { format?: unknown })?.format === "skasim-planner-session";
    } catch {
      throw new Error(`${file.name} is not valid JSON.`);
    }
    if (isSession) {
      await importSessionText(txt);
      return { kind: "session", checks: [] };
    }
    const checks = await applyImportedConfig({ raw_json: txt, filename: file.name, session_id: cbDepsRef.current.sessionId });
    return { kind: "config", checks };
  }, [applyImportedConfig, importSessionText]);
  const handleOpenFile = useCallback(async (file: File) => {
    try {
      await openPlannerFile(file);
    } catch (e) {
      setErrorBanner(e instanceof Error ? e.message : String(e));
    }
  }, [openPlannerFile, setErrorBanner]);

  /** Move the demo sky models to another field (user models are kept). */
  const recentreDemos = useCallback(async ([ra, dec]: [number, number]) => {
    const dc = cbDepsRef.current.demoCenter;
    if (Math.abs(dc[0] - ra) < 1e-6 && Math.abs(dc[1] - dec) < 1e-6) return;
    const before = new Map(cbDepsRef.current.models.filter((m) => m.demo).map((m) => [m.model_id, m]));
    if (!before.size) return;
    try {
      const res = await inSession((sid) => api.loadDemos(sid, ra, dec));
      setSessionId(res.session_id);
      // The server adds the whole demo field: demos the user deleted or switched off stay so.
      const demos: StoredModelInfo[] = [];
      for (const demo of res.models) {
        const old = before.get(demo.model_id);
        if (!old) await api.deleteModel(demo.model_id, res.session_id).catch(() => undefined);
        else demos.push(old.enabled ? demo : (await api.toggleModel(demo.model_id, res.session_id, false)).model);
      }
      setModels((prev) => [...prev.filter((m) => !m.demo), ...demos]);
      setDemoCenter([ra, dec]);
    } catch (e) {
      setErrorBanner(e instanceof Error ? e.message : String(e));
    }
  }, [setErrorBanner]);

  const applyQuickPreset = useCallback((kind: QuickPresetKind) => {
    const { presets: pre, telescopes: tels } = cbDepsRef.current;
    if (!pre) return;
    if (kind === "mid_hi") {
      updateState(() => pre.hi_state ?? pre.default_state, { resetFlags: true });
      setChannel(null);
      setZoom(1);
      setCenterL(0);
      setCenterM(0);
      void recentreDemos(DEMO_CENTER);
      return;
    }
    if (kind === "meerkat_l") {
      const tel = findTelescope(tels, "MeerKAT");
      updateState((prev) => ({
        ...prev,
        title: QUICK_SETUP_TITLES.meerkat,
        active_tag: "cont",
        extra_flags: { cont: "" },
        config: {
          ...prev.config,
          telescope: tel?.name ?? "MeerKAT",
          telescope_version: tel?.telescope_version ?? null,
          observation: {
            frequency_mhz: 1284,
            bandwidth_mhz: 856,
            n_channels: 64,
            channel_width_mhz: null,
            observation_time_s: 14400,
          },
          rms: false,
          noise_rms_start: null,
          noise_rms_end: null,
          noise_injection: {
            enabled: true,
            sefd_file: tel?.default_sefd_file ?? "data/sefd/meerkat-sefd-Lband.json",
            eta_c: 0.88,
          },
          imaging: [
            {
              tag: "cont",
              imager: "wsclean",
              spectral_mode: "continuum",
              fov_deg: 1.2,
              pixels: 4096,
              robust: 0.0,
              clean_iterations: 10000,
            },
          ],
        },
      }), { resetFlags: true });
      return;
    }
    if (kind === "vla_a") {
      const tel = findTelescope(tels, "VLA", "a");
      updateState((prev) => ({
        ...prev,
        title: QUICK_SETUP_TITLES.vlaA,
        active_tag: "cont",
        extra_flags: { cont: "" },
        config: {
          ...prev.config,
          telescope: tel?.name ?? "VLA",
          telescope_version: tel?.telescope_version ?? "a",
          // Equatorial field: transits at ~58° from the VLA site (+34.1°).
          center: COSMOS_CENTER,
          observation: {
            frequency_mhz: 1500,
            bandwidth_mhz: 1000,
            n_channels: 64,
            channel_width_mhz: null,
            observation_time_s: 14400,
          },
          rms: false,
          noise_rms_start: null,
          noise_rms_end: null,
          noise_injection: {
            enabled: true,
            sefd_file: tel?.default_sefd_file ?? "data/sefd/vla-sefd-Lband.json",
            eta_c: 0.88,
          },
          imaging: [
            {
              tag: "cont",
              imager: "wsclean",
              spectral_mode: "continuum",
              fov_deg: 0.5,
              pixels: 8192,
              robust: 0.0,
              clean_iterations: 10000,
            },
          ],
        },
      }), { resetFlags: true });
      void recentreDemos(COSMOS_RADEC);
      return;
    }
    if (kind === "mid_cont") {
      updateState((prev) => ({
        ...prev,
        title: QUICK_SETUP_TITLES.midAA2,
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
      }), { resetFlags: true });
      return;
    }
    updateState((prev) => ({
      ...prev,
      low_model: "braun2019_anchored",
      title: QUICK_SETUP_TITLES.lowAAstar,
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
    }), { resetFlags: true });
  }, [recentreDemos, updateState]);

  const handleTitleChange = useCallback((t: string) => updateState((p) => ({ ...p, title: t })), [updateState]);
  const handleToggleRail = useCallback(() => setRailOpen((o) => !o), []);
  const handleShowRail = useCallback(() => setRailOpen(true), []);
  const handleShowChecksInRail = useCallback(() => setChecksPing((n) => n + 1), []);
  const handleTabChange = useCallback((id: string) => setTab(id as TabId), []);
  const handleSelectPass = useCallback((tag: string) => {
    setSkyDisplay((d) => (d.lock ? { ...d, lock: null } : d));
    updateState((prev) => (prev.active_tag === tag ? prev : { ...prev, active_tag: tag }));
  }, [updateState]);
  const handleToggleTheme = useCallback(() => setTheme((t) => (t === "light" ? "dark" : "light")), []);
  const handleToggleProvText = useCallback(() => setShowProvText((v) => !v), []);
  const handleExportConfigClick = useCallback(() => void handleExportConfig(), [handleExportConfig]);
  const handleExportBundleClick = useCallback(() => void handleExportBundle(), [handleExportBundle]);
  const handleOpenFileClick = useCallback((f: File) => void handleOpenFile(f), [handleOpenFile]);
  const handleExportSummaryMd = useCallback(() => void handleExportSummary("markdown"), [handleExportSummary]);
  const handleExportSummaryJson = useCallback(() => void handleExportSummary("json"), [handleExportSummary]);
  const handleExportSessionClick = useCallback(() => void handleExportSession(), [handleExportSession]);
  const handleExportWscleanClick = useCallback(() => void handleExportWsclean(), [handleExportWsclean]);
  const handleResetAllClick = useCallback(() => void handleResetAll(), [handleResetAll]);

  const handleToggleModel = useCallback(async (mid: string, enabled: boolean) => {
    try {
      const res = await inSession((sid) => api.toggleModel(mid, sid!, enabled));
      setModels((prev) => prev.map((m) => (m.model_id === mid ? res.model : m)));
    } catch (e) {
      showError("other", e);
    }
  }, [showError]);

  // Errors propagate to the Sky models section (SetupPanel shows them next to the rows).
  const handleMoveModel = useCallback(async (mid: string, center: string | null) => {
    const centerStr = center?.trim();
    const target = centerStr ? null : await planCentre();
    if (!centerStr && !target) throw new Error("Model not moved: enter a Phase centre (RA/Dec) first.");
    const res = await inSession((sid) => api.moveModel(mid, {
      session_id: sid!,
      ...(target ? { target_ra_deg: target[0], target_dec_deg: target[1] } : { center: centerStr }),
    }));
    setModels((prev) => prev.map((m) => (m.model_id === mid ? res.model : m)));
  }, [planCentre]);

  const handleRestoreModel = useCallback(async (mid: string) => {
    const centre = await planCentre();
    const res = await inSession((sid) => api.moveModel(mid, {
      session_id: sid!,
      restore: true,
      center_ra_deg: centre?.[0],
      center_dec_deg: centre?.[1],
    }));
    setModels((prev) => prev.map((m) => (m.model_id === mid ? res.model : m)));
  }, [planCentre]);

  const handleDeleteModel = useCallback(async (mid: string) => {
    // Off the list first, so that no request names a model the server is deleting.
    const before = cbDepsRef.current.models;
    setModels((prev) => prev.filter((m) => m.model_id !== mid));
    try {
      await api.deleteModel(mid, sessionRef.current!);
    } catch (e) {
      if (e instanceof ApiError && (e.sessionGone || e.status === 404)) return; // gone already
      setModels(before);
      showError("other", e);
    }
  }, [showError]);

  const handleOpenBuilder = useCallback((m?: StoredModelInfo) => setBuilderTarget(m ?? "new"), []);
  const handleAddDemoField = useCallback(async (center: string | null): Promise<string | null> => {
    const { state: curState } = cbDepsRef.current;
    const centerStr = center?.trim();
    // An empty Phase centre is resolved by the backend from the current config (centre of the
    // non-demo models), never from a possibly stale estimate of an earlier target.
    const res = await inSession((sid) => centerStr
      ? api.loadDemos(sid, undefined, undefined, centerStr)
      : api.loadDemos(sid, undefined, undefined, null, curState ? { ...curState.config, center: null } : undefined));
    const note = res.fallback_center
      ? "Phase centre is empty — placed demo field at RA 150°, Dec −30°."
      : null;
    setSessionId(res.session_id);
    setModels((prev) => [...prev.filter((m) => !m.demo), ...res.models]);
    setDemoCenter([res.center_ra_deg, res.center_dec_deg]);
    return note;
  }, []);
  const handleAddBackgroundSources = useCallback(
    async (opts: {
      extended_agn: boolean;
      pb_fraction?: number;
      field_diameter_deg?: number;
      density_per_deg2: number;
      seed: number;
      center?: string | null;
    }): Promise<BackgroundSourcesSummary | null> => {
      const { state: curState, flaggedStations: flags } = cbDepsRef.current;
      if (!curState) return null;
      const cfg =
        opts.center !== undefined
          ? { ...curState.config, center: opts.center }
          : curState.config;
      const res = await inSession((sid) => api.generateBackgroundSources({
        session_id: sid,
        ...(opts.field_diameter_deg != null
          ? { field_diameter_deg: opts.field_diameter_deg }
          : { pb_fraction: opts.pb_fraction ?? 2.0 }),
        density_per_deg2: opts.density_per_deg2,
        seed: opts.seed,
        extended_agn: opts.extended_agn,
        config: cfg,
        track_mode: curState.track_mode,
        beam_model: curState.beam_model ?? "physical",
        flagged_stations: flags,
        low_model: curState.low_model,
        min_el_deg: curState.min_el_deg,
      }));
      setSessionId(res.session_id);
      setModels((prev) => {
        if (!res.model) {
          return prev.filter((m) => m.model_id !== "synthetic_background");
        }
        const nextModel = res.model;
        const exists = prev.some((m) => m.model_id === nextModel.model_id);
        return exists
          ? prev.map((m) => (m.model_id === nextModel.model_id ? nextModel : m))
          : [...prev, nextModel];
      });
      return res.summary;
    },
    [],
  );
  const handleRecenterSky = useCallback(() => {
    setZoom(1.0);
    setCenterL(0.0);
    setCenterM(0.0);
  }, []);

  const handleFocusField = useCallback((field: string | null) => {
    if (!field) return;
    const leaf = field.split(".").at(-1) ?? field;
    const root = field.split(/[.\[]/, 1)[0];
    const section = checkSections[leaf] ?? checkSections[root];
    if (!section) return;
    if (field === "start_time" || field === "observation.start_time") setTab("beam");
    const passIndex = field.match(/^imaging\[(\d+)\]/)?.[1];
    if (passIndex != null) {
      const tag = cbDepsRef.current.state?.config.imaging[Number(passIndex)]?.tag;
      if (tag) updateState((prev) => ({ ...prev, active_tag: tag }));
    }
    setFocusedSection({ section, field });
    window.clearTimeout(focusTimer.current);
    focusTimer.current = window.setTimeout(() => setFocusedSection(null), 1800);
  }, [updateState]);

  // No estimate because the target is too low for this telescope: what the user could change.
  const [tooLow, setTooLow] = useState<LowTarget | null>(null);
  const siteLat = currentTel?.lat_deg;
  const minElDeg = state?.min_el_deg;
  useEffect(() => {
    setTooLow(null);
    if (failures.estimate == null || siteLat == null || minElDeg == null) return;
    let active = true;
    planCentre()
      .then((centre) => active && setTooLow(centre && lowTarget(siteLat, centre, minElDeg)))
      .catch(() => undefined); // the position itself is the problem, and the banner says so
    return () => {
      active = false;
    };
  }, [failures.estimate, siteLat, minElDeg, state?.config.center, planCentre]);
  /** Same right ascension, a declination this telescope can see. The demo field goes with it. */
  const moveTarget = (target: LowTarget) => {
    updateState((prev) => ({
      ...prev,
      config: { ...prev.config, center: fmtSkasimCenter(target.raDeg, target.decDeg) },
    }));
    void recentreDemos([target.raDeg, target.decDeg]);
  };

  if (!state || reopening) {
    return (
      <div className="app-loading">
        <img src="/skasim-logo.png" alt="SKASim" className="app-loading-logo" />
        {errorBanner ? (
          <>
            <p>The planner could not be loaded.</p>
            <p className="badge-err" role="alert">{errorBanner}</p>
            <button
              className="btn btn-primary"
              onClick={() => {
                setErrorBanner(null);
                setBootAttempt((n) => n + 1);
              }}
            >
              Try again
            </button>
          </>
        ) : (
          <p role="status">Loading the planner…</p>
        )}
      </div>
    );
  }

  const activePass =
    state.config.imaging.find((p) => p.tag === state.active_tag) ?? state.config.imaging[0];
  const uvCutDisabledReason =
    activePass?.imager === "oskar-dirty"
      ? "uv-range cuts are WSClean flags: switch the active pass to WSClean to use them"
      : null;
  const siteLabel = currentTel
    ? `${observatoryOf(currentTel)} (lat ${currentTel.lat_deg >= 0 ? "+" : "−"}${Math.abs(currentTel.lat_deg).toFixed(1)}°)`
    : undefined;

  // Results on screen always belong to the plan next to them. While requests are paused the last
  // ones do not, so nothing is shown but the reason.
  const shownEstimate = blocked ? null : estimate;
  const pausedNote = noLayout
    ? "No station layout for this telescope."
    : geometryIssue
      ? `Paused: imaging pass “${geometryIssue.tag}” needs too many pixels.`
      : null;
  const missingNote = (kind: ResultKind) => pausedNote ?? failures[kind] ?? "Computing…";
  const syncStatus: SyncStatus =
    busyEstimate || busyPreview || restoringModels
      ? "busy"
      : blocked || failures.estimate != null ||
          (tab === "sky" && failures.preview != null) || (tab === "array" && failures.aux != null)
        ? "failed"
        : "ok";

  return (
    <div className="app-shell">
      <Header
        title={state.title}
        onTitleChange={handleTitleChange}
        estimate={shownEstimate}
        missing={missingNote("estimate")}
        tabs={TABS}
        activeTab={tab}
        onTabChange={handleTabChange}
        sync={syncStatus}
        railOpen={railOpen}
        onToggleRail={handleToggleRail}
        onShowChecksInRail={handleShowChecksInRail}
        onFocusField={handleFocusField}
        theme={theme}
        onToggleTheme={handleToggleTheme}
        showProvText={showProvText}
        onToggleProvText={handleToggleProvText}
        onExportBundle={handleExportBundleClick}
        onExportConfig={handleExportConfigClick}
        onExportSummaryMd={handleExportSummaryMd}
        onExportSummaryJson={handleExportSummaryJson}
        onExportSession={handleExportSessionClick}
        onExportWsclean={handleExportWscleanClick}
        onOpenFile={handleOpenFileClick}
        onResetAll={handleResetAllClick}
        canUndo={canUndo}
        canRedo={canRedo}
        onUndo={handleUndo}
        onRedo={handleRedo}
      />

      <div
        className={`app-body ${railOpen ? "rail-open" : ""} ${resizing ? "resizing" : ""}`}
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
          onChange={updateState}
          onResolveTarget={handleResolveTarget}
          onCancelResolve={handleCancelResolve}
          onSolveTime={handleSolveTime}
          onUploadFiles={handleUploadFiles}
          onUploadDirectories={handleUploadDirectories}
          onAttachLocalPath={handleAttachLocalPath}
          onToggleModel={handleToggleModel}
          onMoveModel={handleMoveModel}
          onRestoreModel={handleRestoreModel}
          onDeleteModel={handleDeleteModel}
          onAddDemoField={handleAddDemoField}
          onAddBackgroundSources={handleAddBackgroundSources}
          onOpenBuilder={handleOpenBuilder}
          onApplyQuickPreset={applyQuickPreset}
          onRecenterSky={handleRecenterSky}
          flaggedStations={flaggedStations}
          onFlaggedChange={setFlaggedStations}
          activeStations={activeStations}
          bandExcludedCount={bandExcludedStations.length}
          uvRange={uvRange}
          uvCut={uvCut}
          uvLambdaM={uvLambdaM}
          onUvCutChange={setUvCut}
          uvCutDisabledReason={uvCutDisabledReason}
          smearing={smearing}
          onSmearingChange={setSmearing}
          residuals={residuals}
          onResidualsChange={setResiduals}
          calibration={calibration}
          onCalibrationChange={setCalibration}
          calibrationOn={calibrationOn}
          onCalibrationToggle={setCalibrationOn}
          previewMeta={preview?.meta ?? null}
          previewView={view}
          busyPreview={busyPreview}
          setupUi={setupUi}
          onSetupUiChange={handleSetupUiChange}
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
          {!railOpen && (
            <ResultsBand
              estimate={shownEstimate}
              siteLabel={siteLabel}
              plan={planInfo!}
              showProvText={showProvText}
              onShowAll={handleShowRail}
            />
          )}

          {errorBanner && (
            <div className="error-banner" role="alert">
              <span>{errorBanner}</span>
              {canRetry && (
                <button
                  className="btn btn-sm"
                  onClick={() => {
                    clearError();
                    setRequestEpoch((n) => n + 1);
                  }}
                >
                  Try again
                </button>
              )}
              {tooLow && errorSource.current !== "other" && (
                <>
                  <button
                    className="btn btn-sm btn-primary"
                    title="Same right ascension; at this declination the target reaches 60° elevation here"
                    onClick={() => moveTarget(tooLow)}
                  >
                    Move target to Dec {tooLow.decDeg < 0 ? "−" : "+"}{Math.abs(tooLow.decDeg)}°
                  </button>
                  {tooLow.minElDeg != null && (
                    <button
                      className="btn btn-sm"
                      onClick={() => updateState((prev) => ({ ...prev, min_el_deg: tooLow.minElDeg! }))}
                    >
                      Observe down to {tooLow.minElDeg}°
                    </button>
                  )}
                </>
              )}
              <button className="btn btn-sm" onClick={() => clearError()}>
                Dismiss
              </button>
            </div>
          )}

          {offeredPlan && (
            <div className="info-banner" role="status" data-testid="last-plan">
              <span>
                <b>Your last plan is still here:</b> “{offeredPlan.title}”, {new Date(offeredPlan.savedAt).toLocaleString([], {
                  day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit",
                })}.
              </span>
              <button className="btn btn-sm btn-primary" onClick={() => void openOfferedPlan(offeredPlan)}>
                Open it
              </button>
              <button className="btn btn-sm" onClick={() => setOfferedPlan(null)}>
                Dismiss
              </button>
            </div>
          )}

          {modelNotice && (
            <div className="info-banner" role="status" data-testid="session-import-notice">
              <span>
                <b>{modelNotice.title}</b> {modelNotice.intro}
                {modelNotice.files.length > 0 && `${fileList(modelNotice.files)}. `}{modelNotice.tail}
              </span>
              <button className="btn btn-sm" onClick={() => setFocusedSection({ section: "models", field: "models" })}>
                Sky models…
              </button>
              <button className="btn btn-sm" onClick={() => setModelNotice(null)}>
                Dismiss
              </button>
            </div>
          )}

          {noLayout && currentTel && (
            <div className="info-banner" role="status">
              <span>
                <b>{currentTel.label} has no station layout yet.</b>{" "}
                {currentTel.missing_layout_reason ??
                  "SKASim knows this telescope, but no OSKAR .tm station layout is installed."}{" "}
                Estimates, previews, PSF and uv coverage resume as soon as a layout is available
                (supply one with <code>--tm-dir</code> / <code>SKASIM_TM_DIR</code>), or pick another telescope.
              </span>
              <button className="btn btn-sm" onClick={() => setFocusedSection({ section: "telescope", field: "telescope" })}>
                Telescope…
              </button>
            </div>
          )}

          {!noLayout && geometryIssue && (
            <div className="info-banner" role="status">
              <span>
                <b>Imaging pass “{geometryIssue.tag}” needs {geometryIssue.pixels.toLocaleString()} px</b>{" "}
                (SKASim allows at most {MAX_IMAGE_PX.toLocaleString()}). Reduce its FoV or enlarge the cell —{" "}
                <i>Fix (Cell = PSF/5)</i> trims the FoV automatically. Updates resume once the geometry fits.
              </span>
              <button
                className="btn btn-sm"
                onClick={() => {
                  updateState((prev) => (prev.active_tag === geometryIssue.tag ? prev : { ...prev, active_tag: geometryIssue.tag }));
                  setFocusedSection({ section: "imaging", field: "fov_deg" });
                }}
              >
                Edit pass…
              </button>
            </div>
          )}

          <div className={`tab-content tab-${tab}`}>
            {tab === "sky" && (
              <SkyPreviewTab
                preview={blocked ? null : preview}
                missing={missingNote("preview")}
                busy={busyPreview}
                imagingPasses={state.config.imaging}
                activeTag={state.active_tag}
                extraFlags={state.extra_flags}
                onSelectPass={handleSelectPass}
                view={view}
                onViewChange={setView}
                pbCorrected={correctPreview}
                onPbCorrectedChange={setPbCorrected}
                pbCutoff={effectivePbCutoff}
                onPbCutoffChange={setPbCutoff}
                pbCutoffFromFlag={pbCutoffFromFlag}
                channel={activeChannel}
                nChannels={nChannels}
                onChannelChange={setChannel}
                size={previewSize}
                onSizeChange={setPreviewSize}
                zoom={zoom}
                centerL={centerL}
                centerM={centerM}
                onZoomPan={handleZoomPan}
                onNewNoise={() => setNoiseSeed((s) => s + 1)}
                residuals={residuals}
                smearing={smearing}
                onDownloadFits={() => void handleDownloadPreviewFits()}
                fitsBusy={fitsBusy}
                isCubePass={
                  state.config.imaging.find((p) => p.tag === state.active_tag)?.spectral_mode === "cube" &&
                  nChannels > 1
                }
                display={skyDisplay}
                onDisplayChange={setSkyDisplay}
                onResetView={resetSkyView}
                fluxUnit={skyFluxUnit}
                onFluxUnitChange={setSkyFluxUnit}
              />
            )}

            {tab === "spectrum" && (
              <SpectrumTab
                estimate={shownEstimate}
                missing={missingNote("estimate")}
                bands={displayBandsFor(currentTel, bands)}
                instrument={currentTel?.instrument ?? skaInstrumentOf(state.config.telescope) ?? null}
                freqRange={currentTel
                  ? currentTel.freq_range_mhz
                  : skaInstrumentOf(state.config.telescope) === "LOW" ? [50, 350]
                    : skaInstrumentOf(state.config.telescope) ? [350, 15400] : null}
                presets={presets}
                lineName={lineName}
                theme={theme}
                activeChannel={activeChannel}
                onSelectChannel={(ch) => setChannel(Math.max(0, Math.min(nChannels - 1, ch)))}
                frequencyMhz={state.config.observation.frequency_mhz}
                bandwidthMhz={spectralGrid(state.config.observation).bandwidth}
                onBandChange={(f, bwMhz) =>
                  updateReceiver((prev) => {
                    const o = prev.config.observation;
                    const g = spectralGrid(o);
                    // Respect the active 2-of-3 spectral grid pair: only the free quantities move.
                    const patch = (() => {
                      switch (spectralPair(o)) {
                        case "bw-n":
                          return { bandwidth_mhz: bwMhz, n_channels: g.channels, channel_width_mhz: null };
                        case "bw-width":
                          return { bandwidth_mhz: bwMhz, channel_width_mhz: g.channelWidth, n_channels: null };
                        case "n-width":
                          return { channel_width_mhz: bwMhz / g.channels, n_channels: g.channels, bandwidth_mhz: null };
                      }
                    })();
                    return {
                      ...prev,
                      config: { ...prev.config, observation: { ...o, frequency_mhz: f, ...patch } },
                    };
                  })
                }
                showOH={showOH}
                onShowOHChange={setShowOH}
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
                psf={blocked ? null : psf}
                uv={blocked ? null : uv}
                estimate={shownEstimate}
                missing={missingNote("aux")}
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
                flaggedStations={flaggedStations}
                onFlaggedChange={setFlaggedStations}
                bandExcludedStations={bandExcludedStations}
                extraFlagsForPass={state.extra_flags[state.active_tag] ?? ""}
                onUvCutChange={setUvCut}
                uvCutDisabledReason={uvCutDisabledReason}
                robustDisabledReason={activePass?.imager === "oskar-dirty"
                  ? "OSKAR dirty images always use natural weighting" : null}
                uvRange={uvRange}
                view={arrayView}
                onViewChange={handleArrayViewChange}
              />
            )}

            {tab === "beam" && (
              <BeamTrackTab
                estimate={shownEstimate}
                missing={missingNote("estimate")}
                telescope={currentTel}
                theme={theme}
                minElDeg={state.min_el_deg}
                startTime={state.config.observation.start_time}
                focusStartTime={focusedSection?.field === "start_time" || focusedSection?.field === "observation.start_time"}
                onStartTimeChange={(start_time) => updateState((prev) => ({
                  ...prev,
                  config: { ...prev.config, observation: { ...prev.config.observation, start_time } },
                }))}
                onMinElChange={(minEl) => updateState((prev) => ({ ...prev, min_el_deg: minEl }))}
              />
            )}

            {tab === "config" && (
              <ConfigTab
                state={state}
                estimate={shownEstimate}
                wscleanRequest={wscleanRequest}
                inSession={inSession}
                modelIds={enabledModelIds}
                allowLocalPaths={allowLocalPaths}
                onChange={updateState}
                onImportConfig={(raw, filename) =>
                  applyImportedConfig({ raw_json: raw, filename })
                }
                onImportConfigPath={(config_path) =>
                  applyImportedConfig({ config_path, session_id: sessionId })
                }
                onExportSummaryMd={() => void handleExportSummary("markdown")}
                onExportSummaryJson={() => void handleExportSummary("json")}
                onExportSession={() => void handleExportSession()}
                onOpenFile={openPlannerFile}
                onDownloadBundle={downloadBundle}
                onApplyEdits={applyConfigEdits}
                draft={configDraft}
                onDraftChange={setConfigDraft}
              />
            )}
          </div>
        </main>

        {railOpen && (
          <ResultsRail
            estimate={shownEstimate}
            missing={missingNote("estimate")}
            passes={state.config.imaging}
            activeTag={state.active_tag}
            onSelectPass={handleSelectPass}
            siteLabel={siteLabel}
            plan={planInfo!}
            showProvText={showProvText}
            onFocusField={handleFocusField}
            checksPing={checksPing}
          />
        )}
      </div>

      {builderTarget && (
        <SourceBuilderModal
          key={builderTarget === "new" ? "new" : builderTarget.model_id}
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
