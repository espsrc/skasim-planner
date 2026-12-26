import { memo, useEffect, useRef, useState, type ReactNode } from "react";
import { api } from "../api/client";
import type {
  BackgroundSourcesSummary,
  CalibrationParams,
  EstimateResponse,
  ImagingPassConfig,
  PlannerState,
  PresetsResponse,
  PreviewResult,
  PreviewView,
  ReceiverBand,
  SimConfigPayload,
  SolveMode,
  SolveOutcome,
  StoredModelInfo,
  TelescopeInfo,
} from "../api/client";
import { downloadTextFile } from "../utils/canvasExport";
import {
  ALL_MANAGED_KEYS,
  BG_DENSITY_OPTIONS,
  BG_FIELD_DEG_MAX,
  BG_FIELD_DEG_MIN,
  BG_PB_FRACTION_OPTIONS,
  CORE_OBSERVATORIES,
  CUSTOM_CONFIG_ID,
  combinedModelBounds,
  configurationStats,
  defaultConfigFor,
  defaultSefdFor,
  findTelescope,
  formatReceiverBandName,
  formatWscleanFlagsLines,
  groupByObservatory,
  hasLiteratureSefd,
  isBundledSefd,
  isGeneratedSefdFile,
  isSkaTelescope,
  matchTelescopeConfiguration,
  observatoryOf,
  parseWscleanFlagsEditor,
  receiverBand,
  sefdFileFor,
  skaInstrumentOf,
  spectralGrid,
  spectralPair,
  stationNoun,
  stationSizes,
  stripManagedWscleanFlags,
  switchObservatory,
  telescopeKey,
  type ModelSkyBounds,
  type SpectralPair,
  type UvCut,
} from "../utils/planner";
import type { UvRange } from "../utils/uvRange";
import type { SetupUi, TimeUnit } from "../utils/session";
import { PassNameInput } from "./PassNameInput";
import { fmtAngleArcsec, fmtDeg, fmtDuration, fmtFreq, fmtJy, fmtRaDecShort, fmtSkasimCenter, modelColor, sig } from "../utils/format";
import { looksLikeCoordinates } from "../utils/target";
import { BufferedNumberInput, BufferedTextInput, KHZ_UNITS, MHZ_UNITS } from "./BufferedNumberInput";
import { Icon, type IconName } from "./Icons";
import { ProvenanceBadge } from "./ProvenanceBadge";
import { Switch } from "./Switch";
import { UvRangeSlider } from "./UvRangeSlider";
import { RobustSliderScale } from "./SliderTicks";

export type SetupSection =
  | "telescope"
  | "observation"
  | "time"
  | "models"
  | "imaging"
  | "noise"
  | "effects";
export type QuickPresetKind = "mid_hi" | "mid_cont" | "low_full" | "meerkat_l" | "vla_a";
type GeometryPair = "fov-pixels" | "fov-cell" | "pixels-cell";
type Observation = SimConfigPayload["observation"];

const DAY_S = 86400;
const MAX_TIME_S = 30 * DAY_S;
const SLIDER_MAX_S = 12 * 3600;
const DEFAULT_DUMP_S = 8;
const DUMP_PRESETS = [0.5, 1, 2, 4, 8, 16];
/** Below this many pixels across the PSF minor axis the image is under-sampled. */
const MIN_PX_PER_BEAM = 3;
/** SKASim's largest image side (pixels). */
const MAX_IMAGE_PX = 16384;
const C_M_S = 299792458;
const ARCSEC_PER_RAD = 206264.80624709636;
const DEFAULT_OPEN: Record<SetupSection, boolean> = {
  telescope: true,
  observation: true,
  time: true,
  models: false,
  imaging: false,
  noise: false,
  effects: false,
};
const TIME_UNIT_S: Record<TimeUnit, number> = { s: 1, min: 60, h: 3600 };
const PIXEL_CHOICES = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384];
const fmtSig = (digits: number) => (v: number) => String(Number(v.toPrecision(digits)));
const TIME_TICKS: Array<[number, string]> = [
  [60, "1m"],
  [300, "5m"],
  [900, "15m"],
  [3600, "1h"],
  [4 * 3600, "4h"],
  [12 * 3600, "12h"],
];

const NO_FLAGGED: number[] = [];

type SolveStatus = { kind: "busy" | "ok" | "err"; text: string } | null;

/** Crosshair reticle icon for pointing the phase centre at a sky model. */
function IconCrosshair() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" aria-hidden="true">
      <circle cx="8" cy="8" r="4.2" />
      <circle cx="8" cy="8" r="1" fill="currentColor" stroke="none" />
      <path d="M8 1.5v2.2M8 12.3v2.2M1.5 8h2.2M12.3 8h2.2" />
    </svg>
  );
}

/** Open viewfinder corner brackets around a target dot for setting centre + FoV. */
function IconFrameFov() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M2.2 5.4V3.2a1 1 0 0 1 1-1h2.2M10.6 2.2h2.2a1 1 0 0 1 1 1v2.2M13.8 10.6v2.2a1 1 0 0 1-1 1h-2.2M5.4 13.8H3.2a1 1 0 0 1-1-1v-2.2" />
      <circle cx="8" cy="8" r="1.8" />
    </svg>
  );
}

/** Arrow pointing into a target dot: move this model onto the current phase centre. */
function IconMoveToCenter() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M2 2l4.4 4.4" />
      <path d="M3.8 6.4h2.6V3.8" />
      <circle cx="10.2" cy="10.2" r="3.8" />
      <circle cx="10.2" cy="10.2" r="1.1" fill="currentColor" stroke="none" />
    </svg>
  );
}

interface FsEntryLike {
  isFile: boolean;
  isDirectory: boolean;
  name: string;
}
interface FsFileEntryLike extends FsEntryLike {
  file: (ok: (f: File) => void, err?: (e: unknown) => void) => void;
}
interface FsDirReaderLike {
  readEntries: (ok: (entries: FsEntryLike[]) => void, err?: (e: unknown) => void) => void;
}
interface FsDirectoryEntryLike extends FsEntryLike {
  createReader: () => FsDirReaderLike;
}

function filesToDirEntries(fileList: FileList | null): Array<{ file: File; relpath: string }> {
  return Array.from(fileList ?? []).map((file) => ({
    file,
    relpath: (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name,
  }));
}

async function readFsEntryRecursive(
  entry: FsEntryLike,
  prefix: string,
  out: Array<{ file: File; relpath: string }>,
): Promise<void> {
  if (entry.isFile) {
    const file = await new Promise<File>((resolve, reject) => {
      (entry as FsFileEntryLike).file(resolve, reject);
    });
    out.push({ file, relpath: prefix ? `${prefix}/${entry.name}` : entry.name });
    return;
  }
  if (entry.isDirectory) {
    const reader = (entry as FsDirectoryEntryLike).createReader();
    const nextPrefix = prefix ? `${prefix}/${entry.name}` : entry.name;
    while (true) {
      const batch = await new Promise<FsEntryLike[]>((resolve, reject) => {
        reader.readEntries(resolve, reject);
      });
      if (!batch.length) break;
      for (const child of batch) {
        await readFsEntryRecursive(child, nextPrefix, out);
      }
    }
  }
}

/** Capture DataTransfer entries synchronously before DataTransfer clears after drop. */
function captureDroppedPayload(dt: DataTransfer): () => Promise<{
  directories: Array<Array<{ file: File; relpath: string }>>;
  files: File[];
}> {
  const plainFiles = Array.from(dt.files);
  const rawItems = Array.from(dt.items ?? []);
  const topEntries: FsEntryLike[] = [];
  for (const item of rawItems) {
    const getter = (item as DataTransferItem & { webkitGetAsEntry?: () => FsEntryLike | null })
      .webkitGetAsEntry;
    const entry = getter?.call(item);
    if (entry) topEntries.push(entry);
  }
  return async () => {
    if (!topEntries.length) {
      return { directories: [], files: plainFiles };
    }
    const directories: Array<Array<{ file: File; relpath: string }>> = [];
    const files: File[] = [];
    for (const entry of topEntries) {
      if (entry.isDirectory) {
        const dirFiles: Array<{ file: File; relpath: string }> = [];
        await readFsEntryRecursive(entry, "", dirFiles);
        if (dirFiles.length) directories.push(dirFiles);
      } else if (entry.isFile) {
        const file = await new Promise<File>((resolve, reject) => {
          (entry as FsFileEntryLike).file(resolve, reject);
        });
        files.push(file);
      }
    }
    return { directories, files };
  };
}

interface Props {
  state: PlannerState;
  telescopes: TelescopeInfo[];
  presets: PresetsResponse | null;
  estimate: EstimateResponse | null;
  models: StoredModelInfo[];
  allowLocalPaths: boolean;
  focusRequest: { section: SetupSection; field: string } | null;
  bands: Record<string, ReceiverBand[]>;
  lineName: string;
  onLineNameChange: (name: string) => void;
  onReceiverChange: Props["onChange"];
  sessionId: string | null;
  onChange: (updater: (prev: PlannerState) => PlannerState) => void;
  /** Resolves and commits the Phase centre; returns the committed centre (null when blank). */
  onResolveTarget: (query: string, online?: boolean) => Promise<string | null>;
  onCancelResolve: () => void;
  onSolveTime: (targetRmsJy: number, mode: SolveMode) => Promise<SolveOutcome>;
  onUploadFiles: (files: File[], attachToId?: string) => Promise<void>;
  onUploadDirectories: (
    dirBatches: Array<Array<{ file: File; relpath: string }>>,
    attachToId?: string,
  ) => Promise<void>;
  onAttachLocalPath: (path: string, attachToId?: string) => Promise<boolean>;
  onToggleModel: (modelId: string, enabled: boolean) => Promise<void>;
  /** `center`: the committed Phase centre string, or null to use the estimate's centre. */
  onMoveModel: (modelId: string, center: string | null) => Promise<void>;
  onRestoreModel: (modelId: string) => Promise<void>;
  onDeleteModel: (modelId: string) => Promise<void>;
  onAddDemoField: (center: string | null) => Promise<string | null>;
  onAddBackgroundSources: (opts: {
    extended_agn: boolean;
    pb_fraction?: number;
    field_diameter_deg?: number;
    density_per_deg2: number;
    seed: number;
    center?: string | null;
  }) => Promise<BackgroundSourcesSummary | null>;
  onOpenBuilder: (editModel?: StoredModelInfo) => void;
  onApplyQuickPreset: (kind: QuickPresetKind) => void;
  /** Reset sky preview zoom/pan to frame the active phase centre and FoV. */
  onRecenterSky?: () => void;
  /** 0-based indices of user-flagged stations on the active telescope. */
  flaggedStations?: number[];
  onFlaggedChange?: (next: number[]) => void;
  /** Stations used after user flags and receiver-band exclusions (null while loading). */
  activeStations?: number | null;
  /** Stations excluded because they lack the selected band's receiver. */
  bandExcludedCount?: number;
  /** uv-range slider of the active pass (shared with the Array & PSF toolbar). */
  uvRange: UvRange | null;
  uvCut: UvCut;
  /** Band-centre wavelength (m), for the physical-baseline readout. */
  uvLambdaM: number;
  onUvCutChange: (minUvLambda: number | null, maxUvLambda: number | null) => void;
  uvCutDisabledReason?: string | null;
  /** Optional physical imaging effects rendered in the Sky preview and 2D/3D FITS exports. */
  smearing: boolean;
  onSmearingChange: (on: boolean) => void;
  residuals: boolean;
  onResidualsChange: (on: boolean) => void;
  calibration: CalibrationParams;
  onCalibrationChange: (params: CalibrationParams) => void;
  calibrationOn: boolean;
  onCalibrationToggle: (on: boolean) => void;
  previewMeta: PreviewResult["meta"] | null;
  previewView: PreviewView;
  busyPreview: boolean;
  /** Form values that are not part of the plan (spectral tab, duration unit, "Time for rms",
   * background form). Held by the App so a saved session restores them. */
  setupUi: SetupUi;
  onSetupUiChange: (patch: Partial<SetupUi>) => void;
}

export const SetupPanel = memo(function SetupPanel({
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
  onChange,
  onResolveTarget,
  onCancelResolve,
  onSolveTime,
  onUploadFiles,
  onUploadDirectories,
  onAttachLocalPath,
  onToggleModel,
  onMoveModel,
  onRestoreModel,
  onDeleteModel,
  onAddDemoField,
  onAddBackgroundSources,
  onOpenBuilder,
  onApplyQuickPreset,
  onRecenterSky,
  flaggedStations = NO_FLAGGED,
  onFlaggedChange,
  activeStations = null,
  bandExcludedCount = 0,
  uvRange,
  uvCut,
  uvLambdaM,
  onUvCutChange,
  uvCutDisabledReason = null,
  smearing,
  onSmearingChange,
  residuals,
  onResidualsChange,
  calibration,
  onCalibrationChange,
  calibrationOn,
  onCalibrationToggle,
  previewMeta,
  previewView,
  busyPreview,
  setupUi,
  onSetupUiChange,
}: Props) {
  const [open, setOpen] = useState<Record<SetupSection, boolean>>(DEFAULT_OPEN);
  const {
    specTab, timeUnit, rmsMicroJy: rmsMicro, rmsMode,
    bgSizeMode, bgDiameterDeg, bgDensity, bgExtended, bgSeed,
  } = setupUi;
  const setSpecTab = (specTab: SetupUi["specTab"]) => onSetupUiChange({ specTab });
  const setTimeUnit = (timeUnit: TimeUnit) => onSetupUiChange({ timeUnit });
  const setRmsMicro = (rmsMicroJy: number) => onSetupUiChange({ rmsMicroJy });
  const setRmsMode = (rmsMode: SolveMode) => onSetupUiChange({ rmsMode });
  const setBgSizeMode = (bgSizeMode: string) => onSetupUiChange({ bgSizeMode });
  const setBgDiameterDeg = (bgDiameterDeg: number) => onSetupUiChange({ bgDiameterDeg });
  const setBgDensity = (bgDensity: number) => onSetupUiChange({ bgDensity });
  const setBgExtended = (bgExtended: boolean) => onSetupUiChange({ bgExtended });
  const setBgSeed = (bgSeed: number) => onSetupUiChange({ bgSeed });
  const panelRef = useRef<HTMLElement>(null);
  const [sefdBusy, setSefdBusy] = useState(false);
  const [sefdError, setSefdError] = useState<string | null>(null);
  const [modelError, setModelError] = useState<string | null>(null);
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
  const [targetLookup, setTargetLookup] = useState<string | null>(null);
  /** Text that the last lookup could not resolve: leaving the field does not try it again. */
  const failedTargetRef = useRef<string | null>(null);
  const [flagsDraft, setFlagsDraft] = useState<string>("");
  const [flagsFocused, setFlagsFocused] = useState(false);
  const skipFlagsBlurRef = useRef(false);
  useEffect(() => {
    setFlagsFocused(false);
  }, [state.active_tag]);
  // Latest committed values for async handlers (kept in step with imported sessions).
  const rmsRef = useRef(rmsMicro);
  useEffect(() => {
    rmsRef.current = rmsMicro;
  }, [rmsMicro]);
  const [solveStatus, setSolveStatus] = useState<SolveStatus>(null);
  const [dragOver, setDragOver] = useState(false);
  const [localPath, setLocalPath] = useState("");
  const [expandedModel, setExpandedModel] = useState<string | null>(null);
  const [movingModelId, setMovingModelId] = useState<string | null>(null);
  const [demoBusy, setDemoBusy] = useState(false);
  const [demoNotice, setDemoNotice] = useState<string | null>(null);
  const bgDiameterDegRef = useRef<number>(bgDiameterDeg);
  useEffect(() => {
    bgDiameterDegRef.current = bgDiameterDeg;
  }, [bgDiameterDeg]);
  const [bgBusy, setBgBusy] = useState(false);
  const [bgNotice, setBgNotice] = useState<{
    text: string;
    warn: boolean;
    hasModel: boolean;
  } | null>(null);
  const hasBgModel = models.some((m) => m.model_id === "synthetic_background");
  const prevSessionIdRef = useRef(sessionId);

  useEffect(() => {
    if (!hasBgModel) {
      setBgNotice((prev) => (prev?.hasModel ? null : prev));
    }
  }, [hasBgModel]);

  useEffect(() => {
    if (prevSessionIdRef.current !== null && prevSessionIdRef.current !== sessionId) {
      setBgNotice(null);
      setDemoNotice(null);
    }
    prevSessionIdRef.current = sessionId;
  }, [sessionId]);

  // Keep target input box synced when state changes externally (config import, session load, presets).
  useEffect(() => {
    setTargetInput(state.config.center ?? "");
    setTargetMsg(null);
    if (state.config.center?.trim()) setDemoNotice(null);
  }, [state.config.center]);

  const toggle = (k: SetupSection) => setOpen((o) => ({ ...o, [k]: !o[k] }));
  const allOpen = Object.values(open).every(Boolean);
  const setAllOpen = (value: boolean) => setOpen((o) => {
    const next = { ...o };
    (Object.keys(next) as SetupSection[]).forEach((k) => { next[k] = value; });
    return next;
  });
  const currentTel = findTelescope(telescopes, state.config.telescope, state.config.telescope_version);
  const skaInstrument = skaInstrumentOf(state.config.telescope);
  const instrument = currentTel?.instrument ?? skaInstrument ?? state.config.telescope;
  const isSka = isSkaTelescope(state.config.telescope);
  const observatory = currentTel
    ? observatoryOf(currentTel)
    : skaInstrument ? `SKA-${skaInstrument}` : state.config.telescope;
  const groups = groupByObservatory(telescopes);
  const coreGroups = groups.filter((g) => (CORE_OBSERVATORIES as readonly string[]).includes(g.observatory));
  const otherGroups = groups.filter((g) => !(CORE_OBSERVATORIES as readonly string[]).includes(g.observatory));
  const isOtherObservatory = otherGroups.some((g) => g.observatory === observatory);
  const obsArrays = groups.find((g) => g.observatory === observatory)?.arrays ?? (currentTel ? [currentTel] : []);
  const noun = stationNoun(currentTel);
  const noLayout = currentTel?.has_layout === false;
  const telConfigs = currentTel?.configurations ?? [];
  const hasSubConfigs = telConfigs.length > 1;
  const selectedSubConfigId = hasSubConfigs
    ? matchTelescopeConfiguration(telConfigs, flaggedStations)
    : null;
  const activeSubConfig = selectedSubConfigId && selectedSubConfigId !== CUSTOM_CONFIG_ID
    ? telConfigs.find((c) => c.id === selectedSubConfigId) ?? null
    : null;
  const baseTelSummary = currentTel
    ? currentTel.label.toLowerCase().startsWith(observatory.toLowerCase()) ? currentTel.label : `${observatory} ${currentTel.label}`
    : state.config.telescope;
  const telSummaryLabel = activeSubConfig ? `${baseTelSummary} ${activeSubConfig.label}` : baseTelSummary;
  const groupConfigCount = (arrays: TelescopeInfo[]) =>
    arrays.length > 1 ? arrays.length : Math.max(1, arrays[0]?.configurations?.length ?? 0);
  const hasMeerKAT = !!findTelescope(telescopes, "MeerKAT");
  const hasVla = !!findTelescope(telescopes, "VLA");
  const obs = state.config.observation;
  const grid = spectralGrid(obs);
  const gridPair = spectralPair(obs);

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
    // Only the time above the minimum elevation integrates; say so when it differs.
    const onSource = res.onSourceS != null && res.durationS - res.onSourceS > 1
      ? ` (${fmtDuration(res.onSourceS)} above ${state.min_el_deg}°)`
      : "";
    const got = `${fmtJy(res.reachedRmsJy, "/b")} ${res.mode === "channel" ? "per channel" : "continuum"} rms`;
    // The longest duration is 30 d: say what it gives when that is not enough.
    setSolveStatus(res.reached
      ? { kind: "ok", text: `✓ ${fmtDuration(res.durationS)}${onSource} reaches ${got}` }
      : {
        kind: "err",
        text: `Target not reached: ${fmtDuration(res.durationS)}${onSource}, the longest duration, gives ${got}, not ${fmtJy(res.targetRmsJy, "/b")}.`,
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
    const touchedManaged = ALL_MANAGED_KEYS.filter((k) => k in patch);
    onChange((prev) => {
      const nextExtra =
        touchedManaged.length && prev.extra_flags[prev.active_tag]
          ? {
              ...prev.extra_flags,
              [prev.active_tag]: stripManagedWscleanFlags(
                prev.extra_flags[prev.active_tag],
                touchedManaged,
              ),
            }
          : prev.extra_flags;
      return {
        ...prev,
        extra_flags: nextExtra,
        config: {
          ...prev.config,
          imaging: prev.config.imaging.map((p) =>
            p.tag === prev.active_tag ? { ...p, ...patch } : p,
          ),
        },
      };
    });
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
  /** FoV + Cell geometry for cell = beam / 5 that always fits SKASim's 16384-pixel limit:
   * when the current FoV would need more pixels, it shrinks to the primary beam (if that
   * fits) or to the largest FoV that fits at this cell. */
  const cellFixGeometry = (beamArcsec: number) => {
    const cellDefault = Number((beamArcsec / 5).toPrecision(4));
    const maxFovAtCell = (MAX_IMAGE_PX * cellDefault * 0.999) / 3600;
    let nextFov = fov;
    if (fov > maxFovAtCell) {
      nextFov = pbForPass && pbForPass > 0 && pbForPass <= maxFovAtCell
        ? Number(pbForPass.toPrecision(5))
        : Number(maxFovAtCell.toPrecision(5));
    }
    return { fov: nextFov, cell: cellDefault, trimmed: nextFov < fov };
  };
  const applyCellFix = (beamArcsec: number) => {
    const g = cellFixGeometry(beamArcsec);
    // FoV + Cell: SKASim derives the next power-of-two pixel count itself.
    setGeometry("fov-cell", { fov: g.fov, pixels, cell: g.cell });
  };
  const setDefaultCell = () => {
    if (!(psfMinForPass && psfMinForPass > 0)) return;
    applyCellFix(psfMinForPass);
  };

  // Beam sampling of the active pass. Prefer the measured PSF minor axis when the
  // estimate matches this pass, then the backend's px/beam, then the theoretical
  // λ / B_max — so the note reacts instantly to pixel/cell edits and pass switches.
  const theoreticalBmaxM = estimate?.bmax_m ?? currentTel?.bmax_m ?? 0;
  const theoreticalBeamArcsec = theoreticalBmaxM > 0 && obs.frequency_mhz > 0
    ? (C_M_S / (obs.frequency_mhz * 1e6) / theoreticalBmaxM) * ARCSEC_PER_RAD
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
    applyCellFix(refBeamArcsec);
  };
  // Alternative fix keeping the FoV: the next power of two giving ~5 px/beam — offered
  // only when that still fits SKASim's 16384-pixel limit.
  const neededPx = underSampled && refBeamArcsec ? (fov * 3600 * 5) / refBeamArcsec : null;
  const fixPixels = neededPx != null && neededPx <= MAX_IMAGE_PX && geometryPair === "fov-pixels"
    ? Math.min(MAX_IMAGE_PX, 2 ** Math.max(6, Math.ceil(Math.log2(neededPx))))
    : null;
  const trimmedFovAtFix = underSampled && refBeamArcsec ? cellFixGeometry(refBeamArcsec).fov : null;

  // Switching observatory selects its default configuration, resets the bandwidth to the
  // continuum preset of the band holding the current frequency (or retunes when the
  // frequency is outside its coverage) and picks the noise model (bundled
  // SKASim SEFD table, or visibility rms when SKASim bundles none). It NEVER touches the
  // user's imaging passes, FoV, pixels or WSClean flags; a non-intrusive hint in the
  // Imaging section offers "Suggest FoV & pixels" when the FoV no longer matches the beam.
  const selectObservatory = (next: string) => {
    if (next === observatory) return;
    const group = groups.find((g) => g.observatory === next);
    if (!group) return;
    const arr = defaultConfigFor(next, group.arrays);
    const continuum = presets?.continuum[arr?.instrument ?? ""] ?? presets?.continuum[next];
    const instBands = bands[arr?.instrument ?? ""] ?? [];
    setTelescopeChange({ before: estimate });
    onReceiverChange((prev) => switchObservatory(prev, next, arr, continuum, instBands));
  };

  // FoV sanity relative to the primary beam (only when the estimate matches this pass).
  const pbFwhmDeg = estimate?.kpis.pb_fwhm_deg.value ?? 0;
  const fovRatio = geometry && pbFwhmDeg > 0 ? fov / pbFwhmDeg : null;
  const fovMismatch = fovRatio != null && (fovRatio < 0.05 || fovRatio > 5) ? fovRatio : null;

  // After a change of telescope, offer to fit the image; it is never changed silently.
  // `before` is the estimate of the old telescope: wait for the new one.
  const [telescopeChange, setTelescopeChange] = useState<{ before: typeof estimate } | null>(null);
  const overSampled = pxPerBeam != null && pxPerBeam > 20;
  const oddField = fovRatio != null && (fovMismatch != null || fovRatio > 2);
  const imageMisfit = telescopeChange && geometry && estimate !== telescopeChange.before
    && (fovMismatch != null || underSampled || overSampled)
    ? [
        oddField ? `the field is ${sig(fovRatio, 2)} times the primary beam` : null,
        underSampled || overSampled ? `there are ${sig(pxPerBeam, 2)} pixels across the synthesised beam` : null,
      ].filter(Boolean).join(" and ")
    : null;

  const addPass = () => {
    let index = state.config.imaging.length + 1;
    while (state.config.imaging.some((pass) => pass.tag === `pass${index}`)) index++;
    const base = `pass${index}`;
    const newPass: ImagingPassConfig = {
      tag: base,
      imager: "wsclean",
      spectral_mode: "continuum",
      // Primary-beam-sized pass when the estimate knows the beam (works for every telescope).
      fov_deg: pbFwhmDeg > 0 ? Number(pbFwhmDeg.toPrecision(3)) : noun === "stations" ? 2.0 : 0.5,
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

  const duplicatePass = (tag: string) => {
    const tags = state.config.imaging.map((p) => p.tag);
    let copy = `${tag}-copy`;
    for (let n = 2; tags.includes(copy); n++) copy = `${tag}-copy${n}`;
    onChange((prev) => ({
      ...prev,
      active_tag: copy,
      extra_flags: { ...prev.extra_flags, [copy]: prev.extra_flags[tag] ?? "" },
      config: {
        ...prev.config,
        imaging: prev.config.imaging.flatMap((p) => (p.tag === tag ? [p, { ...p, tag: copy }] : [p])),
      },
    }));
  };

  const renamePass = (tag: string, name: string) => {
    onChange((prev) => {
      const { [tag]: flags = "", ...others } = prev.extra_flags;
      return {
        ...prev,
        active_tag: prev.active_tag === tag ? name : prev.active_tag,
        extra_flags: { ...others, [name]: flags },
        config: {
          ...prev.config,
          imaging: prev.config.imaging.map((p) => (p.tag === tag ? { ...p, tag: name } : p)),
        },
      };
    });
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

  // One in-flight resolution per typed text, shared by blur/Enter and actions that need the
  // committed centre (e.g. Move model clicked while the input still holds an edit).
  const pendingTargetRef = useRef<{ text: string; promise: Promise<string | null> } | null>(null);

  /** Commit the Phase centre input; resolves to the committed centre, rejects if invalid. */
  /** `online`: the user pressed Enter, so an unknown name may be looked up on the internet. */
  const resolveTargetInput = (raw?: string, online = false): Promise<string | null> => {
    const text = (raw ?? targetInput).trim();
    const pending = pendingTargetRef.current;
    if (pending && pending.text === text) return pending.promise;
    const current = (state.config.center ?? "").trim();
    if (text === current) {
      if (pending) onCancelResolve();
      pendingTargetRef.current = null;
      setTargetLookup(null);
      setTargetMsg(null);
      return Promise.resolve(current || null);
    }
    failedTargetRef.current = null;
    if (online && !looksLikeCoordinates(text)) {
      setTargetMsg(null);
      setTargetLookup(text);
    }
    const promise = onResolveTarget(text, online).then(
      (center) => {
        setTargetMsg(null);
        return center;
      },
      (e: unknown) => {
        failedTargetRef.current = text;
        setTargetMsg(e instanceof Error ? e.message : "Invalid RA/Dec coordinates");
        throw e;
      },
    ).finally(() => setTargetLookup((name) => (name === text ? null : name)));
    const entry = { text, promise };
    pendingTargetRef.current = entry;
    const clear = () => {
      if (pendingTargetRef.current === entry) pendingTargetRef.current = null;
    };
    promise.then(clear, clear);
    return promise;
  };

  const commitTargetInput = async (raw?: string, online = false) => {
    try {
      await resolveTargetInput(raw, online);
    } catch {
      // Shown next to the input via targetMsg.
    }
  };

  const applyModelBounds = (bounds: ModelSkyBounds | null, includeFov: boolean) => {
    if (!bounds) return;
    setTargetInput(bounds.centerStr);
    setTargetMsg(null);
    onRecenterSky?.();
    onChange((prev) => {
      let imaging = prev.config.imaging;
      if (includeFov && bounds.fovDeg != null && bounds.fovDeg > 0) {
        const nextFov = Number(bounds.fovDeg.toPrecision(5));
        imaging = prev.config.imaging.map((p) => {
          if (p.tag !== prev.active_tag) return p;
          const pair =
            p.fov_deg == null ? "pixels-cell" : p.pixels == null ? "fov-cell" : "fov-pixels";
          const exceedsAtCell =
            pair === "fov-cell" &&
            p.cell_size_arcsec != null &&
            p.cell_size_arcsec > 0 &&
            (nextFov * 3600) / p.cell_size_arcsec > MAX_IMAGE_PX;
          if (pair === "pixels-cell" || exceedsAtCell) {
            return {
              ...p,
              fov_deg: nextFov,
              pixels: p.pixels ?? Math.max(pixels, 512),
              cell_size_arcsec: undefined,
            };
          }
          return { ...p, fov_deg: nextFov };
        });
      }
      return {
        ...prev,
        config: {
          ...prev.config,
          center: bounds.centerStr,
          imaging,
        },
      };
    });
  };

  const noiseMode = state.config.noise_injection?.enabled
    ? "inject"
    : state.config.noise_rms_start != null
      ? "range"
      : state.config.rms
        ? "oskar"
        : "none";
  const sefdFile = state.config.noise_injection?.sefd_file ?? null;
  const isLitSefd = hasLiteratureSefd(currentTel, observatory);
  /** Neither SKASim nor the planner's literature SEFD table covers this telescope. */
  const noSefdData = !isSka && !isLitSefd && !defaultSefdFor(currentTel, observatory);
  /** Table used when the user names none; null when no default table exists. */
  const defaultSefd = isSka
    ? sefdFileFor(state.config.telescope, receiverBand(bands[skaInstrument ?? "MID"] ?? [], obs.frequency_mhz))
    : isLitSefd
      ? sefdFileFor(
          state.config.telescope,
          receiverBand(bands[instrument] ?? [], obs.frequency_mhz) ?? estimate?.sefd?.band,
          state.config.telescope_version,
        )
      : defaultSefdFor(currentTel, observatory);
  const noiseSummary = {
    inject: isBundledSefd(sefdFile)
      ? "SEFD (bundled)"
      : isLitSefd && isGeneratedSefdFile(sefdFile)
        ? "SEFD (literature)"
        : isSka
          ? "SEFD (generated table)"
          : sefdFile
            ? "SEFD (custom table)"
            : "SEFD (no table)",
    range: "σ range",
    oskar: "OSKAR model",
    none: noSefdData ? "Not set" : "Noiseless",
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
    const telescope_version = state.config.telescope_version ?? null;
    const low_model = state.low_model;
    const frequency_mhz = obs.frequency_mhz;
    setSefdError(null);
    setSefdBusy(true);
    try {
      const res = await api.generateSefd({
        telescope,
        telescope_version,
        frequency_mhz,
        bandwidth_mhz: grid.bandwidth,
        low_model,
      });
      downloadTextFile(res.json, res.filename, "application/json");
      onChange((prev) => {
        if (prev.config.telescope !== telescope || prev.config.observation.frequency_mhz !== frequency_mhz ||
            spectralGrid(prev.config.observation).bandwidth !== grid.bandwidth || prev.low_model !== low_model) return prev;
        const existingFile = prev.config.noise_injection?.sefd_file;
        return {
          ...prev,
          config: {
            ...prev.config,
            noise_injection: {
              enabled: enable || !!prev.config.noise_injection?.enabled,
              sefd_file: isBundledSefd(existingFile) ? existingFile! : res.filename,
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

  const canMoveToPhaseCenter = Boolean(
    sessionId &&
    (targetInput.trim() ||
      state.config.center?.trim() ||
      (estimate && Number.isFinite(estimate.center_ra_deg) && Number.isFinite(estimate.center_dec_deg))),
  );

  const runMoveModel = async (modelId: string) => {
    setModelError(null);
    setMovingModelId(modelId);
    try {
      // Commit a typed-but-uncommitted Phase centre first, so the model moves to the new centre.
      const edited = targetInput.trim() !== (state.config.center ?? "").trim();
      let center: string | null;
      try {
        center = await resolveTargetInput();
      } catch (e) {
        const why = e instanceof Error ? e.message : String(e);
        throw new Error(`Model not moved: the Phase centre did not resolve. ${why}`);
      }
      if (edited && !center) {
        throw new Error("Model not moved: enter a Phase centre (RA/Dec) to move the model to.");
      }
      await onMoveModel(modelId, center);
    } catch (e) {
      setModelError(e instanceof Error ? e.message : String(e));
    } finally {
      setMovingModelId((cur) => (cur === modelId ? null : cur));
    }
  };

  const runRestoreModel = async (modelId: string) => {
    setModelError(null);
    setMovingModelId(modelId);
    try {
      await onRestoreModel(modelId);
    } catch (e) {
      setModelError(e instanceof Error ? e.message : String(e));
    } finally {
      setMovingModelId((cur) => (cur === modelId ? null : cur));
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

  const addDemoField = async () => {
    setModelError(null);
    setDemoNotice(null);
    setDemoBusy(true);
    try {
      let center: string | null;
      try {
        center = await resolveTargetInput();
      } catch (e) {
        const why = e instanceof Error ? e.message : String(e);
        throw new Error(`Demo field not added: the Phase centre did not resolve. ${why}`);
      }
      const note = await onAddDemoField(center);
      setDemoNotice(note);
    } catch (e) {
      setModelError(e instanceof Error ? e.message : String(e));
    } finally {
      setDemoBusy(false);
    }
  };

  const addBackgroundSources = async () => {
    setModelError(null);
    setBgNotice(null);
    setBgBusy(true);
    try {
      let center: string | null | undefined;
      if (targetInput.trim() !== (state.config.center ?? "").trim()) {
        try {
          center = await resolveTargetInput();
        } catch (e) {
          const why = e instanceof Error ? e.message : String(e);
          throw new Error(`Background sources not added: the Phase centre did not resolve. ${why}`);
        }
      }
      let sizeOpts: { pb_fraction?: number; field_diameter_deg?: number };
      if (bgSizeMode === "deg") {
        const diam = bgDiameterDegRef.current;
        if (!Number.isFinite(diam) || diam < BG_FIELD_DEG_MIN || diam > BG_FIELD_DEG_MAX) {
          throw new Error(
            `Field diameter must be between ${BG_FIELD_DEG_MIN}° and ${BG_FIELD_DEG_MAX}°.`,
          );
        }
        sizeOpts = { field_diameter_deg: diam };
      } else {
        sizeOpts = { pb_fraction: Number(bgSizeMode) };
      }
      const summary = await onAddBackgroundSources({
        ...sizeOpts,
        density_per_deg2: bgDensity,
        seed: bgSeed,
        extended_agn: bgExtended,
        ...(center !== undefined ? { center } : {}),
      });
      if (summary?.message) {
        setBgNotice({
          text: summary.message,
          warn: summary.floor_hit || summary.cap_hit || summary.n_sources === 0,
          hasModel: summary.n_sources > 0,
        });
      }
    } catch (e) {
      setModelError(e instanceof Error ? e.message : String(e));
    } finally {
      setBgBusy(false);
    }
  };

  return (
    <aside className="setup-panel" ref={panelRef}>
      {/* Single-line starter preset selector + collapse/expand all */}
      <div className="quick-setups-bar">
        <select
          className="select-sm quick-setup-select"
          aria-label="Quick setup"
          value=""
          onChange={(e) => {
            const val = e.target.value as QuickPresetKind | "";
            if (val) onApplyQuickPreset(val);
          }}
        >
          <option value="">Quick setup…</option>
          <option value="mid_hi">MID AA* HI</option>
          <option value="mid_cont">MID AA2 continuum</option>
          <option value="low_full">LOW AA* full band</option>
          {hasMeerKAT && <option value="meerkat_l">MeerKAT L-band continuum</option>}
          {hasVla && <option value="vla_a">VLA-A L-band continuum</option>}
        </select>
        <button
          type="button"
          className="btn btn-ghost btn-sm"
          onClick={() => setAllOpen(!allOpen)}
          title={allOpen ? "Collapse every section" : "Expand every section"}
        >
          {allOpen ? "Collapse all" : "Expand all"}
        </button>
      </div>

      {/* 1. Telescope */}
      <section data-section="telescope" className={`card-section ${open.telescope ? "is-open" : ""} ${focusedSection === "telescope" ? "focused" : ""}`}>
        <SectionHead
          title="Telescope"
          icon="dish"
          open={open.telescope}
          onToggle={() => toggle("telescope")}
          summary={`${telSummaryLabel} (${
            activeStations != null && currentTel && activeStations < currentTel.e.length
              ? `${activeStations}/${currentTel.e.length} active`
              : currentTel?.n_stations ?? "—"
          })`}
          warn={noLayout}
          summaryTitle={noLayout
            ? `${currentTel?.label ?? state.config.telescope}: no station layout available`
            : bandExcludedCount > 0
              ? `${bandExcludedCount} ${noun} have no receiver in this band and are excluded automatically`
              : undefined}
        />
        {open.telescope && (
          <div className="section-body">
            {groups.length > 0 ? (
              <div className="obs-pills" role="group" aria-label="Observatory">
                {coreGroups.map((g) => {
                  const cfgCount = groupConfigCount(g.arrays);
                  return (
                    <button
                      key={g.observatory}
                      type="button"
                      className={`chip ${g.observatory === observatory ? "active" : ""}`}
                      aria-pressed={g.observatory === observatory}
                      onClick={() => selectObservatory(g.observatory)}
                      title={cfgCount > 1 ? `${g.observatory} — ${cfgCount} configurations` : g.observatory}
                    >
                      {g.observatory}
                    </button>
                  );
                })}
                {otherGroups.length > 0 && (
                  <select
                    className={`obs-other ${isOtherObservatory ? "active" : ""}`}
                    value={isOtherObservatory ? observatory : ""}
                    aria-label="Other observatories"
                    title="Every other telescope known to SKASim"
                    onChange={(e) => {
                      if (e.target.value) selectObservatory(e.target.value);
                    }}
                  >
                    <option value="">Other…</option>
                    {otherGroups.map((g) => {
                      const cfgCount = groupConfigCount(g.arrays);
                      return (
                        <option key={g.observatory} value={g.observatory}>
                          {g.observatory}{cfgCount > 1 ? ` (${cfgCount})` : ""}
                        </option>
                      );
                    })}
                  </select>
                )}
              </div>
            ) : (
              <span className="tel-info-line">Loading telescopes…</span>
            )}
            {obsArrays.length > 1 || !currentTel ? (
              <Prop label={isSka ? "Assembly" : "Configuration"}>
                <select
                  value={currentTel ? telescopeKey(currentTel) : ""}
                  data-field="telescope"
                  aria-label={isSka ? "Assembly" : "Configuration"}
                  onChange={(e) => {
                    const arr = obsArrays.find((t) => telescopeKey(t) === e.target.value);
                    if (!arr) return;
                    setTelescopeChange({ before: estimate });
                    onReceiverChange((prev) => ({
                      ...prev,
                      config: {
                        ...prev.config,
                        telescope: arr.name,
                        telescope_version: arr.telescope_version ?? null,
                      },
                    }));
                  }}
                >
                  {!currentTel && (
                    <option value="">
                      {state.config.telescope}{state.config.telescope_version ? ` (${state.config.telescope_version})` : ""}
                    </option>
                  )}
                  {obsArrays.map((a) => (
                    <option key={telescopeKey(a)} value={telescopeKey(a)}>
                      {a.label} — {a.n_stations} {stationNoun(a) === "stations" ? "st" : "ant"}
                      {a.has_layout === false ? " · no layout" : ` · Bmax ${(a.bmax_m / 1000).toFixed(1)} km`}
                    </option>
                  ))}
                </select>
              </Prop>
            ) : hasSubConfigs && currentTel ? null : (
              <span className="tel-info-line" data-field="telescope">
                <strong>{currentTel.label}</strong>
                {" · "}
                {[
                  `${currentTel.n_stations} ${noun}`,
                  `D = ${stationSizes(currentTel)}`,
                  !noLayout && currentTel.bmax_m > 0 ? `B_max ${(currentTel.bmax_m / 1000).toFixed(1)} km` : null,
                  noLayout && defaultSefdFor(currentTel, observatory) ? "SEFD bundled" : null,
                ].filter(Boolean).join(" · ")}
              </span>
            )}
            {hasSubConfigs && currentTel && (
              <Prop label={obsArrays.length > 1 ? "Station subset" : "Configuration"}>
                <select
                  value={selectedSubConfigId ?? ""}
                  data-field={obsArrays.length > 1 ? "flagged_stations" : "telescope"}
                  onChange={(e) => {
                    const cfg = telConfigs.find((c) => c.id === e.target.value);
                    if (!cfg || !onFlaggedChange) return;
                    onFlaggedChange([...cfg.flagged_stations]);
                  }}
                >
                  {telConfigs.map((cfg) => {
                    const { activeCount, bmaxM } = configurationStats(currentTel, cfg);
                    const unit = stationNoun(currentTel) === "stations" ? "st" : "ant";
                    return (
                      <option key={cfg.id} value={cfg.id}>
                        {currentTel.label} {cfg.label} — {activeCount} {unit}
                        {currentTel.has_layout === false
                          ? " · no layout"
                          : bmaxM != null ? ` · Bmax ${(bmaxM / 1000).toFixed(1)} km` : ""}
                      </option>
                    );
                  })}
                  {selectedSubConfigId === CUSTOM_CONFIG_ID && (
                    <option value={CUSTOM_CONFIG_ID} disabled>
                      custom ({flaggedStations.length} flagged)
                    </option>
                  )}
                </select>
              </Prop>
            )}
            {imageMisfit && currentTel && activePass && (
              <div className="inline-hint" role="status" data-testid="fit-image">
                <span>
                  <b>The image “{activePass.tag}” does not suit {isSka ? `${observatory} ${currentTel.label}` : currentTel.label}:</b> {imageMisfit}.
                </span>
                <div className="hint-actions">
                  <button
                    className="btn btn-sm btn-primary"
                    onClick={suggestPass}
                    title="Sets the field from the primary beam and the pixels from the synthesised beam"
                  >
                    Fit the image
                  </button>
                  <button className="btn btn-sm" onClick={() => setTelescopeChange(null)}>
                    Keep it
                  </button>
                </div>
              </div>
            )}
            {noLayout && currentTel && (
              <div className="inline-hint" role="note">
                <span>
                  <b>No station layout for {currentTel.label}.</b>{" "}
                  {currentTel.missing_layout_reason ??
                    "The installed Karabo/OSKAR telescope models do not include a .tm station layout for this array."}
                </span>
                <span>
                  SKASim already defines {currentTel.label}’s{" "}
                  {stationSizes(currentTel)}{" "}
                  {noun}
                  {defaultSefdFor(currentTel, observatory)
                    ? <> and its {currentTel.n_stations}-station SEFD table (<code>{defaultSefdFor(currentTel, observatory)}</code>)</>
                    : null}
                  . Point the planner at an OSKAR <code>.tm</code> layout with <code>--tm-dir</code> or{" "}
                  <code>SKASIM_TM_DIR</code> to enable estimates, previews, PSF and uv coverage.
                </span>
                {defaultSefdFor(currentTel, observatory) && (
                  <div className="hint-actions">
                    <button
                      className="btn btn-sm"
                      disabled={sefdBusy}
                      onClick={() => void generateSefd(false)}
                      title={`Download SKASim's station SEFD table (${defaultSefdFor(currentTel, observatory)})`}
                    >
                      ⤓ Download {currentTel.label} SEFD table
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </section>

      {/* 2. Spectral setup */}
      <section data-section="observation" className={`card-section ${open.observation ? "is-open" : ""} ${focusedSection === "observation" ? "focused" : ""}`}>
        {(() => {
          const instBands = bands[skaInstrument ?? instrument] ?? [];
          const matchedBandId = receiverBand(instBands, obs.frequency_mhz);
          const matchedBand = matchedBandId ? instBands.find((b) => b.id === matchedBandId) : undefined;
          const bandBadge = matchedBand
            ? skaInstrument === "MID"
              ? `B${matchedBand.id}`
              : formatReceiverBandName(skaInstrument ?? instrument, matchedBand.id, matchedBand.hi_mhz)
            : null;
          return (
            <SectionHead
              title="Spectral setup"
              icon="spectrum"
              open={open.observation}
              onToggle={() => toggle("observation")}
              summary={`${bandBadge ? `${bandBadge} · ` : ""}${fmtFreq(obs.frequency_mhz)} · ${Number(grid.bandwidth.toPrecision(4))} MHz · ${grid.channels} ch`}
            />
          );
        })()}
        {open.observation && (
          <div className="section-body">
            <div className="seg seg-full">
              {(["continuum", "zoom", "line"] as const).map((m) => (
                <button key={m} className={specTab === m ? "active" : ""} onClick={() => setSpecTab(m)}>
                  {m[0].toUpperCase() + m.slice(1)}
                </button>
              ))}
            </div>

            {specTab === "continuum" && presets && (() => {
              const presetKey = skaInstrument ?? instrument;
              const contPresets = presets.continuum[presetKey] ?? presets.continuum[observatory];
              const instBands = bands[presetKey] ?? [];
              const activeBandId = receiverBand(instBands, obs.frequency_mhz);
              const activeBand = activeBandId ? instBands.find((b) => b.id === activeBandId) : undefined;
              const chips = contPresets
                ? Object.entries(contPresets).map(([id, b]) => {
                    const bandDef = instBands.find((rb) => rb.id === id)
                      ?? (/^S[0-4]$/.test(id) ? instBands.find((rb) => rb.id === "S") : undefined);
                    const rangeText = bandDef
                      ? `${fmtFreq(bandDef.lo_mhz)}–${fmtFreq(bandDef.hi_mhz)}`
                      : `${fmtFreq(b.freq_mhz - b.bandwidth_mhz / 2)}–${fmtFreq(b.freq_mhz + b.bandwidth_mhz / 2)}`;
                    const extraNote =
                      presetKey === "e-MERLIN" && id === "K"
                        ? " · 5 antennas (no Defford/Lovell)"
                        : presetKey === "LOFAR" && id === "LBA"
                          ? " · LoLSS standard"
                          : presetKey === "LOFAR" && id === "HBA Low"
                            ? " · LoTSS standard"
                            : "";
                    return {
                      id,
                      label: skaInstrument === "MID" ? id : id,
                      freq: b.freq_mhz,
                      bw: b.bandwidth_mhz,
                      title: `${formatReceiverBandName(presetKey, id, bandDef?.hi_mhz)} (${rangeText}) · Default: ${fmtFreq(b.freq_mhz)}, ${b.bandwidth_mhz} MHz BW${extraNote}`,
                    };
                  })
                : [];
              if (!chips.length) {
                return (
                  <span className="field-note">
                    Set the centre frequency and bandwidth for {observatory} below.
                  </span>
                );
              }
              const cols = chips.length >= 9 ? 5 : chips.length >= 7 ? 4 : chips.some((c) => c.label.length > 4) ? 2 : 0;
              const exactMatch = chips.find(
                (c) => Math.abs(obs.frequency_mhz - c.freq) < 1e-3 && Math.abs((obs.bandwidth_mhz ?? grid.bandwidth) - c.bw) < 1e-3,
              );
              return (
                <>
                  <Prop label="Band">
                    <div
                      className="seg seg-full seg-tight"
                      style={cols ? { display: "grid", gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` } : undefined}
                    >
                      {chips.map((c) => {
                        const isActive = exactMatch
                          ? exactMatch.id === c.id
                          : Math.abs(obs.frequency_mhz - c.freq) < 1e-3 ||
                            (skaInstrument !== "LOW" && chips.length === instBands.length && activeBandId === c.id);
                        return (
                          <button
                            key={c.id}
                            className={isActive ? "active" : ""}
                            title={c.title}
                            onClick={() =>
                              onReceiverChange((prev) => ({
                                ...prev,
                                config: {
                                  ...prev.config,
                                  observation: {
                                    ...prev.config.observation,
                                    frequency_mhz: c.freq,
                                    bandwidth_mhz: c.bw,
                                    n_channels: 64,
                                    channel_width_mhz: null,
                                  },
                                },
                              }))
                            }
                          >
                            {c.label}
                          </button>
                        );
                      })}
                    </div>
                  </Prop>
                  {activeBand && (
                    <span className="field-note">
                      {formatReceiverBandName(presetKey, activeBand.id, activeBand.hi_mhz)} receiver:{" "}
                      <strong>{fmtFreq(activeBand.lo_mhz)} – {fmtFreq(activeBand.hi_mhz)}</strong>
                      {presetKey === "e-MERLIN" && activeBand.id === "K" ? " · 5 antennas (no Defford/Lovell)" : ""}
                    </span>
                  )}
                </>
              );
            })()}

            {specTab === "zoom" && presets && (
              <Prop label="Zoom (MHz)">
              <div className="seg seg-full seg-tight">
                {presets.zoom_widths_mhz.map((w) => (
                  <button
                    key={w}
                    className={Math.abs((obs.bandwidth_mhz ?? 0) - w) < 1e-4 ? "active" : ""}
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
                    {w}
                  </button>
                ))}
              </div>
              </Prop>
            )}

            {specTab === "line" && presets && (
              <>
              <Prop label="Line">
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
              </Prop>
              <Prop label="Redshift z">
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
              </Prop>
              {activeCube && activeCube.freq_range_mhz && (
                <button
                  className="btn btn-sm indent"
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

            <Prop label="Centre freq.">
              <Unit unit="MHz">
                <BufferedNumberInput
                  min={1}
                  step={1}
                  value={obs.frequency_mhz}
                  data-field="frequency_mhz"
                  aria-label="Centre frequency in MHz"
                    units={MHZ_UNITS}
                  onCommit={(f) => setObservation({ frequency_mhz: f })}
                />
              </Unit>
            </Prop>
            <Prop label="Grid inputs" title="Which two of bandwidth, channel count and channel width you set; the third is derived">
              <select value={gridPair} onChange={(e) => setGridPair(e.target.value as SpectralPair)} aria-label="Spectral grid inputs">
                <option value="bw-n">Bandwidth + channels</option>
                <option value="bw-width">Bandwidth + channel width</option>
                <option value="n-width">Channels + channel width</option>
              </select>
            </Prop>
            <Prop label={gridPair === "bw-n" ? "BW · N ch" : gridPair === "bw-width" ? "BW · Δν" : "N ch · Δν"}>
            <div className="pair">
              {gridPair !== "n-width" && (
                <Unit unit="MHz">
                  <BufferedNumberInput min={0.001} step={1} value={obs.bandwidth_mhz ?? grid.bandwidth}
                    aria-label="Bandwidth in MHz"
                    units={MHZ_UNITS}
                    data-field="bandwidth_mhz"
                    onCommit={(bw) => setObservation({
                      bandwidth_mhz: bw,
                      n_channels: gridPair === "bw-n" ? grid.channels : null,
                      channel_width_mhz: gridPair === "bw-width" ? grid.channelWidth : null,
                    })} />
                </Unit>
              )}
              {gridPair !== "bw-width" && (
                <Unit unit="ch">
                  <BufferedNumberInput integer min={1} max={1_000_000} step={1} value={grid.channels}
                    aria-label="Number of channels"
                    data-field="n_channels"
                    onCommit={(n) => setObservation({
                      n_channels: n,
                      bandwidth_mhz: gridPair === "bw-n" ? (obs.bandwidth_mhz ?? grid.bandwidth) : null,
                      channel_width_mhz: gridPair === "n-width" ? grid.channelWidth : null,
                    })} />
                </Unit>
              )}
              {gridPair !== "bw-n" && (
                <Unit unit="kHz">
                  <BufferedNumberInput min={0.01} step={1} value={Number((grid.channelWidth * 1000).toPrecision(10))}
                    aria-label="Channel width in kHz"
                    units={KHZ_UNITS}
                    data-field="channel_width_mhz"
                    onCommit={(khz) => setObservation({
                      channel_width_mhz: khz / 1000,
                      bandwidth_mhz: gridPair === "bw-width" ? (obs.bandwidth_mhz ?? grid.bandwidth) : null,
                      n_channels: gridPair === "n-width" ? grid.channels : null,
                    })} />
                </Unit>
              )}
            </div>
            <output className="derived-value">
              {gridPair === "bw-n" && <>Δν <strong>{sig(grid.channelWidth * 1000, 5)} kHz</strong></>}
              {gridPair === "bw-width" && <><strong>{grid.channels}</strong> channels · effective BW <strong>{Number(grid.bandwidth.toPrecision(6))} MHz</strong></>}
              {gridPair === "n-width" && <>bandwidth <strong>{Number(grid.bandwidth.toPrecision(6))} MHz</strong></>}
            </output>
            </Prop>
          </div>
        )}
      </section>

      {/* 3. Observation time */}
      <section data-section="time" className={`card-section ${open.time ? "is-open" : ""} ${focusedSection === "time" ? "focused" : ""}`}>
        <SectionHead
          title="Observation time"
          icon="clock"
          open={open.time}
          onToggle={() => toggle("time")}
          summary={`${fmtDuration(obs.observation_time_s)} · τ ${Number((state.dump_time_s ?? DEFAULT_DUMP_S).toPrecision(4))} s`}
        />
        {open.time && (
          <div className="section-body">
            <Prop label="Duration" title={`${fmtDuration(obs.observation_time_s)} (${obs.observation_time_s.toLocaleString()} s)`}>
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
                  style={{ flex: 1, minWidth: 0 }}
                />
                <select
                  aria-label="Observation duration unit"
                  value={timeUnit}
                  onChange={(e) => setTimeUnit(e.target.value as TimeUnit)}
                  style={{ width: 64, flex: "none" }}
                >
                  <option value="s">s</option>
                  <option value="min">min</option>
                  <option value="h">h</option>
                </select>
              </div>
              {(() => {
                const lo = Math.log10(60);
                const hi = Math.log10(SLIDER_MAX_S);
                const pct = (s: number) => ((Math.log10(s) - lo) / (hi - lo)) * 100;
                return (
                  <div className="slider-wrap">
                    <input
                      type="range"
                      min={lo}
                      max={hi}
                      step="any"
                      aria-label="Observation duration (log scale, up to 12 hours)"
                      value={Math.log10(Math.max(60, Math.min(SLIDER_MAX_S, obs.observation_time_s)))}
                      onChange={(e) => {
                        setSolveStatus(null);
                        setObservationTime(10 ** Number(e.target.value));
                      }}
                    />
                    <div className="slider-ticks" aria-hidden>
                      {TIME_TICKS.map(([s, label]) => {
                        const p = pct(s);
                        const style =
                          p <= 0
                            ? { left: 0, transform: "none" }
                            : p >= 100
                              ? { right: 0, transform: "none" }
                              : { left: `calc(${p}% + ${(0.5 - p / 100) * 14}px)` };
                        return (
                          <span key={label} style={style}>
                            {label}
                          </span>
                        );
                      })}
                    </div>
                  </div>
                );
              })()}
            </Prop>

            {(() => {
              const dumpS = state.dump_time_s ?? DEFAULT_DUMP_S;
              const pbTimePeak = estimate?.smearing?.primary_beam_half_power?.time_peak;
              const nDumps = estimate?.sampling.n_timesteps ?? Math.max(1, Math.floor(obs.observation_time_s / dumpS));
              const setDump = (v: number) =>
                onChange((prev) => ({ ...prev, dump_time_s: Math.max(0.05, Math.min(3600, v)) }));
              return (
                <Prop
                  label="Dump τ"
                  title="Correlator integration (dump) time; PB edge retention is the per-sample time-smearing model's azimuthal mean (Estimate)"
                >
                  <div className="inline-fields">
                    <Unit unit="s" width={64}>
                    <BufferedNumberInput
                      min={0.05}
                      max={3600}
                      step={1}
                      value={dumpS}
                      format={fmtSig(5)}
                      data-field="dump_time_s"
                      aria-label="Correlator integration dump time in seconds"
                      onCommit={setDump}
                    />
                    </Unit>
                    <div className="seg seg-full seg-tight" style={{ flex: 1, minWidth: 0 }}>
                      {DUMP_PRESETS.map((d) => (
                        <button
                          key={d}
                          type="button"
                          className={Math.abs(dumpS - d) < 1e-4 ? "active" : ""}
                          title={d === DEFAULT_DUMP_S ? "SKASim 0.5 pipeline default (~8 s dumps)" : `Set dump time to ${d} s`}
                          onClick={() => setDump(d)}
                        >
                          {d === 0.5 ? "½" : d}
                        </button>
                      ))}
                    </div>
                  </div>
                  <output className="derived-value">
                    {nDumps.toLocaleString()} dumps
                    {pbTimePeak != null && (
                      <span title="Azimuthal mean over position angle of the per-sample time-smearing model at the primary-beam half-power radius (Estimate)">
                        {" · PB edge retention (azimuthal mean) "}
                        <ProvenanceBadge provenance="estimate" />{" "}
                        <strong style={{ color: pbTimePeak < 0.95 ? "var(--amber)" : undefined }}>
                          {(pbTimePeak * 100).toFixed(1)}%
                        </strong>
                      </span>
                    )}
                    {(dumpS < 7.5 || dumpS > 8.5) && " · SKASim 0.5 pipeline uses ~8 s dumps"}
                  </output>
                </Prop>
              );
            })()}

            {(() => {
              const s = estimate?.sampling;
              const excluded = s?.n_timesteps_up != null && s.n_timesteps_up !== s.n_timesteps;
              return (
                <Prop
                  label="Min elevation"
                  title="Elevation limit (Estimate): uv coverage, PSF, noise and preview use only the track time above it. SKASim 0.5 simulates the whole track."
                >
                  <div className="inline-fields">
                    <Unit unit="°" width={64}>
                      <BufferedNumberInput
                        min={0}
                        max={85}
                        step={5}
                        value={state.min_el_deg}
                        data-field="min_el_deg"
                        aria-label="Minimum elevation in degrees"
                        onCommit={(v) => onChange((prev) => ({ ...prev, min_el_deg: Math.max(0, Math.min(85, v)) }))}
                      />
                    </Unit>
                  </div>
                  <output className="derived-value">
                    {s?.on_source_time_s != null ? (
                      <>
                        <ProvenanceBadge provenance="estimate" />{" "}
                        <strong style={{ color: excluded ? "var(--amber)" : undefined }}>
                          {fmtDuration(s.on_source_time_s)}
                        </strong>
                        {" on source"}
                        {excluded
                          ? ` (${s.n_timesteps_up!.toLocaleString()} of ${s.n_timesteps.toLocaleString()} dumps above ${state.min_el_deg}°)`
                          : ` · whole track above ${state.min_el_deg}°`}
                      </>
                    ) : (
                      "Track time below this limit is excluded"
                    )}
                  </output>
                </Prop>
              );
            })()}

            <Prop label="Time for rms" title="Solve the observation duration that reaches a target image rms (µJy/beam)">
              <div className="inline-fields">
                <Unit unit="µJy" width={84}>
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
                  aria-label="Target rms in µJy per beam"
                />
                </Unit>
                <select
                  value={rmsMode}
                  onChange={(e) => {
                    setRmsMode(e.target.value as SolveMode);
                    setSolveStatus(null);
                  }}
                  style={{ flex: 1, minWidth: 0 }}
                  title={`Auto: per-channel rms for cube passes, continuum rms otherwise (now: ${estimate?.spectral_mode === "cube" ? "per channel" : "continuum"})`}
                >
                  <option value="auto">Auto</option>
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
            </Prop>
          </div>
        )}
      </section>

      {/* 4. Target & sky models */}
      <section data-section="models" className={`card-section ${open.models ? "is-open" : ""} ${focusedSection === "models" ? "focused" : ""}`}>
        <SectionHead
          title="Target & sky models"
          icon="target"
          open={open.models}
          onToggle={() => toggle("models")}
          summary={`${state.config.center?.trim() ||
            (estimate ? fmtRaDecShort(estimate.center_ra_deg, estimate.center_dec_deg) : "No target")} · ${
            models.filter((m) => m.enabled).length}/${models.length}`}
          summaryTitle={`${models.filter((m) => m.enabled).length} of ${models.length} sky models enabled`}
        />
        {open.models && (
          <div className="section-body">
            <Prop label="Phase centre" title="RA / Dec or a name. Enter looks an unknown name up online (CDS Sesame).">
              <input
                className="mono"
                aria-label="Phase centre (RA / Dec)"
                value={targetInput}
                data-field="center"
                onChange={(e) => setTargetInput(e.target.value)}
                onBlur={() => {
                  if (targetInput.trim() !== failedTargetRef.current) void commitTargetInput();
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    void commitTargetInput(e.currentTarget.value, true);
                    e.currentTarget.blur();
                  }
                }}
                placeholder="10h00m00s -30d00m00s · blank = model centre"
              />
              {targetLookup && <span className="field-note" role="status">Looking up “{targetLookup}” online…</span>}
              {targetMsg && <span className="field-note warn" role="alert">{targetMsg}</span>}
            </Prop>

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
                const readDrop = captureDroppedPayload(e.dataTransfer);
                void readDrop().then(({ directories, files }) => {
                  if (files.length) void onUploadFiles(files);
                  if (directories.length) void onUploadDirectories(directories);
                });
              }}
            >
              <div className="dropzone-label">
                <Icon name="upload" size={15} className="dropzone-icon" />
                <span>
                  Drop models or{" "}
                  <label className="dropzone-link" title="Select one or more FITS images/cubes, α maps, or JSON/CSV/TSV/VOTable catalogues">
                    <u>browse files</u>
                    <input
                      type="file"
                      accept=".fits,.fit,.fts,.json,.csv,.tsv,.txt,.vot,.votable,.xml"
                      multiple
                      className="file-input"
                      aria-label="Add sky model files"
                      onChange={(e) => {
                        const list = Array.from(e.target.files ?? []);
                        if (list.length) void onUploadFiles(list);
                        e.target.value = "";
                      }}
                    />
                  </label>
                  {" / "}
                  <label className="dropzone-link" title="Select a CASA image directory (.model, .image, .tt0, .tt1)">
                    <u>folder</u>
                    <input
                      type="file"
                      {...({ webkitdirectory: "", directory: "" } as Record<string, string>)}
                      multiple
                      className="file-input"
                      aria-label="Add a CASA image folder"
                      onChange={(e) => {
                        const entries = filesToDirEntries(e.target.files);
                        if (entries.length) void onUploadDirectories([entries]);
                        e.target.value = "";
                      }}
                    />
                  </label>
                </span>
              </div>
            </div>

            {allowLocalPaths && (
              <div className="inline-fields">
                <input
                  id="server-model-path"
                  aria-label="Server model path"
                  value={localPath}
                  onChange={(e) => setLocalPath(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && localPath.trim()) {
                      e.preventDefault();
                      const p = localPath.trim();
                      void onAttachLocalPath(p).then((ok) => {
                        if (ok) setLocalPath("");
                      });
                    }
                  }}
                  placeholder="Or path on server (FITS, cube, catalogue, .model)…"
                  title="Read directly from server disk without uploading (comma-separated for image + spectral index)"
                  style={{ flex: 1 }}
                />
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={!localPath.trim()}
                  title="Read directly from server disk without uploading a copy"
                  onClick={async () => {
                    const ok = await onAttachLocalPath(localPath.trim());
                    if (ok) setLocalPath("");
                  }}
                >
                  Add
                </button>
              </div>
            )}

            <Prop
              label="Demo field"
              title="Add the three demo models at the current phase centre, or build a custom inline source model"
            >
              <div className="inline-fields">
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ flex: 1 }}
                  disabled={demoBusy}
                  title="Add the three demo models at the current phase centre"
                  onClick={() => void addDemoField()}
                >
                  {demoBusy ? "Adding…" : "Add demo field"}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ flex: 1 }}
                  title="Open the Quick Source Builder to create a custom point or Gaussian source model"
                  onClick={() => onOpenBuilder()}
                >
                  Create source…
                </button>
              </div>
              {demoNotice && (
                <div role="status" className="field-note">
                  {demoNotice}
                </div>
              )}
            </Prop>

            <Prop
              label="Background"
              title="Generate a synthetic extragalactic radio-source catalogue around the current phase centre (counts: Matthews et al. 2021; sizes: Windhorst et al. 1990 + 1″ median floor)"
            >
              <div className="inline-fields">
                <select
                  aria-label="Background field diameter"
                  value={bgSizeMode}
                  onChange={(e) => setBgSizeMode(e.target.value)}
                  title="Field diameter as a percentage of the primary-beam FWHM (10–200%) or an explicit diameter in degrees"
                  style={{ flex: 1, minWidth: 0 }}
                >
                  {BG_PB_FRACTION_OPTIONS.map((f) => (
                    <option key={f} value={String(f)}>
                      {Math.round(f * 100)}% PB
                    </option>
                  ))}
                  <option value="deg">Degrees…</option>
                </select>
                {bgSizeMode === "deg" && (
                  <Unit unit="°" width={88}>
                    <BufferedNumberInput
                      aria-label="Background field diameter in degrees"
                      title={`Circular field diameter in degrees (${BG_FIELD_DEG_MIN}–${BG_FIELD_DEG_MAX}°)`}
                      min={BG_FIELD_DEG_MIN}
                      max={BG_FIELD_DEG_MAX}
                      step={0.1}
                      value={bgDiameterDeg}
                      onCommit={(v) => {
                        bgDiameterDegRef.current = v;
                        setBgDiameterDeg(v);
                      }}
                    />
                  </Unit>
                )}
              </div>
              <div className="inline-fields">
                <select
                  aria-label="Background source density"
                  value={bgDensity}
                  onChange={(e) => setBgDensity(Number(e.target.value))}
                  title="Host surface density in sources/deg² and equivalent 1.4 GHz flux limit S_min from Matthews et al. (2021) counts (1 µJy floor; capped at 30,000 hosts)"
                  style={{ flex: 1, minWidth: 0 }}
                >
                  {BG_DENSITY_OPTIONS.map((opt) => (
                    <option key={opt.density} value={opt.density}>
                      {opt.label} /deg² (S₁.₄ &gt; {opt.fluxLimitLabel})
                    </option>
                  ))}
                </select>
              </div>
              <div className="inline-fields">
                <select
                  aria-label="Background realization seed"
                  value={bgSeed}
                  onChange={(e) => setBgSeed(Number(e.target.value))}
                  title="Realization seed (same inputs and seed produce the identical catalogue)"
                  style={{ width: 80, flex: "none" }}
                >
                  {[1, 2, 3, 4, 5].map((s) => (
                    <option key={s} value={s}>
                      Seed {s}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ flex: 1 }}
                  disabled={bgBusy}
                  title="Generate a synthetic extragalactic radio-source catalogue around the current phase centre (counts: Matthews et al. 2021; 1 µJy flux floor at 1.4 GHz; hard cap 30,000 hosts)"
                  onClick={() => void addBackgroundSources()}
                >
                  {bgBusy ? "Generating…" : "Add background sources"}
                </button>
              </div>
              <label className="check-label" style={{ whiteSpace: "normal" }}>
                <input type="checkbox" checked={bgExtended} onChange={(e) => setBgExtended(e.target.checked)} />
                Include extended radio galaxies
              </label>
              {bgNotice && (
                <div
                  role="status"
                  className={bgNotice.warn ? "field-note warn" : "field-note"}
                >
                  {bgNotice.text}
                </div>
              )}
            </Prop>

            {modelError && <div role="alert" className="badge-err">{modelError}</div>}
            {models.map((m) => {
              const det = estimate?.detectability.find((d) =>
                d.model_id ? d.model_id === m.model_id : d.name === m.name,
              );
              const isExp = expandedModel === m.model_id;
              const mBounds = combinedModelBounds([m]);
              return (
                <div className="model-row" key={m.model_id}>
                  <div className="model-row-top">
                    <span className="color-swatch" style={{ background: modelColor(m.color_index) }} />
                    <input
                      type="checkbox"
                      aria-label={`Use the sky model ${m.name}`}
                      checked={m.enabled}
                      onChange={(e) => void onToggleModel(m.model_id, e.target.checked)}
                    />
                    <button
                      className="model-name"
                      onClick={() => setExpandedModel(isExp ? null : m.model_id)}
                      aria-expanded={isExp}
                      title={m.description ? `${m.name} — ${m.description}` : m.name}
                    >
                      {m.name}
                    </button>
                    {m.moved && (
                      <button
                        type="button"
                        className="model-moved-tag"
                        disabled={movingModelId === m.model_id}
                        title={`Moved from ${m.original_center_str ?? "original position"} — click to restore original position`}
                        aria-label={`Restore ${m.name} to original position`}
                        onClick={() => void runRestoreModel(m.model_id)}
                      >
                        moved
                      </button>
                    )}
                    <span className="model-size">{m.size_token}</span>
                    {mBounds && (
                      <>
                        <button
                          type="button"
                          className="btn btn-sm btn-ghost model-action-icon"
                          aria-label={`Fix phase centre to ${m.name}`}
                          title={`Fix phase centre to ${m.name} (${mBounds.centerStr})`}
                          onClick={() => applyModelBounds(mBounds, false)}
                        >
                          <IconCrosshair />
                        </button>
                        {mBounds.fovDeg != null && (
                          <button
                            type="button"
                            className="btn btn-sm btn-ghost model-action-icon"
                            aria-label={`Fix phase centre & FoV to ${m.name}`}
                            title={`Fix phase centre & FoV to ${m.name} (${mBounds.centerStr}, ${Number(mBounds.fovDeg.toPrecision(3))}°)`}
                            onClick={() => applyModelBounds(mBounds, true)}
                          >
                            <IconFrameFov />
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn btn-sm btn-ghost model-action-icon"
                          disabled={!canMoveToPhaseCenter || movingModelId === m.model_id}
                          aria-label={`Move ${m.name} to phase centre`}
                          title="Move model to phase centre"
                          onClick={() => void runMoveModel(m.model_id)}
                        >
                          <IconMoveToCenter />
                        </button>
                      </>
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
                      onClick={() => {
                        if (m.model_id === "synthetic_background") setBgNotice(null);
                        void onDeleteModel(m.model_id);
                      }}
                      title="Remove model"
                    >
                      ✕
                    </button>
                  </div>
                  {isExp && (
                    <div className="model-details">
                      {m.description && <div>{m.description}</div>}
                      <div>
                        Type: <code>{m.kind}</code>
                        {m.has_alpha ? " (+ α map)" : ""}
                      </div>
                      {mBounds && (
                        <div>
                          Centre:{" "}
                          <span className="mono">
                            {m.center_str ?? fmtSkasimCenter(mBounds.raDeg, mBounds.decDeg)}
                          </span>
                          {mBounds.fovDeg != null && ` · Span ${Number(mBounds.fovDeg.toPrecision(3))}°`}
                          {m.moved && m.original_center_str && (
                            <div className="model-orig-center">
                              Original centre: <span className="mono">{m.original_center_str}</span>
                            </div>
                          )}
                          <div className="button-row" style={{ marginTop: 4 }}>
                            <button
                              type="button"
                              className="btn btn-sm"
                              title={`Fix phase centre to ${m.name} (${mBounds.centerStr})`}
                              onClick={() => applyModelBounds(mBounds, false)}
                            >
                              <IconCrosshair /> Fix centre
                            </button>
                            {mBounds.fovDeg != null && (
                              <button
                                type="button"
                                className="btn btn-sm"
                                title={`Fix phase centre & FoV to ${m.name} (${mBounds.centerStr}, ${Number(mBounds.fovDeg.toPrecision(3))}°)`}
                                onClick={() => applyModelBounds(mBounds, true)}
                              >
                                <IconFrameFov /> Fix centre &amp; FoV
                              </button>
                            )}
                            <button
                              type="button"
                              className="btn btn-sm"
                              disabled={!canMoveToPhaseCenter || movingModelId === m.model_id}
                              title="Move model to phase centre"
                              onClick={() => void runMoveModel(m.model_id)}
                            >
                              <IconMoveToCenter /> Move to phase centre
                            </button>
                            {m.moved && (
                              <button
                                type="button"
                                className="btn btn-sm"
                                disabled={movingModelId === m.model_id}
                                title={`Restore original position (${m.original_center_str ?? ""})`}
                                onClick={() => void runRestoreModel(m.model_id)}
                              >
                                <Icon name="reset" size={13} /> Restore original position
                              </button>
                            )}
                            {m.kind === "component_sky_model" && (
                              <button
                                type="button"
                                className="btn btn-sm"
                                title={`Download SKASim catalogue JSON for ${m.name}`}
                                disabled={!sessionId}
                                onClick={() => void downloadCatalogue(m)}
                              >
                                Download JSON
                              </button>
                            )}
                          </div>
                        </div>
                      )}
                      {!mBounds && m.kind === "component_sky_model" && (
                        <div className="button-row" style={{ marginTop: 4 }}>
                          <button
                            type="button"
                            className="btn btn-sm"
                            title={`Download SKASim catalogue JSON for ${m.name}`}
                            disabled={!sessionId}
                            onClick={() => void downloadCatalogue(m)}
                          >
                            Download JSON
                          </button>
                        </div>
                      )}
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
                              if (f) void onUploadFiles([f], m.model_id);
                              e.target.value = "";
                            }}
                          />
                        </label>
                      )}
                      {m.kind === "casa_taylor_terms" && (
                        <label
                          className="btn btn-sm"
                          style={{ marginTop: 4 }}
                          title="Attach a companion .tt1 CASA image folder for spectral-index (α = tt1 / tt0) scaling"
                        >
                          Attach .tt1 folder…
                          <input
                            type="file"
                            {...({ webkitdirectory: "", directory: "" } as Record<string, string>)}
                            multiple
                            style={{ display: "none" }}
                            onChange={(e) => {
                              const entries = filesToDirEntries(e.target.files);
                              if (entries.length) void onUploadDirectories([entries], m.model_id);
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
          title="Imaging passes"
          icon="image"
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
              <button className="chip" onClick={() => duplicatePass(activePass.tag)}
                title={`Add a copy of “${activePass.tag}” with the same settings and WSClean flags`}>
                Duplicate
              </button>
              {state.config.imaging.length > 1 && (
                <button className="chip btn-danger" onClick={() => removePass(activePass.tag)}>
                  − Remove
                </button>
              )}
            </div>
            <Prop label="Name">
              <PassNameInput
                key={activePass.tag}
                tag={activePass.tag}
                others={state.config.imaging.filter((p) => p !== activePass).map((p) => p.tag)}
                onRename={(name) => renamePass(activePass.tag, name)}
              />
            </Prop>

            <Prop label="Imager">
              <div className="seg seg-full">
                {(["wsclean", "oskar-dirty"] as const).map((imager) => (
                  <button
                    key={imager}
                    type="button"
                    data-field={activePass.imager === imager ? "imager" : undefined}
                    className={activePass.imager === imager ? "active" : ""}
                    onClick={() =>
                      updatePass({ imager, spectral_mode: imager === "oskar-dirty" && activePass.spectral_mode === "cube"
                        ? "auto" : (activePass.spectral_mode ?? "auto") })
                    }
                  >
                    {imager === "wsclean" ? "WSClean" : "OSKAR dirty"}
                  </button>
                ))}
              </div>
            </Prop>
            <Prop label="Mode">
              <div className="seg seg-full">
                {(["auto", "continuum", "cube"] as const).map((mode) => (
                  <button
                    key={mode}
                    type="button"
                    disabled={mode === "cube" && activePass.imager === "oskar-dirty"}
                    className={(activePass.spectral_mode ?? "auto") === mode ? "active" : ""}
                    title={
                      mode === "auto"
                        ? "SKASim picks: a spectral cube when a cube model is enabled and the imager is WSClean, continuum otherwise"
                        : mode === "cube" && activePass.imager === "oskar-dirty"
                          ? "The OSKAR dirty imager makes continuum images only"
                          : mode === "continuum" ? "Continuum (MFS) image" : "Spectral cube"
                    }
                    onClick={() => updatePass({ spectral_mode: mode })}
                  >
                    {mode === "auto" ? "Auto" : mode === "continuum" ? "Continuum" : "Cube"}
                  </button>
                ))}
              </div>
            </Prop>

            <Prop label="Geometry" title="Which two of FoV, pixel count and cell size you set; the third is derived">
              <select value={geometryPair} aria-label="Image geometry inputs"
                onChange={(e) => setGeometry(e.target.value as GeometryPair, { fov, pixels, cell })}>
                <option value="fov-pixels">FoV + pixels</option>
                <option value="fov-cell">FoV + cell</option>
                <option value="pixels-cell">Pixels + cell</option>
              </select>
            </Prop>
            <Prop label={geometryPair === "fov-pixels" ? "FoV · pixels" : geometryPair === "fov-cell" ? "FoV · cell" : "Pixels · cell"}>
            <div className="pair">
              {geometryPair !== "pixels-cell" && (
                <Unit unit="°">
                  <BufferedNumberInput min={0.001} max={180} step={0.1} value={fov} format={fmtSig(8)}
                    data-field="fov_deg" aria-label="Field of view in degrees"
                    onCommit={(v) => setGeometry(geometryPair, { fov: v, pixels, cell })} />
                </Unit>
              )}
              {geometryPair !== "fov-cell" && (
                  <select
                    value={pixels}
                    data-field="pixels"
                    aria-label="Image size in pixels"
                    onChange={(e) => setGeometry(geometryPair, { fov, pixels: Number(e.target.value), cell })}
                  >
                    {!PIXEL_CHOICES.includes(pixels) && <option value={pixels}>{pixels} (custom)</option>}
                    {PIXEL_CHOICES.map((n) => (
                      <option key={n} value={n}>{n.toLocaleString()} px</option>
                    ))}
                  </select>
              )}
              {geometryPair !== "fov-pixels" && (
                <Unit unit="″">
                  <BufferedNumberInput min={0.0001} step={0.1} value={Number(cell.toPrecision(8))} format={fmtSig(8)}
                    data-field="cell_size_arcsec" aria-label="Cell size in arcseconds"
                    onCommit={(v) => setGeometry(geometryPair, { fov, pixels, cell: v })} />
                </Unit>
              )}
            </div>
            </Prop>
            <Prop label="Suggest" title="Auto-fill the image geometry from the primary beam and the PSF">
            <div className="geometry-actions" role="group" aria-label="Auto-fill image geometry">
              <button
                type="button"
                className="btn btn-sm btn-geom"
                disabled={!(pbForPass && pbForPass > 0)}
                onClick={setFovToPb}
                title={pbForPass
                  ? `Set FoV to the primary-beam FWHM (${fmtDeg(pbForPass)} at ${fmtFreq(obs.frequency_mhz)})`
                  : "Waiting for the estimate of this pass"}
              >
                FoV{pbForPass ? ` (${fmtDeg(pbForPass)})` : ""}
              </button>
              <button
                type="button"
                className="btn btn-sm btn-geom"
                disabled={!(psfMinForPass && psfMinForPass > 0)}
                onClick={setDefaultCell}
                title={psfMinForPass
                  ? `Set cell = PSF minor axis / 5 = ${fmtAngleArcsec(psfMinForPass / 5)}; ` +
                    "SKASim derives the next power-of-two pixel count" +
                    (cellFixGeometry(psfMinForPass).trimmed
                      ? ` (FoV trimmed to ${fmtDeg(cellFixGeometry(psfMinForPass).fov)} to stay within ${MAX_IMAGE_PX.toLocaleString()} px)`
                      : "")
                  : "Waiting for the estimate of this pass"}
              >
                Cell{psfMinForPass ? ` (${fmtAngleArcsec(psfMinForPass / 5)})` : ""}
              </button>
              <button
                type="button"
                className="btn btn-sm btn-geom btn-geom-primary"
                disabled={!geometry}
                onClick={suggestPass}
                title="Suggest both FoV (from primary beam) and cell/pixels (from PSF)"
              >
                FoV + Cell
              </button>
            </div>
            </Prop>
            <output className="derived-value indent">
              {geometryPair === "fov-pixels" && `Derived cell ${(fov * 3600 / pixels).toPrecision(4)}″`}
              {geometryPair === "fov-cell" && (roundedPixels != null && roundedPixels > 16384
                ? "Derived image exceeds 16384 pixels"
                : `Derived pixels ${pixels} (rounded up to a power of two) · effective FoV ${(pixels * cell / 3600).toPrecision(4)}°`)}
              {geometryPair === "pixels-cell" && `Derived FoV ${(pixels * cell / 3600).toPrecision(4)}°`}
              {pxPerBeam != null && !underSampled && ` · ${pxPerBeam.toFixed(1)} px/beam`}
            </output>
            {geometryPair === "fov-cell" && requiredPixels != null && requiredPixels > MAX_IMAGE_PX && !underSampled && cell > 0 && (() => {
              const fitFov = Number(((MAX_IMAGE_PX * cell * 0.999) / 3600).toPrecision(5));
              return (
                <div className="inline-hint sampling-hint" role="note">
                  <span>
                    <b>⚠ Image exceeds {MAX_IMAGE_PX.toLocaleString()} px</b> (FoV {fmtDeg(fov)} at cell {fmtAngleArcsec(cell)}{" "}
                    needs {Math.ceil(requiredPixels).toLocaleString()} px). SKASim cannot image this pass.
                  </span>
                  <div className="hint-actions">
                    <button
                      className="btn btn-sm btn-primary"
                      onClick={() => setGeometry("fov-cell", { fov: fitFov, pixels, cell })}
                      title={`Keep the cell and shrink the FoV to the largest that fits ${MAX_IMAGE_PX.toLocaleString()} px`}
                    >
                      Fit FoV ({fmtDeg(fitFov)})
                    </button>
                  </div>
                </div>
              );
            })()}
            {underSampled && pxPerBeam != null && refBeamArcsec != null && (
              <div className="inline-hint sampling-hint" role="note">
                <span>
                  <b>⚠ PSF under-sampled</b>{" "}
                  ({pxPerBeam.toFixed(1)} px/beam — cell {fmtAngleArcsec(cell)} vs {fmtAngleArcsec(refBeamArcsec)}{" "}
                  {beamFromPsf ? "beam" : "beam ≈ λ/B_max"}; aim for ≥ 3–5 px/beam)
                  {neededPx != null && neededPx > MAX_IMAGE_PX && trimmedFovAtFix != null && (
                    <>
                      {" — "}FoV {fmtDeg(fov)} exceeds {MAX_IMAGE_PX.toLocaleString()} px at PSF/5: <i>Fix</i> sets
                      cell = PSF/5 and trims the FoV to {fmtDeg(trimmedFovAtFix)} so the image fits.
                    </>
                  )}
                </span>
                <div className="hint-actions">
                  <button
                    className="btn btn-sm btn-primary"
                    onClick={fixCellFromBeam}
                    title={`Switch to FoV + Cell with cell = ${fmtAngleArcsec(refBeamArcsec / 5)}; SKASim derives the next power-of-two pixel count` +
                      (trimmedFovAtFix != null && trimmedFovAtFix < fov ? ` (FoV trimmed to ${fmtDeg(trimmedFovAtFix)})` : "")}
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
              <div className="field-note warn" role="note">
                FoV is {fovMismatch < 1 ? `${(fovMismatch * 100).toPrecision(2)}%` : `${fovMismatch.toPrecision(2)}×`} of PB ({fmtDeg(pbFwhmDeg)})
              </div>
            )}
            <Prop label="Briggs robust" title={activePass.imager === "oskar-dirty" ? "The OSKAR dirty imager uses natural weighting" : "-2 ≈ uniform · 0 · +2 ≈ natural"}>
              <div className="inline-fields">
                <RobustSliderScale>
                  <input
                    type="range"
                    min={-2}
                    max={2}
                    step={0.1}
                    aria-label="Briggs robust"
                    disabled={activePass.imager === "oskar-dirty"}
                    value={activePass.robust ?? 0}
                    data-field="robust"
                    onChange={(e) => updatePass({ robust: Number(e.target.value) })}
                  />
                </RobustSliderScale>
                <span className="range-readout">{(activePass.robust ?? 0).toFixed(1)}</span>
              </div>
            </Prop>
            <Prop label="uv range" className="field-uvrange">
              {uvRange ? (
                <UvRangeSlider
                  compact
                  lo={uvRange.lo}
                  hi={uvRange.hi}
                  min={uvCut.min}
                  max={uvCut.max}
                  lambdaM={uvLambdaM}
                  disabledReason={uvCutDisabledReason}
                  onCommit={onUvCutChange}
                />
              ) : (
                <span className="field-note">computing…</span>
              )}
            </Prop>

            {activePass.imager === "wsclean" && (() => {
              const advSummary = [
                activePass.clean_iterations != null && activePass.clean_iterations !== 5000
                  ? `${activePass.clean_iterations.toLocaleString()} iter`
                  : null,
                activePass.mgain != null ? `mgain ${activePass.mgain}` : null,
                activePass.auto_mask != null ? `mask ${activePass.auto_mask}σ` : null,
                activePass.auto_threshold != null ? `thresh ${activePass.auto_threshold}σ` : null,
                activePass.multiscale ? "multiscale" : null,
                activePass.multiscale_scales?.length ? `scales ${activePass.multiscale_scales.join(",")}` : null,
                activePass.channels_out != null ? `${activePass.channels_out} ch` : null,
                activePass.padding != null ? `pad ${activePass.padding}` : null,
                activePass.threads != null ? `j=${activePass.threads}` : null,
                activePass.join_channels === false ? "no-join" : null,
                activePass.local_rms === false ? "no-local-rms" : null,
              ].filter(Boolean);
              return (
                <details className="adv-params">
                  <summary>
                    <span>Additional WSClean parameters</span>
                    {advSummary.length > 0 && (
                      <span className="adv-params-summary">{advSummary.join(" · ")}</span>
                    )}
                  </summary>
                  <div className="adv-params-body">
                    <div className="field-row">
                      <label className="field">
                        CLEAN iterations
                        <BufferedNumberInput
                          integer
                          min={0}
                          max={100_000_000}
                          step={1000}
                          value={activePass.clean_iterations ?? 5000}
                          data-field="clean_iterations"
                          onCommit={(n) => updatePass({ clean_iterations: n })}
                        />
                      </label>
                      <label className="field">
                        mgain
                        <BufferedNumberInput
                          min={0.01}
                          max={1}
                          step={0.1}
                          allowEmpty
                          placeholder="0.8"
                          value={activePass.mgain ?? null}
                          onClear={() => updatePass({ mgain: null })}
                          onCommit={(v) => updatePass({ mgain: v })}
                        />
                      </label>
                    </div>
                    <div className="field-row">
                      <label className="field">
                        Auto-mask (σ)
                        <BufferedNumberInput
                          min={0}
                          step={0.5}
                          allowEmpty
                          placeholder="3.0"
                          value={activePass.auto_mask ?? null}
                          onClear={() => updatePass({ auto_mask: null })}
                          onCommit={(v) => updatePass({ auto_mask: v })}
                        />
                      </label>
                      <label className="field">
                        Auto-threshold (σ)
                        <BufferedNumberInput
                          min={0}
                          step={0.5}
                          allowEmpty
                          placeholder="0.3"
                          value={activePass.auto_threshold ?? null}
                          onClear={() => updatePass({ auto_threshold: null })}
                          onCommit={(v) => updatePass({ auto_threshold: v })}
                        />
                      </label>
                    </div>
                    <div className="field-row">
                      <label className="field">
                        Channels out
                        <BufferedNumberInput
                          integer
                          min={1}
                          max={16384}
                          step={1}
                          allowEmpty
                          placeholder="auto"
                          value={activePass.channels_out ?? null}
                          onClear={() => updatePass({ channels_out: null })}
                          onCommit={(v) => updatePass({ channels_out: v })}
                        />
                      </label>
                      <div className="adv-checks">
                        <label className="check-label">
                          <input
                            type="checkbox"
                            checked={activePass.multiscale === true}
                            onChange={(e) => updatePass({ multiscale: e.target.checked })}
                          />
                          Multiscale
                        </label>
                        <label className="check-label">
                          <input
                            type="checkbox"
                            checked={activePass.join_channels !== false}
                            onChange={(e) => updatePass({ join_channels: e.target.checked ? null : false })}
                          />
                          Join channels
                        </label>
                        <label className="check-label">
                          <input
                            type="checkbox"
                            checked={activePass.local_rms !== false}
                            onChange={(e) => updatePass({ local_rms: e.target.checked ? null : false })}
                          />
                          Local RMS
                        </label>
                      </div>
                    </div>
                  </div>
                </details>
              );
            })()}

            {(() => {
              const formattedFlags = formatWscleanFlagsLines(activePass, state.extra_flags[activePass.tag]);
              const shownFlags = flagsFocused ? flagsDraft : formattedFlags;
              const lineCount = Math.max(3, Math.min(8, shownFlags ? shownFlags.split("\n").length + (flagsFocused ? 1 : 0) : 3));
              const applyFlagsText = (text: string) => {
                const tag = activePass.tag;
                const { patch, cleanedExtra } = parseWscleanFlagsEditor(text, activePass);
                onChange((prev) => ({
                  ...prev,
                  extra_flags: { ...prev.extra_flags, [tag]: cleanedExtra },
                  config: {
                    ...prev.config,
                    imaging: prev.config.imaging.map((p) =>
                      p.tag === tag ? { ...p, ...patch } : p,
                    ),
                  },
                }));
              };
              return (
                <div className="field">
                  <label>Extra WSClean flags (non-default, one per line)</label>
                  <textarea
                    className="mono wsclean-flags-box"
                    rows={lineCount}
                    value={shownFlags}
                    disabled={activePass.imager === "oskar-dirty"}
                    data-field="extra_flags"
                    spellCheck={false}
                    placeholder={"-pol I\n-taper-gaussian 6asec\n-minuv-l 100"}
                    title="Two-way sync with the additional WSClean parameters above (commit on blur or Ctrl/Cmd+Enter, Esc to revert)"
                    onFocus={() => {
                      skipFlagsBlurRef.current = false;
                      setFlagsDraft(formattedFlags);
                      setFlagsFocused(true);
                    }}
                    onChange={(e) => {
                      setFlagsDraft(e.target.value);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                        e.preventDefault();
                        applyFlagsText(flagsDraft);
                      } else if (e.key === "Escape") {
                        e.preventDefault();
                        skipFlagsBlurRef.current = true;
                        setFlagsDraft(formattedFlags);
                        setFlagsFocused(false);
                        e.currentTarget.blur();
                      }
                    }}
                    onBlur={() => {
                      if (skipFlagsBlurRef.current) {
                        skipFlagsBlurRef.current = false;
                        setFlagsFocused(false);
                        return;
                      }
                      if (flagsDraft !== formattedFlags) {
                        applyFlagsText(flagsDraft);
                      }
                      setFlagsFocused(false);
                    }}
                  />
                </div>
              );
            })()}
          </div>
        )}
      </section>

      {/* 6. Noise & Engine */}
      <section data-section="noise" className={`card-section ${open.noise ? "is-open" : ""} ${focusedSection === "noise" ? "focused" : ""}`}>
        <SectionHead
          title="Noise & engine"
          icon="noise"
          open={open.noise}
          onToggle={() => toggle("noise")}
          summary={`${noiseSummary} · ${state.exact ? "Exact" : "Fast"}`}
        />
        {open.noise && (
          <div className="section-body">
            <Prop label="Thermal noise">
              <select
                value={noiseMode}
                aria-label="Thermal noise mode"
                disabled={sefdBusy}
                onChange={(e) => {
                  const mode = e.target.value;
                  const file = state.config.noise_injection?.sefd_file?.trim() || (defaultSefd ?? undefined);
                  changeNoiseMode(mode, file);
                }}
              >
                <option value="inject">SEFD injection (SKASim)</option>
                <option value="range">OSKAR visibility noise range</option>
                <option value="oskar">OSKAR telescope-model noise</option>
                <option value="none">Noiseless</option>
              </select>
            </Prop>

            {instrument === "LOW" && (
              <Prop label="SEFD model">
                <select value={state.low_model} aria-label="LOW SEFD model" onChange={(e) => {
                  const low_model = e.target.value as PlannerState["low_model"];
                  onReceiverChange((prev) => ({ ...prev, low_model }));
                }}>
                  <option value="braun2019_anchored">Braun 2019 (anchored)</option>
                  <option value="skasim_flat">SKASim flat 5283 Jy</option>
                  {state.low_model === "poc_v21" && <option value="poc_v21">PoC v2.1 (legacy)</option>}
                </select>
              </Prop>
            )}
            <Prop label="SEFD file">
              <BufferedTextInput className="mono" data-field="sefd_file" aria-label="SEFD file" value={state.config.noise_injection?.sefd_file ?? ""}
                disabled={sefdBusy}
                placeholder="Path to station SEFD JSON"
                title={defaultSefd ? "Press Enter to apply. Empty: the default table." : "Press Enter to apply."}
                onCommit={(text) => {
                  // Cleared: back to the telescope's own table. A path for a telescope without
                  // noise data is the noise level it was waiting for.
                  const sefd_file = text.trim() || defaultSefd;
                  onChange((prev) => {
                    const noise = prev.config.noise_injection;
                    return {
                      ...prev,
                      config: {
                        ...prev.config,
                        noise_injection: {
                          enabled: !!sefd_file && (!!noise?.enabled || (noSefdData && noiseMode === "none")),
                          sefd_file,
                          eta_c: noise?.eta_c ?? 0.88,
                        },
                      },
                    };
                  });
                }} />
            </Prop>
            {!isSka && !isLitSefd ? (
              // Non-SKA telescopes without literature SEFD tables: SKASim either bundles
              // a station table (MeerKAT, VLA, e-MERLIN) or none (custom SEFD or visibility rms).
              sefdFile && isBundledSefd(sefdFile) ? (
                <span className="tel-info-line">
                  Bundled SKASim SEFD table for {currentTel?.label ?? state.config.telescope}.{" "}
                  <button
                    className="link-btn"
                    disabled={sefdBusy}
                    onClick={() => void generateSefd(false)}
                  >
                    Download table
                  </button>
                </span>
              ) : sefdFile ? (
                <div className="inline-hint info">
                  <span>
                    <b>{sefdFile}</b> is your own SEFD table. The run bundle contains it if the server can read it.
                  </span>
                </div>
              ) : (
                <div className={`inline-hint ${noiseMode === "range" || noiseMode === "oskar" ? "info" : ""}`} role="note">
                  <span>
                    {noiseMode === "inject" && <b>SEFD injection needs a station table. </b>}
                    SKASim has no SEFD table for {currentTel?.label ?? state.config.telescope}
                    {noiseMode === "range"
                      ? ". The level below is fixed per visibility: change it when you change the channel width or the dump time."
                      : noiseMode === "oskar"
                        ? "."
                        : ", so there is no sensitivity yet. Enter the path of your own station SEFD JSON above, or a noise level per visibility."}
                  </span>
                  {(noiseMode === "inject" || noiseMode === "none") && (
                    <div className="hint-actions">
                      <button className="btn btn-sm" onClick={() => changeNoiseMode("range")}>
                        Set noise per visibility
                      </button>
                    </div>
                  )}
                </div>
              )
            ) : sefdFile && !isBundledSefd(sefdFile) && !isGeneratedSefdFile(sefdFile) ? (
              <div className="inline-hint info">
                <span>
                  <b>{sefdFile}</b> is your own SEFD table. The run bundle contains it if the server can read it;
                  otherwise see Checks.
                </span>
              </div>
            ) : sefdFile && !isBundledSefd(sefdFile) ? (
              <div className="inline-hint info">
                <span>
                  {isLitSefd && estimate?.sefd ? (
                    <>
                      <b>Published literature SEFD ({estimate.sefd.band})</b>:{" "}
                      {estimate.sefd.min_jy != null &&
                      estimate.sefd.max_jy != null &&
                      Math.abs(estimate.sefd.max_jy - estimate.sefd.min_jy) > 1
                        ? `${Math.round(estimate.sefd.min_jy).toLocaleString()}–${Math.round(estimate.sefd.max_jy).toLocaleString()} Jy`
                        : `${Math.round(estimate.sefd.median_jy).toLocaleString()} Jy`}{" "}
                      ({estimate.sefd.source ?? "published reference"}).{" "}
                      <b>{sefdFile}</b> is generated automatically in the run bundle.
                      {estimate.sefd.assumptions && (
                        <details className="sefd-provenance-details">
                          <summary>Assumptions &amp; citations</summary>
                          <p>{estimate.sefd.assumptions}</p>
                          {estimate.sefd.citations && estimate.sefd.citations.length > 0 && (
                            <ul className="sefd-citation-list">
                              {estimate.sefd.citations.map((c) => (
                                <li key={c.key}>
                                  {c.url ? (
                                    <a href={c.url} target="_blank" rel="noreferrer">{c.text}</a>
                                  ) : (
                                    c.text
                                  )}
                                  {c.doi ? ` (DOI: ${c.doi})` : ""}
                                </li>
                              ))}
                            </ul>
                          )}
                        </details>
                      )}
                    </>
                  ) : (
                    <>
                      <b>{sefdFile}</b> is not bundled with SKASim. The planner already uses the SEFD model of{" "}
                      {currentTel?.label ?? state.config.telescope} at {fmtFreq(obs.frequency_mhz)} for sensitivity, preview
                      noise and <i>Solve time</i>, and puts that table into the run bundle. If you export only the config,
                      download the table and place it next to it.
                    </>
                  )}
                </span>
                <div className="hint-actions">
                  <button className="btn btn-sm btn-primary" disabled={sefdBusy} onClick={() => void generateSefd()}>
                    {sefdBusy ? "Generating SEFD…" : "⤓ Generate & download SEFD JSON"}
                  </button>
                </div>
              </div>
            ) : (
              <button className="btn btn-sm indent" disabled={sefdBusy} onClick={() => void generateSefd()}>
                <Icon name="download" size={14} />
                {sefdBusy ? "Generating SEFD…" : "Generate & download SEFD JSON"}
              </button>
            )}
            {sefdError && <div role="alert" className="badge-err">{sefdError}</div>}

            {noiseMode === "inject" && (
              <Prop label={<>η<sub>c</sub></>} title="Correlator efficiency η_c">
                <BufferedNumberInput
                  aria-label="Correlator efficiency"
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
              </Prop>
            )}

            {noiseMode === "range" && (
              <Prop label="σ start · end">
              <div className="pair">
                <Unit unit="Jy">
                  <BufferedNumberInput
                    aria-label="Start visibility noise sigma in Jy"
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
                </Unit>
                <Unit unit="Jy">
                  <BufferedNumberInput
                    aria-label="End visibility noise sigma in Jy"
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
                </Unit>
              </div>
              </Prop>
            )}

            <Prop label="Kernel" title="Gridding kernel of the planner's preview engine">
                <select
                  value={state.gridding}
                  aria-label="Gridding kernel"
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
            </Prop>
            <Prop label="Dump sampling">
                <label className="check-label">
                  <input
                    type="checkbox"
                    checked={state.exact}
                    onChange={(e) => onChange((prev) => ({ ...prev, exact: e.target.checked }))}
                  />
                  Exact (all dumps)
                </label>
            </Prop>
          </div>
        )}
      </section>

      {/* 7. Imaging effects */}
      <section
        data-section="effects"
        className={`card-section ${open.effects ? "is-open" : ""} ${focusedSection === "effects" ? "focused" : ""}`}
      >
        <SectionHead
          title="Imaging effects"
          icon="sliders"
          open={open.effects}
          onToggle={() => toggle("effects")}
          summary={
            [
              state.beam_model === "skasim" && "SKASim beam",
              smearing && "Smearing",
              residuals && "Residuals",
              calibrationOn && "Cal errors",
            ]
              .filter(Boolean).join(" · ") || "Off"
          }
        />
        {open.effects && (
          <div className="section-body">
            <div className="effect-scope field-note" title="Applies to the sky preview and supported FITS exports. The SKASim config is independent.">
              <span className="insp-experimental">Experimental</span> Sky preview &amp; FITS
            </div>
            {previewMeta?.pb_corrected && (
              <p className="field-note">PB correction includes these layers. RMS and DR use the apparent image.</p>
            )}
            <div className="imaging-effect">
              <Prop
                label="Primary beam"
                title="Sets the beam for apparent sky, imaging effects and PB correction in the preview and FITS. SKASim 0.5 uses its single-diameter Gaussian."
              >
                <select
                  aria-label="Primary beam model"
                  value={state.beam_model ?? "physical"}
                  onChange={(e) => {
                    const beam_model = e.target.value === "skasim" ? "skasim" : "physical";
                    onChange((prev) => ({ ...prev, beam_model }));
                  }}
                >
                  <option value="physical">Physical (Estimate)</option>
                  <option value="skasim">SKASim 0.5 parity (SKASim rule)</option>
                </select>
              </Prop>
            </div>
            <div className="imaging-effect">
              <Switch
                on={smearing}
                onChange={() => onSmearingChange(!smearing)}
                label="Realistic smearing"
                title="Averages over one channel and one dump. Off-axis sources broaden and lose peak brightness."
              />
              {smearing && <SmearingSummary meta={previewMeta} view={previewView} busy={busyPreview} />}
            </div>
            <div className="imaging-effect">
              <Switch
                on={residuals}
                onChange={() => onResidualsChange(!residuals)}
                label="CLEAN residuals"
                title="Adds dirty-beam sidelobes from outside the imaged field and flux CLEAN leaves behind in the Restored view."
              />
              {residuals && <ResidualSummary meta={previewMeta} view={previewView} busy={busyPreview} />}
            </div>
            <div className="imaging-effect">
              <Switch
                on={calibrationOn}
                onChange={() => onCalibrationToggle(!calibrationOn)}
                label="Calibration errors"
                title="Simulates residual antenna gain errors in Restored and Dirty. Included in 2D FITS exports."
              />
              {calibrationOn && (
                <CalibrationControls
                  params={calibration}
                  onChange={onCalibrationChange}
                  dump={state.dump_time_s ?? DEFAULT_DUMP_S}
                  duration={obs.observation_time_s}
                  meta={previewMeta}
                  view={previewView}
                  busy={busyPreview}
                />
              )}
            </div>
          </div>
        )}
      </section>
    </aside>
  );
});

interface SectionHeadProps {
  title: string;
  icon: IconName;
  open: boolean;
  onToggle: () => void;
  summary: string;
  summaryTitle?: string;
  /** Amber dot in the summary pill (e.g. under-sampled PSF). */
  warn?: boolean;
}

/** Collapsible section header: icon · title · one-line summary (amber when it carries a warning) · chevron. */
function SectionHead({ title, icon, open, onToggle, summary, summaryTitle, warn = false }: SectionHeadProps) {
  return (
    <button type="button" className="section-head" onClick={onToggle} aria-expanded={open}>
      <span className="section-icon" aria-hidden>
        <Icon name={icon} size={15} />
      </span>
      <span className="section-title">{title}</span>
      <span className={`section-pill ${warn ? "warn" : ""}`} title={summaryTitle ?? summary}>
        {warn && <i className="warn-dot" aria-label="Warning" />}
        <span className="section-pill-text">{summary}</span>
      </span>
      <Icon name="chev" size={14} className={`section-chevron ${open ? "" : "rot-90"}`} />
    </button>
  );
}

/** A fraction as a percentage with two significant digits (0.0034 → "0.34%"). */
function fmtPercent(fraction: number): string {
  const pct = fraction * 100;
  if (pct >= 99.95) return "100%";
  if (pct < 0.001) return "<0.001%";
  return `${pct >= 10 ? pct.toFixed(0) : pct.toPrecision(2)}%`;
}

type EffectSummaryProps = {
  meta: PreviewResult["meta"] | null | undefined;
  view: PreviewView;
  busy: boolean;
};

const CAL_PRESETS = [
  { name: "Good", amp: 1, phase: 1 },
  { name: "Typical", amp: 2, phase: 5 },
  { name: "Poor", amp: 5, phase: 15 },
];

function CalibrationControls({
  params, onChange, dump, duration, meta, view, busy,
}: EffectSummaryProps & {
  params: CalibrationParams;
  onChange: (params: CalibrationParams) => void;
  dump: number;
  duration: number;
}) {
  const [custom, setCustom] = useState(false);
  const preset = custom ? undefined : CAL_PRESETS.find(
    (p) => p.amp === params.amp_rms_pct && p.phase === params.phase_rms_deg,
  );
  const track = Math.max(1, Math.floor(duration / dump)) * dump;
  const interval = Math.min(track, Math.max(dump, params.interval_s ?? track));
  const c = meta?.calibration;
  const current = meta?.view === view && c && c.amp_rms_pct === params.amp_rms_pct &&
    c.phase_rms_deg === params.phase_rms_deg && c.seed === params.seed && Math.abs(c.interval_s - interval) < 1e-5;
  const thermal = meta?.image_sigma_jy ?? 0;
  const dr = (value: number | null) => value == null
    ? "–" : value.toLocaleString(undefined, { maximumSignificantDigits: 3 });
  return (
    <div className="effect-controls">
      <Prop label="Quality">
        <div className="seg seg-full seg-tight" role="group" aria-label="Calibration quality">
          {CAL_PRESETS.map((p) => (
            <button key={p.name} type="button" className={p === preset ? "active" : ""}
              aria-pressed={p === preset} title={`${p.amp}% amplitude rms, ${p.phase}° phase rms`}
              onClick={() => {
                setCustom(false);
                onChange({ ...params, amp_rms_pct: p.amp, phase_rms_deg: p.phase });
              }}>
              {p.name}
            </button>
          ))}
          <button type="button" className={!preset ? "active" : ""} aria-pressed={!preset}
            onClick={() => setCustom(true)}>Custom</button>
        </div>
      </Prop>
      <Prop label="Gain rms" title="Per-antenna amplitude and phase rms">
        <div className="pair">
          <Unit unit="%">
            <BufferedNumberInput aria-label="Amplitude rms (%)" value={params.amp_rms_pct} min={0} max={100}
              step={0.1} onCommit={(amp_rms_pct) => {
                setCustom(true);
                onChange({ ...params, amp_rms_pct });
              }} />
          </Unit>
          <Unit unit="°">
            <BufferedNumberInput aria-label="Phase rms (degrees)" value={params.phase_rms_deg} min={0} max={180}
              step={1} onCommit={(phase_rms_deg) => {
                setCustom(true);
                onChange({ ...params, phase_rms_deg });
              }} />
          </Unit>
        </div>
      </Prop>
      <Prop label="Solution interval" title="Each antenna keeps the same gain for this interval">
        <div className="inline-fields effect-interval">
          <Unit unit="s">
            <BufferedNumberInput aria-label="Solution interval (seconds)" value={interval} min={dump} max={track} step={dump}
              onCommit={(interval_s) => onChange({ ...params, interval_s })} />
          </Unit>
          <div className="seg seg-tight" role="group" aria-label="Solution interval presets">
            <button type="button" className={interval === dump ? "active" : ""} aria-pressed={interval === dump}
              onClick={() => onChange({ ...params, interval_s: dump })}>1 dump</button>
            <button type="button" className={params.interval_s == null ? "active" : ""} aria-pressed={params.interval_s == null}
              onClick={() => onChange({ ...params, interval_s: null })}>Full track</button>
          </div>
        </div>
      </Prop>
      <Prop label="Seed" title="Use the same seed to reproduce the gain errors">
        <BufferedNumberInput aria-label="Calibration seed" value={params.seed} min={0} max={2 ** 32 - 1} integer
          step={1} onCommit={(seed) => onChange({ ...params, seed })} />
      </Prop>
      <div className="effect-summary" role="status">
        {view !== "restored" && view !== "dirty" ? "Applies to Restored and Dirty." :
          busy ? "Updating preview…" : current && c ? (
            <>
              <p title="Approximate single-source DR before bandwidth and time decorrelation across the field (assumes independent baselines; shared-antenna correlations can lower DR near a bright source). Measured divides the brightest apparent peak by the decorrelation-corrected full-resolution calibration rms.">
                <ProvenanceBadge provenance={c.provenance} /> DR {c.predicted_dr != null ? `≈ ${dr(c.predicted_dr)}` : "–"} predicted · {dr(c.measured_dr)} measured
              </p>
              <p title={
                "Estimated full-resolution calibration rms (corrected for display pixel averaging, UV clipping, and bandwidth/time decorrelation); σ is the full-resolution thermal rms." +
                (meta?.pixel_averaged && c.layer_rms_display_jy != null
                  ? ` Displayed rms ${fmtJy(c.layer_rms_display_jy, "/b")}.`
                  : "")
              }>
                Layer rms {thermal > 0 ? `${(c.layer_rms_jy / thermal).toPrecision(2)}σ` : fmtJy(c.layer_rms_jy, "/b")}
              </p>
            </>
          ) : meta ? "Waiting for preview…" : "No preview yet."}
      </div>
    </div>
  );
}

/** Bandwidth and time-average smearing numbers for the displayed view. */
function SmearingSummary({ meta, view, busy }: EffectSummaryProps) {
  if (view !== "restored" && view !== "dirty") {
    return <p className="effect-summary">Applies to Restored and Dirty.</p>;
  }
  const s = meta?.smearing;
  if (!s || busy) {
    return <p className="effect-summary">{busy || meta ? "Updating preview…" : "No preview yet."}</p>;
  }
  return (
    <div className="effect-summary">
      <p title={`Minimum peak retained in the view. Bandwidth ${fmtPercent(s.bw_min_retention)} over ${fmtFreq(s.channel_width_mhz)}. Time ${fmtPercent(s.time_min_retention)} over ${s.dump_time_s} s.`}>
        <ProvenanceBadge provenance="estimate" /> <b>{fmtPercent(s.min_retention)}</b> min. peak retained · {fmtAngleArcsec(s.max_smear_arcsec)} max. streak
      </p>
    </div>
  );
}

/** CLEAN depth and outside-source numbers behind the residual layer. */
function ResidualSummary({ meta, view, busy }: EffectSummaryProps) {
  if (view !== "restored") {
    return <p className="effect-summary">Applies to Restored.</p>;
  }
  const r = meta?.residuals;
  if (!r || meta?.view !== "restored" || busy) {
    return <p className="effect-summary">{busy || meta ? "Updating preview…" : "No preview yet."}</p>;
  }
  const depth = r.threshold_jy != null
    ? `CLEAN depth ${fmtJy(r.threshold_jy, "/b")}`
    : "No deconvolution";
  const reason = r.limited_by === "niter" ? `${r.niter.toLocaleString()} CLEAN iterations` : r.limited_by;
  return (
    <div className="effect-summary">
      <p title={
        `CLEAN stopping condition: ${reason}.` +
        (r.uncleaned_fraction != null ? ` ${fmtPercent(r.uncleaned_fraction)} of inside flux stays uncleaned.` : "") +
        (r.layer_rms_jy != null
          ? ` Full-resolution residual rms ${fmtJy(r.layer_rms_jy, "/b")}` +
            (meta?.pixel_averaged && r.layer_rms_display_jy != null
              ? ` (displayed ${fmtJy(r.layer_rms_display_jy, "/b")}).`
              : ".")
          : "")
      }>
        <ProvenanceBadge provenance="estimate" /> {depth}
        {r.layer_rms_jy != null && ` · rms ${fmtJy(r.layer_rms_jy, "/b")}`}
      </p>
      {(r.outside_count > 0 || r.dropped_count > 0) && (
        <p title={`Brightest apparent catalogue source outside the imaged field ${fmtJy(r.brightest_outside_jy ?? 0)}. Sources beyond 1.5 image widths are omitted.`}>
          {r.outside_count.toLocaleString()} outside the field{r.dropped_count > 0 && ` · ${r.dropped_count.toLocaleString()} omitted`}
        </p>
      )}
      {r.multiscale && <p title="Extended emission can leave less residual flux with multiscale CLEAN.">Depth assumes Högbom CLEAN.</p>}
    </div>
  );
}

/** Label-left property row: a fixed label column and the control(s) on the right. */
function Prop({ label, title, children, className }: { label: ReactNode; title?: string; children: ReactNode; className?: string }) {
  return (
    <div className={`field-inline${className ? ` ${className}` : ""}`} title={title}>
      <span className="fi-label">{label}</span>
      {children}
    </div>
  );
}

/** Wrap an input so its unit sits inside the field, right-aligned. */
function Unit({ unit, children, width }: { unit: string; children: ReactNode; width?: number }) {
  return (
    <span className="input-unit" data-unit={unit} style={width ? { width, flex: "none" } : undefined}>
      {children}
    </span>
  );
}
