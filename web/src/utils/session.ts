/**
 * Planner session files (format version 2): the display and view settings (`ui`) and the
 * recipe to rebuild the sky models (`sky_models`), next to the plan state the backend wraps.
 *
 * Every reader here is defensive: a missing or malformed field falls back to the current
 * default, so an old (version 1) or hand-edited file never breaks the import.
 */
import {
  DEFAULT_CALIBRATION,
  type BackgroundRecipe,
  type CalibrationParams,
  type InlineSourceInput,
  type PreviewView,
  type SolveMode,
  type StoredModelInfo,
} from "../api/client";
import {
  DEFAULT_SKY_DISPLAY,
  MAX_SKY_PAN_DEG,
  MAX_SKY_ZOOM,
  MIN_SKY_ZOOM,
  type SkyDisplay,
} from "../components/tabs/SkyPreviewTab";
import {
  BG_DENSITY_OPTIONS,
  BG_FIELD_DEG_MAX,
  BG_FIELD_DEG_MIN,
  BG_PB_FRACTION_OPTIONS,
  DEFAULT_PB_CUTOFF,
} from "./planner";

export const SESSION_FORMAT_VERSION = 2;

export type TabId = "sky" | "spectrum" | "array" | "beam" | "config";
export type FluxUnitId = "Jy" | "mJy" | "uJy" | "nJy";
export type PsfScale = "asinh" | "db" | "linear";
/** Station-layout half-width: a preset or an explicit radius in metres. */
export type LayoutSpan = "full" | "core" | number;
/** uv-coverage half-width: the full plane or an explicit radius in wavelengths. */
export type UvSpan = "full" | number;
export type TimeUnit = "s" | "min" | "h";
export type SpectralTab = "continuum" | "zoom" | "line";

/** Array & PSF view settings (lifted out of the tab so they survive tab switches). */
export interface ArrayView {
  psfScale: PsfScale;
  layoutSpan: LayoutSpan;
  uvSpan: UvSpan;
}

export const DEFAULT_ARRAY_VIEW: ArrayView = { psfScale: "db", layoutSpan: "full", uvSpan: "full" };

/** Setup-panel form values that are not part of the plan itself. */
export interface SetupUi {
  specTab: SpectralTab;
  timeUnit: TimeUnit;
  /** "Time for rms" target (µJy/beam) and solve mode. */
  rmsMicroJy: number;
  rmsMode: SolveMode;
  /** Background-source form: PB fraction as a string ("2", "0.5", …) or "deg". */
  bgSizeMode: string;
  bgDiameterDeg: number;
  bgDensity: number;
  bgExtended: boolean;
  bgSeed: number;
}

export const DEFAULT_SETUP_UI: SetupUi = {
  specTab: "continuum",
  timeUnit: "h",
  rmsMicroJy: 5,
  rmsMode: "auto",
  bgSizeMode: "2",
  bgDiameterDeg: 1.0,
  bgDensity: 1000,
  bgExtended: true,
  bgSeed: 1,
};

/** Everything about the display that a session restores (theme, panel widths, open sections,
 * hover and busy state are deliberately not part of it). */
export interface SessionUi {
  tab: TabId;
  view: PreviewView;
  pbCorrected: boolean;
  pbCutoff: number;
  channel: number | null;
  previewSize: number;
  zoom: number;
  centerL: number;
  centerM: number;
  noiseSeed: number;
  residuals: boolean;
  smearing: boolean;
  calibrationOn: boolean;
  calibration: CalibrationParams;
  skyDisplay: SkyDisplay;
  lineName: string;
  skyFluxUnit: FluxUnitId | null;
  showOH: boolean;
  arrayView: ArrayView;
  setup: SetupUi;
}

export const DEFAULT_LINE_NAME = "HI 21 cm";
export const PREVIEW_SIZES = [256, 512, 1024] as const;

export const DEFAULT_SESSION_UI: SessionUi = {
  tab: "sky",
  view: "restored",
  pbCorrected: false,
  pbCutoff: DEFAULT_PB_CUTOFF,
  channel: null,
  previewSize: 256,
  zoom: 1,
  centerL: 0,
  centerM: 0,
  noiseSeed: 1,
  residuals: false,
  smearing: false,
  calibrationOn: false,
  calibration: DEFAULT_CALIBRATION,
  skyDisplay: DEFAULT_SKY_DISPLAY,
  lineName: DEFAULT_LINE_NAME,
  skyFluxUnit: null,
  showOH: false,
  arrayView: DEFAULT_ARRAY_VIEW,
  setup: DEFAULT_SETUP_UI,
};

/* ---------------------------------------------------------------- readers ---------- */

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v);
const obj = (v: unknown): Obj => (isObj(v) ? v : {});
const bool = (v: unknown, d: boolean) => (typeof v === "boolean" ? v : d);
const str = (v: unknown, d: string) => (typeof v === "string" ? v : d);
const oneOf = <T extends string>(v: unknown, allowed: readonly T[], d: T): T =>
  typeof v === "string" && (allowed as readonly string[]).includes(v) ? (v as T) : d;
const num = (v: unknown, d: number, lo = -Infinity, hi = Infinity) =>
  typeof v === "number" && Number.isFinite(v) && v >= lo && v <= hi ? v : d;
const int = (v: unknown, d: number, lo = -Infinity, hi = Infinity) =>
  typeof v === "number" && Number.isInteger(v) && v >= lo && v <= hi ? v : d;
const radec = (v: unknown): [number, number] | null =>
  Array.isArray(v) && v.length === 2 &&
  typeof v[0] === "number" && Number.isFinite(v[0]) && v[0] >= 0 && v[0] < 360 &&
  typeof v[1] === "number" && Number.isFinite(v[1]) && v[1] >= -90 && v[1] <= 90
    ? [v[0], v[1]]
    : null;

const TABS: readonly TabId[] = ["sky", "spectrum", "array", "beam", "config"];
const VIEWS: readonly PreviewView[] = ["restored", "dirty", "apparent", "model"];
const FLUX_UNITS: readonly FluxUnitId[] = ["Jy", "mJy", "uJy", "nJy"];
const SOLVE_MODES: readonly SolveMode[] = ["auto", "continuum", "channel"];

function readCalibration(v: unknown): CalibrationParams {
  const o = obj(v);
  const d = DEFAULT_CALIBRATION;
  return {
    amp_rms_pct: num(o.amp_rms_pct, d.amp_rms_pct, 0, 100),
    phase_rms_deg: num(o.phase_rms_deg, d.phase_rms_deg, 0, 180),
    interval_s: o.interval_s === null ? null
      : typeof o.interval_s === "number" && Number.isFinite(o.interval_s) && o.interval_s > 0
        ? o.interval_s : d.interval_s,
    seed: int(o.seed, d.seed, 0, 2 ** 32 - 1),
  };
}

function readSkyDisplay(v: unknown): SkyDisplay {
  const o = obj(v);
  const d = DEFAULT_SKY_DISPLAY;
  const lockObj = isObj(o.lock) ? o.lock : null;
  const lock = lockObj &&
    typeof lockObj.vmin === "number" && typeof lockObj.vmax === "number" &&
    typeof lockObj.beta === "number" && Number.isFinite(lockObj.vmin) &&
    Number.isFinite(lockObj.vmax) && Number.isFinite(lockObj.beta) && lockObj.vmax > lockObj.vmin
    ? { vmin: lockObj.vmin, vmax: lockObj.vmax, beta: lockObj.beta }
    : null;
  const custom = Array.isArray(o.customContours)
    ? o.customContours
      .filter((x): x is number => typeof x === "number" && Number.isFinite(x) && x > 0)
      .slice(0, MAX_CUSTOM_CONTOURS)
    : null;
  return {
    colormap: oneOf(o.colormap, ["inferno", "viridis", "cubehelix", "gray", "rdbu"], d.colormap),
    stretch: oneOf(o.stretch, ["asinh", "sqrt", "linear"], d.stretch),
    scaleMode: oneOf(o.scaleMode, ["auto", "faint", "p99.5", "p99", "p95", "minmax"], d.scaleMode),
    gain: num(o.gain, d.gain, 1e-6, 1e6),
    lock,
    showPb: bool(o.showPb, d.showPb),
    showFov: bool(o.showFov, d.showFov),
    showFootprints: bool(o.showFootprints, d.showFootprints),
    showContours: bool(o.showContours, d.showContours),
    showNegContour: bool(o.showNegContour, d.showNegContour),
    customContours: custom && custom.length ? custom : null,
    contourMode: oneOf(o.contourMode, ["levels", "sqrt"], d.contourMode),
    contourBase: num(o.contourBase, d.contourBase, 1e-6),
    contourStepN: num(o.contourStepN, d.contourStepN, 1e-6),
    contourColor: typeof o.contourColor === "string" && /^#[0-9a-f]{3,8}$/i.test(o.contourColor)
      ? o.contourColor : null,
    showBeam: bool(o.showBeam, d.showBeam),
    sigmaRef: oneOf(o.sigmaRef, ["image", "display"], d.sigmaRef),
  };
}

/** Most custom contour levels a session restores. */
const MAX_CUSTOM_CONTOURS = 32;
/** Background-form values the Setup panel dropdowns offer. */
const BG_SIZE_MODES = [...BG_PB_FRACTION_OPTIONS.map(String), "deg"];
const BG_DENSITIES: readonly number[] = BG_DENSITY_OPTIONS.map((o) => o.density);
const BG_SEEDS: readonly number[] = [1, 2, 3, 4, 5];

const span = (v: unknown): number | null =>
  typeof v === "number" && Number.isFinite(v) && v > 0 ? v : null;

/** Read the `ui` object of a session file; anything missing or invalid gets its default. */
export function readSessionUi(raw: unknown): SessionUi {
  const o = obj(raw);
  const d = DEFAULT_SESSION_UI;
  const p = obj(o.preview);
  const cal = obj(o.calibration_errors);
  const av = obj(o.array_view);
  const su = obj(o.setup);
  const bg = obj(su.background);
  const sizes = PREVIEW_SIZES as readonly number[];
  const ds = DEFAULT_SETUP_UI;
  const bgSize = str(bg.size_mode, ds.bgSizeMode);
  return {
    tab: oneOf(o.tab, TABS, d.tab),
    view: oneOf(p.view, VIEWS, d.view),
    pbCorrected: bool(p.pb_corrected, d.pbCorrected),
    pbCutoff: typeof p.pb_cutoff === "number" && Number.isFinite(p.pb_cutoff) && p.pb_cutoff >= 0 && p.pb_cutoff < 1
      ? p.pb_cutoff : d.pbCutoff,
    channel: typeof p.channel === "number" && Number.isInteger(p.channel) && p.channel >= 0 ? p.channel : d.channel,
    previewSize: typeof p.resolution === "number" && sizes.includes(p.resolution) ? p.resolution : d.previewSize,
    zoom: num(p.zoom, d.zoom, MIN_SKY_ZOOM, MAX_SKY_ZOOM),
    centerL: num(p.center_l_deg, d.centerL, -MAX_SKY_PAN_DEG, MAX_SKY_PAN_DEG),
    centerM: num(p.center_m_deg, d.centerM, -MAX_SKY_PAN_DEG, MAX_SKY_PAN_DEG),
    noiseSeed: int(o.noise_seed, d.noiseSeed, 0),
    residuals: bool(o.residuals, d.residuals),
    smearing: bool(o.smearing, d.smearing),
    calibrationOn: bool(cal.enabled, d.calibrationOn),
    calibration: readCalibration(cal.params),
    skyDisplay: readSkyDisplay(o.sky_display),
    lineName: str(o.line, d.lineName) || d.lineName,
    skyFluxUnit: typeof o.sky_flux_unit === "string" && (FLUX_UNITS as readonly string[]).includes(o.sky_flux_unit)
      ? (o.sky_flux_unit as FluxUnitId) : d.skyFluxUnit,
    showOH: bool(o.spectrum_show_oh, d.showOH),
    arrayView: {
      psfScale: oneOf(av.psf_scale, ["asinh", "db", "linear"], DEFAULT_ARRAY_VIEW.psfScale),
      layoutSpan: av.layout_span === "full" || av.layout_span === "core"
        ? av.layout_span : span(av.layout_span) ?? DEFAULT_ARRAY_VIEW.layoutSpan,
      uvSpan: av.uv_span === "full" ? "full" : span(av.uv_span) ?? DEFAULT_ARRAY_VIEW.uvSpan,
    },
    setup: {
      specTab: oneOf(su.spectral_tab, ["continuum", "zoom", "line"], ds.specTab),
      timeUnit: oneOf(su.duration_unit, ["s", "min", "h"], ds.timeUnit),
      rmsMicroJy: num(su.rms_target_ujy, ds.rmsMicroJy, 1e-9),
      rmsMode: oneOf(su.rms_mode, SOLVE_MODES, ds.rmsMode),
      bgSizeMode: BG_SIZE_MODES.includes(bgSize) ? bgSize : ds.bgSizeMode,
      bgDiameterDeg: num(bg.diameter_deg, ds.bgDiameterDeg, BG_FIELD_DEG_MIN, BG_FIELD_DEG_MAX),
      bgDensity: typeof bg.density_per_deg2 === "number" && BG_DENSITIES.includes(bg.density_per_deg2)
        ? bg.density_per_deg2 : ds.bgDensity,
      bgExtended: bool(bg.extended_agn, ds.bgExtended),
      bgSeed: typeof bg.seed === "number" && BG_SEEDS.includes(bg.seed) ? bg.seed : ds.bgSeed,
    },
  };
}

/** The `ui` object written to a session file (snake_case, like the rest of the file). */
export function writeSessionUi(ui: SessionUi): Record<string, unknown> {
  return {
    tab: ui.tab,
    preview: {
      view: ui.view,
      pb_corrected: ui.pbCorrected,
      pb_cutoff: ui.pbCutoff,
      channel: ui.channel,
      resolution: ui.previewSize,
      zoom: ui.zoom,
      center_l_deg: ui.centerL,
      center_m_deg: ui.centerM,
    },
    noise_seed: ui.noiseSeed,
    residuals: ui.residuals,
    smearing: ui.smearing,
    calibration_errors: { enabled: ui.calibrationOn, params: ui.calibration },
    sky_display: ui.skyDisplay,
    line: ui.lineName,
    sky_flux_unit: ui.skyFluxUnit,
    spectrum_show_oh: ui.showOH,
    array_view: {
      psf_scale: ui.arrayView.psfScale,
      layout_span: ui.arrayView.layoutSpan,
      uv_span: ui.arrayView.uvSpan,
    },
    setup: {
      spectral_tab: ui.setup.specTab,
      duration_unit: ui.setup.timeUnit,
      rms_target_ujy: ui.setup.rmsMicroJy,
      rms_mode: ui.setup.rmsMode,
      background: {
        size_mode: ui.setup.bgSizeMode,
        diameter_deg: ui.setup.bgDiameterDeg,
        density_per_deg2: ui.setup.bgDensity,
        extended_agn: ui.setup.bgExtended,
        seed: ui.setup.bgSeed,
      },
    },
  };
}

/* ------------------------------------------------------------- sky models ---------- */

/** One sky model as a session file records it, in load order. */
export type SessionSkyModel =
  | { origin: "demo"; model_id: string; enabled: boolean; center: [number, number]; moved_to: [number, number] | null }
  | {
    origin: "builder";
    name: string;
    enabled: boolean;
    center: [number, number];
    sources: InlineSourceInput[];
    moved_to: [number, number] | null;
  }
  | { origin: "background"; enabled: boolean; recipe: BackgroundRecipe; moved_to: [number, number] | null }
  | {
    /** Uploaded files and server paths are saved by reference only: the user re-adds them. */
    origin: "upload" | "local";
    name: string;
    kind: string;
    enabled: boolean;
    path: string | null;
    alpha_path: string | null;
    /** Undefined in files saved before the position was recorded. */
    moved_to?: [number, number] | null;
  };

const movedTo = (m: StoredModelInfo): [number, number] | null =>
  m.moved && m.moved_center_ra_deg != null && m.moved_center_dec_deg != null
    ? [m.moved_center_ra_deg, m.moved_center_dec_deg]
    : null;

/** Describe the current models for a session file. */
export function writeSessionModels(models: StoredModelInfo[], demoCenter: [number, number]): SessionSkyModel[] {
  const out: SessionSkyModel[] = [];
  for (const m of models) {
    const origin = m.origin ?? (m.demo ? "demo" : m.inline_sources ? "builder" : "other");
    if (origin === "demo") {
      out.push({ origin, model_id: m.model_id, enabled: m.enabled, center: demoCenter, moved_to: movedTo(m) });
    } else if (origin === "builder" && m.inline_sources) {
      out.push({
        origin,
        name: m.name,
        enabled: m.enabled,
        center: [m.build_center_ra_deg ?? demoCenter[0], m.build_center_dec_deg ?? demoCenter[1]],
        sources: m.inline_sources,
        moved_to: movedTo(m),
      });
    } else if (origin === "background" && m.background_recipe) {
      out.push({ origin, enabled: m.enabled, recipe: m.background_recipe, moved_to: movedTo(m) });
    } else {
      out.push({
        origin: origin === "local" ? "local" : "upload",
        name: m.name,
        kind: m.kind,
        enabled: m.enabled,
        path: origin === "local" ? m.source_path ?? null : null,
        alpha_path: origin === "local" ? m.alpha_source_path ?? null : null,
        moved_to: movedTo(m),
      });
    }
  }
  return out;
}

const DEMO_IDS = ["demo_catalogue", "demo_frii", "demo_hi"];

function readRecipe(v: unknown): BackgroundRecipe | null {
  const o = obj(v);
  const ra = num(o.center_ra_deg, NaN, 0, 360);
  const dec = num(o.center_dec_deg, NaN, -90, 90);
  const f = num(o.frequency_mhz, NaN, 1e-9);
  if (!Number.isFinite(ra) || !Number.isFinite(dec) || !Number.isFinite(f)) return null;
  const optNum = (x: unknown) => (typeof x === "number" && Number.isFinite(x) && x > 0 ? x : null);
  return {
    center_ra_deg: ra,
    center_dec_deg: dec,
    frequency_mhz: f,
    pb_fwhm_deg: optNum(o.pb_fwhm_deg),
    pb_fraction: optNum(o.pb_fraction),
    field_diameter_deg: optNum(o.field_diameter_deg),
    n_sources: typeof o.n_sources === "number" && Number.isInteger(o.n_sources) && o.n_sources > 0 ? o.n_sources : null,
    density_per_deg2: optNum(o.density_per_deg2),
    extended_agn: bool(o.extended_agn, true),
    seed: int(o.seed, 1, 1),
  };
}

/** Read `sky_models`; entries that cannot be rebuilt or referenced are dropped. */
export function readSessionModels(raw: unknown): SessionSkyModel[] {
  if (!Array.isArray(raw)) return [];
  const out: SessionSkyModel[] = [];
  for (const item of raw) {
    if (!isObj(item)) continue;
    const enabled = bool(item.enabled, true);
    const moved = radec(item.moved_to);
    switch (item.origin) {
      case "demo": {
        const center = radec(item.center);
        if (center && typeof item.model_id === "string" && DEMO_IDS.includes(item.model_id)) {
          out.push({ origin: "demo", model_id: item.model_id, enabled, center, moved_to: moved });
        }
        break;
      }
      case "builder": {
        const center = radec(item.center);
        const sources = Array.isArray(item.sources) ? item.sources.filter(isObj) as unknown as InlineSourceInput[] : [];
        if (center && sources.length) {
          out.push({ origin: "builder", name: str(item.name, "Custom sources"), enabled, center, sources, moved_to: moved });
        }
        break;
      }
      case "background": {
        const recipe = readRecipe(item.recipe);
        if (recipe) out.push({ origin: "background", enabled, recipe, moved_to: moved });
        break;
      }
      case "upload":
      case "local":
        out.push({
          origin: item.origin,
          // Older files recorded catalogues with the server's own prefix.
          name: str(item.name, "sky model").replace(/^[0-9a-f]{12}_(?=.)/, ""),
          kind: str(item.kind, "auto"),
          enabled,
          path: typeof item.path === "string" ? item.path : null,
          alpha_path: typeof item.alpha_path === "string" ? item.alpha_path : null,
          ...("moved_to" in item ? { moved_to: moved } : {}),
        });
        break;
      default:
        break;
    }
  }
  return out;
}
