/* Typed API client for skasim-planner FastAPI backend with AbortController support. */

export type Provenance = "skasim_rule" | "estimate" | "placeholder" | "full_sim_needed";
export type CheckSeverity = "error" | "warning" | "info";
export type TrackMode = "centred" | "skasim_culmination_start" | "explicit_start";
export type GriddingMode = "kaiser_bessel" | "nearest";
export type BeamModel = "physical" | "skasim";
export type PreviewView = "restored" | "dirty" | "apparent" | "model";
/** `auto` lets the backend pick channel rms for cube passes, continuum otherwise. */
export type SolveMode = "auto" | "continuum" | "channel";

export interface SolveTimeResponse {
  duration_s: number;
  current_rms_jy: number;
  target_rms_jy: number;
  /** Rms of the plan with the solved duration, and whether it is the target or less. */
  reached_rms_jy: number;
  reached: boolean;
  /** effective mode actually used (auto resolved server-side) */
  mode: "continuum" | "channel";
  /** Time above the minimum elevation that the solved duration contains (s). */
  on_source_time_s?: number;
  provenance?: Provenance;
}

/** Outcome reported back to the Setup panel for inline feedback. */
export type SolveOutcome =
  | { ok: true; durationS: number; mode: "continuum" | "channel"; targetRmsJy: number; onSourceS?: number; reachedRmsJy: number; reached: boolean }
  | { ok: false; error: string };

export interface HealthInfo {
  status: string;
  version: string;
  allow_local_paths: boolean;
  max_upload_mb: number;
}

export interface TelescopeConfiguration {
  id: string;
  label: string;
  flagged_stations: number[];
}

export interface TelescopeInfo {
  /** Unique configuration key, e.g. "SKA-MID-AAstar", "VLA:a", "ATCA:6a" (fallback `${name}:${telescope_version ?? ""}`). */
  key?: string;
  /** Exact SKASim `config.telescope` string (all VLA configurations share "VLA"). */
  name: string;
  /** Human display label, e.g. "AA*", "VLA-A", "ATCA 6a". */
  label: string;
  /** Observatory family: "SKA-MID", "SKA-LOW", "MeerKAT", "VLA", "e-MERLIN", "LOFAR", "ATCA", ... */
  observatory?: string;
  /** "MID" | "LOW" for SKA arrays, otherwise the observatory name ("MeerKAT", "VLA", ...). */
  instrument: string;
  telescope_version: string | null;
  /** False when no OSKAR station layout is available (e.g. e-MERLIN without a `.tm` directory). */
  has_layout?: boolean;
  missing_layout_reason?: string | null;
  /** SKASim-bundled SEFD table for this array, if any. */
  default_sefd_file?: string | null;
  has_literature_sefd?: boolean;
  lon_deg: number;
  lat_deg: number;
  /** Real diameter of every station. */
  station_diameters_m: number[];
  /** Receiver coverage enforced by the planner (null: SKASim imposes no frequency wall). */
  freq_range_mhz: [number, number] | null;
  n_stations: number;
  bmin_m: number;
  bmax_m: number;
  station_types: string | null;
  e: number[];
  n: number[];
  u: number[];
  /** Named station-subset configurations of this array (empty when none are defined). */
  configurations: TelescopeConfiguration[];
}

export interface ReceiverBand {
  id: string;
  lo_mhz: number;
  hi_mhz: number;
  center_mhz: number;
}

export interface TelescopesResponse {
  telescopes: TelescopeInfo[];
  /** Receiver bands keyed by instrument ("MID", "LOW"; other keys are optional). */
  bands: Record<string, ReceiverBand[]>;
}

export interface DiagnosticCheck {
  severity: CheckSeverity;
  source: string;
  code: string | null;
  field: string | null;
  message: string;
}

export interface TaggedMetric<T = number> {
  value: T;
  unit: string | null;
  provenance: Provenance;
  formula?: string;
}

export interface InlineSourceInput {
  ra_deg?: number | null;
  dec_deg?: number | null;
  east_offset_arcsec: number;
  north_offset_arcsec: number;
  flux_jy: number;
  reference_frequency_hz: number;
  spectral_index: number;
  major_axis_arcsec: number;
  minor_axis_arcsec: number;
  pa_deg: number;
}

export interface StoredModelInfo {
  model_id: string;
  name: string;
  kind: string;
  enabled: boolean;
  color_index: number;
  demo: boolean;
  description?: string | null;
  size_token: string;
  bunit: string;
  has_alpha: boolean;
  reference_frequency_mhz: number | null;
  freq_range_mhz: [number, number] | null;
  n_sources: number | null;
  center_ra_deg?: number | null;
  center_dec_deg?: number | null;
  center_str?: string | null;
  moved?: boolean;
  original_center_ra_deg?: number | null;
  original_center_dec_deg?: number | null;
  original_center_str?: string | null;
  model_fov_deg?: number | null;
  footprint_radius_deg: number | null;
  inline_sources: InlineSourceInput[] | null;
  checks: DiagnosticCheck[];
  /** Where the model came from (what a saved session can rebuild, or only reference). */
  origin?: ModelOrigin;
  /** Server-side path of a model attached from the local filesystem (origin "local"). */
  source_path?: string | null;
  alpha_source_path?: string | null;
  /** Centre the model was moved to (exact request), or null when not moved. */
  moved_center_ra_deg?: number | null;
  moved_center_dec_deg?: number | null;
  /** Builder catalogues: the centre their source offsets are relative to. */
  build_center_ra_deg?: number | null;
  build_center_dec_deg?: number | null;
  /** Synthetic background: the exact generator inputs (regenerates the identical catalogue). */
  background_recipe?: BackgroundRecipe | null;
}

export type ModelOrigin = "demo" | "builder" | "background" | "upload" | "local" | "other";

export interface BackgroundRecipe {
  center_ra_deg: number;
  center_dec_deg: number;
  frequency_mhz: number;
  pb_fwhm_deg: number | null;
  pb_fraction: number | null;
  field_diameter_deg: number | null;
  n_sources: number | null;
  density_per_deg2: number | null;
  extended_agn: boolean;
  seed: number;
}

export interface BackgroundSourcesSummary {
  /** Phase centre the catalogue was generated around (deg). */
  center_ra_deg?: number;
  center_dec_deg?: number;
  field_diameter_deg: number;
  solid_angle_deg2: number;
  pb_fwhm_deg: number;
  pb_fraction: number;
  field_size_mode: "pb" | "deg";
  frequency_mhz: number;
  /** Host galaxies (kept for compatibility; same as n_galaxies). The model record's n_sources counts catalogue rows. */
  n_sources: number;
  /** Host galaxies generated. */
  n_galaxies: number;
  /** Host galaxies requested. */
  n_requested: number;
  /** Catalogue rows (components); equals the model record's n_sources. */
  n_components: number;
  /** Host galaxies split into several components. */
  n_extended: number;
  /** Effective host surface density used (deg⁻²). */
  density_per_deg2: number;
  /** Requested surface density (deg⁻²), or null when generated in legacy n_sources mode. */
  requested_density_per_deg2: number | null;
  seed: number;
  s_min_1400_jy: number;
  s_floor_1400_jy: number;
  s_max_1400_jy: number;
  floor_hit: boolean;
  cap_hit: boolean;
  max_hosts: number;
  expected_at_floor: number;
  message: string;
  /** Largest integrated host flux. */
  brightest_obs_jy: number;
  /** Size statistics are per host: major-axis FWHM, or largest component separation for extended hosts. */
  median_major_arcsec: number;
  frac_below_0p5_arcsec: number;
  frac_below_1p0_arcsec: number;
}

export interface ImagingPassConfig {
  tag: string;
  imager: "wsclean" | "oskar-dirty";
  spectral_mode?: "auto" | "continuum" | "cube";
  fov_deg?: number | null;
  pixels?: number | null;
  cell_size_arcsec?: number | null;
  robust?: number;
  clean_iterations?: number;
  mgain?: number | null;
  auto_mask?: number | null;
  auto_threshold?: number | null;
  multiscale?: boolean | null;
  multiscale_scales?: number[] | null;
  channels_out?: number | null;
  padding?: number | null;
  threads?: number | null;
  wsclean_command?: string;
  local_rms?: boolean | null;
  join_channels?: boolean | null;
}

export interface SimConfigPayload {
  telescope: string;
  telescope_version?: string | null;
  center: string | null;
  output_dir?: string;
  seed?: number | null;
  uv_coverage?: boolean;
  observation: {
    frequency_mhz: number;
    bandwidth_mhz?: number | null;
    n_channels?: number | null;
    channel_width_mhz?: number | null;
    observation_time_s: number;
    start_time?: string | null;
  };
  noise_injection?: {
    enabled: boolean;
    sefd_file?: string | null;
    eta_c: number;
  };
  rms?: boolean;
  noise_rms_start?: number | null;
  noise_rms_end?: number | null;
  imaging: ImagingPassConfig[];
  models?: Record<string, unknown>[];
}

export type ImportedSimConfig = Omit<Partial<SimConfigPayload>, "imaging" | "observation"> & {
  observation?: Partial<SimConfigPayload["observation"]>;
  imaging?: Partial<ImagingPassConfig>[];
};

export interface PlannerState {
  title: string;
  track_mode: TrackMode;
  beam_model?: BeamModel;
  low_model: "braun2019_anchored" | "skasim_flat" | "poc_v21";
  gridding: GriddingMode;
  exact: boolean;
  legacy_half_channel_offset?: boolean;
  min_el_deg: number;
  active_tag: string;
  extra_flags: Record<string, string>;
  config: SimConfigPayload;
  /** Correlator dump / integration time in seconds (SKASim 0.5 pipeline default: ~8 s). */
  dump_time_s?: number;
  /** 0-based indices into the selected telescope's station arrays (`e`/`n`). */
  flagged_stations?: number[];
}

/** A file referenced by an exported SKASim config. */
export interface ExportFile {
  path: string;
  /** "generated": a catalogue the planner writes; "session": a sky-model file (or demo);
   * "sefd": the station noise table. */
  source: "generated" | "session" | "sefd";
  /** Component count of a generated catalogue. */
  sources: number | null;
  bytes: number | null;
}

/** One imaging pass in /api/wsclean-commands. `argv` is null for a pass that runs no WSClean. */
export interface WscleanPassCommand {
  tag: string;
  imager: "wsclean" | "oskar-dirty";
  spectral_mode: string;
  pixels: number | null;
  cell_arcsec: number | null;
  /** Where SKASim runs the command: "<output_dir>/<tag>". */
  work_dir: string;
  argv: string[] | null;
  /** Shell-quoted, one line. */
  command: string | null;
  /** The same command, one flag per line continued with " \\". */
  command_lines: string | null;
  notes: string[];
  provenance: Provenance;
}

export interface WscleanCommandsResponse {
  provenance: Provenance;
  skasim_version: string;
  rule: string;
  /** Placeholder -> what it stands for (e.g. "<output_dir>"). */
  placeholders: Record<string, string>;
  output_dir: string | null;
  passes: WscleanPassCommand[];
  /** Every command under a comment naming its pass, for the clipboard. */
  text: string;
  /** Runnable POSIX shell script (wsclean_commands.sh). */
  script: string;
  filename: string;
}

export interface PresetsResponse {
  /** Continuum band presets keyed by instrument (only "MID" and "LOW" are guaranteed). */
  continuum: Partial<Record<string, Record<string, { freq_mhz: number; bandwidth_mhz: number }>>>;
  lines: Array<{ name: string; freq_mhz: number }>;
  zoom_widths_mhz: number[];
  channel_widths_khz: number[];
  targets: Array<{ name: string; aliases: string[]; center: string }>;
  default_state: PlannerState;
  /** HI worked example used by Quick setup "MID AA* HI". */
  hi_state?: PlannerState;
}

export interface EstimateResponse {
  active_tag: string;
  spectral_mode: string;
  center_ra_deg: number;
  center_dec_deg: number;
  grid: {
    bandwidth_mhz: number;
    n_channels: number;
    channel_width_mhz: number;
    n_output_channels?: number;
    output_channel_width_mhz?: number;
    band_edges_mhz: [number, number];
    mean_freq_mhz: number;
  };
  geometry: {
    effective_fov_deg: number;
    effective_pixels: number;
    effective_cell_size_arcsec: number;
    pixels_per_beam: number;
    diffraction_fov_deg: number;
    simulation_fov_deg: number;
  };
  kpis: {
    continuum_rms_jy: TaggedMetric<number | null>;
    channel_rms_jy: TaggedMetric<number | null>;
    natural_rms_jy: TaggedMetric<number | null>;
    weighting_factor: TaggedMetric;
    psf_maj_arcsec: TaggedMetric;
    psf_min_arcsec: TaggedMetric;
    psf_pa_deg: TaggedMetric;
    max_sidelobe: TaggedMetric<number | null>;
    brightness_temp_k: TaggedMetric<number | null>;
    pb_fwhm_deg: TaggedMetric;
    las_arcsec: TaggedMetric;
    shadow_fraction: TaggedMetric;
    ms_size_bytes: TaggedMetric;
  };
  sampling: {
    /** Dumps in the full track (what SKASim simulates and writes). */
    n_timesteps: number;
    /** Dumps above the minimum elevation: the only ones the estimates integrate. */
    n_timesteps_up?: number;
    /** Track time above the minimum elevation (s). */
    on_source_time_s?: number;
    dump_time_s?: number;
    density_timesteps: number;
    psf_timesteps: number;
    super_weight: number;
    dropped_fraction: number;
    exact: boolean;
    gridding: GriddingMode;
  };
  sefd: {
    band: string;
    median_jy: number;
    min_jy?: number;
    max_jy?: number;
    source?: string;
    note: string;
    assumptions?: string | null;
    citations?: Array<{ key: string; text: string; url?: string; doi?: string }>;
    skasim_file: string | null;
    provenance: Provenance;
  } | null;
  track: {
    ha_hours: number[];
    elevation_deg: number[];
    transit_deg: number;
    fraction_below_limit: number;
    min_el_deg: number;
    on_source_time_s?: number;
    /** Hour-angle intervals (h) of the track at or above the minimum elevation. */
    up_segments_ha_hours?: Array<[number, number]>;
    track_mode: string;
  };
  beam_model: BeamModel;
  pb_provenance: Provenance;
  pb_model_citations: Array<{ id: string; text: string; url: string }>;
  pb_axes_deg: [number, number] | null;
  pb_cutoff?: number;
  pb_cutoff_radius_deg: number;
  class_weights: Record<string, number>;
  pb_extrapolated: boolean;
  primary_beam_curve: {
    theta_deg: number[];
    power: number[];
    physical_power: number[];
    skasim_power: number[];
    provenance: Provenance;
    valid_down_to_power: number;
  };
  smearing: Record<string, { bandwidth_peak: number; time_peak: number }>;
  detectability: Array<{
    model_id?: string;
    name: string;
    apparent_flux_jy: number;
    peak_jy_per_beam: number;
    peak_snr: number | null;
    above_5sigma: number | null;
    larger_than_las: boolean;
  }>;
  model_spectra: Array<{
    model_id: string;
    name: string;
    kind: string;
    color_index: number;
    freq_mhz: number[];
    flux_jy: number[];
  }>;
  checks: DiagnosticCheck[];
  full_sim_needed: string[];
  /** Stations actually used after user flags and band exclusions. */
  active_stations?: number;
  /** 0-based indices into telescope.e/n excluded because the dish lacks the selected band's receiver. */
  band_excluded_stations?: number[];
  /** Shortest / longest baseline (m) of the active (post-flagging, post-band-exclusion) array. */
  bmin_m?: number;
  bmax_m?: number;
}

export interface PsfResponse {
  size: number;
  cell_arcsec: number;
  maj_arcsec: number;
  min_arcsec: number;
  pa_deg: number;
  max_sidelobe: number | null;
  n_timesteps: number;
  cut_maj: Array<[number, number]>;
  cut_min: Array<[number, number]>;
  uv_edges: number[];
  weight_histogram: number[];
  natural_weight_histogram?: number[];
  /** Active uv cut (wavelengths) parsed from -minuv-l / -maxuv-l, if any. */
  minuv_lambda?: number;
  maxuv_lambda?: number;
  image_b64: string;
  /** Same field resampled on a finer grid (exact Fourier resampling) when the main lobe spans
   * only a few measurement pixels; absent when `image_b64` is already fine enough. */
  display_size?: number;
  display_cell_arcsec?: number;
  display_image_b64?: string;
  provenance: Provenance;
}

export interface UvResponse {
  u: number[];
  v: number[];
  n_total: number;
  n_returned: number;
  n_timesteps: number;
  subband_freqs_mhz: number[];
  umax_lambda: number;
  /** Min / max projected baseline length sqrt(u² + v²) in wavelengths. */
  qmin_lambda?: number;
  qmax_lambda?: number;
  /** Shortest / longest baseline (m) of the active (post-flagging, post-band-exclusion) array. */
  bmin_m?: number;
  bmax_m?: number;
  provenance: Provenance;
}

export interface PreviewFootprint {
  model_id: string;
  name: string;
  color_index: number;
  kind: "catalogue" | "image";
  corners_lm?: Array<[number, number]>;
  min_l_deg: number;
  max_l_deg: number;
  min_m_deg: number;
  max_m_deg: number;
}

export interface PrimaryBeamProfile {
  fwhm_radius_deg: number;
  cutoff_radius_deg: number | null;
  cutoff: number;
  max_radius_deg: number;
  valid_down_to_power: number;
  power: number[];
  pa_deg: number;
  sin_elevation: number;
}

export interface PreviewMeta {
  size: number;
  /** Measured noise rms of the displayed (possibly pixel-averaged) preview, Jy/beam. */
  sigma_jy: number;
  expected_sigma_jy: number;
  /**
   * Thermal noise of the full-resolution image, Jy/beam: independent of zoom and drawn or not
   * (0 for noiseless plans and the Jy/pixel model views). Absent from older servers.
   */
  image_sigma_jy?: number;
  /** Whether thermal noise was drawn into this preview. */
  noise_drawn?: boolean;
  pixel_averaged: boolean;
  cell_arcsec: number;
  center_l_deg: number;
  center_m_deg: number;
  fov_deg: number;
  active_fov_deg: number;
  active_tag: string;
  stokes?: string;
  pb_fwhm_deg: number;
  beam_model: BeamModel;
  pb_corrected: boolean;
  pb_cutoff: number;
  pb_profile: PrimaryBeamProfile;
  simulation_fov_deg: number;
  center_ra_deg: number;
  center_dec_deg: number;
  psf_maj_arcsec: number;
  psf_min_arcsec: number;
  psf_pa_deg: number;
  unit: string;
  view: PreviewView;
  gridding: GriddingMode;
  channel: number | null;
  channel_freq_mhz?: number | null;
  n_output_channels?: number;
  vmin: number;
  vmax: number;
  footprints: PreviewFootprint[];
  provenance: Provenance;
  /** Restored view: present when CLEAN residuals are drawn. Dirty view: always present (the
   * whole sky is drawn through the dirty beam, whatever the switch). */
  residuals?: ResidualMeta | null;
  /** Present when realistic bandwidth and time-average smearing is enabled in observed views. */
  smearing?: SmearingMeta | null;
  calibration?: CalibrationMeta | null;
}

export interface CalibrationParams {
  amp_rms_pct: number;
  phase_rms_deg: number;
  interval_s: number | null;
  seed: number;
}

export const DEFAULT_CALIBRATION: CalibrationParams = {
  amp_rms_pct: 2,
  phase_rms_deg: 5,
  interval_s: 60,
  seed: 1,
};

export interface CalibrationMeta extends CalibrationParams {
  interval_s: number;
  solution_intervals: number;
  coherence: number;
  /** Full-resolution calibration scatter rms (pixel-averaging corrected), Jy/beam. */
  layer_rms_jy: number;
  /** Displayed (pixel-averaged) calibration scatter rms in the viewport, Jy/beam. */
  layer_rms_display_jy?: number;
  layer_peak_jy: number;
  brightest_apparent_peak_jy: number | null;
  predicted_dr: number | null;
  measured_dr: number | null;
  provenance: Provenance;
}

/** Bandwidth and time-average smearing summary for the displayed sky preview. */
export interface SmearingMeta {
  min_retention: number;
  bw_min_retention: number;
  time_min_retention: number;
  channel_width_mhz: number;
  dump_time_s: number;
  max_smear_arcsec: number;
}

/** What CLEAN leaves behind in the preview (Estimate). */
export interface ResidualMeta {
  /** Residual level CLEAN stops at, Jy/beam (null: nothing is deconvolved). */
  threshold_jy: number | null;
  limited_by: "imager" | "niter" | "threshold" | "auto-threshold" | "dirty view";
  niter: number;
  sigma_jy: number | null;
  outside_count: number;
  outside_flux_jy: number | null;
  brightest_outside_jy: number | null;
  /** Sources too far out to render (beyond 1.5 image widths of the phase centre). */
  dropped_count: number;
  dropped_flux_jy: number | null;
  /** Full-resolution (pixel-averaging corrected) and displayed rms, plus displayed peak, of the
   * residual layer in this view (null in the dirty view, where the layer is the whole image
   * rather than something added to it). */
  layer_rms_jy: number | null;
  layer_rms_display_jy?: number | null;
  layer_peak_jy: number | null;
  levels: number;
  /** WSClean runs multiscale CLEAN; the estimate assumes Högbom-like CLEAN, so the
   * extended-emission residual is a conservative upper bound. */
  multiscale: boolean;
  /** Share of the apparent flux inside the image left uncleaned (1 when nothing is
   * deconvolved, 0 with no flux inside). */
  uncleaned_fraction: number | null;
}

export interface PreviewResult {
  data: Float32Array;
  meta: PreviewMeta;
  /** Zoom factor requested when this preview buffer was rendered. */
  renderedZoom?: number;
}

/** Turn any FastAPI error body into a readable message (never "[object Object]").
 *
 * Handles `{"detail": "text"}`, Pydantic validation arrays
 * (`{"detail": [{"loc": ["body", "config", "fov_deg"], "msg": "..."}]}`),
 * nested objects and plain-text bodies. */
export function formatApiError(body: string, status?: number): string {
  const fallback = status ? `HTTP ${status}` : "Request failed";
  const text = body?.trim() ?? "";
  if (!text) return fallback;
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    // Plain-text or HTML error page: keep it short.
    return text.length > 400 ? `${text.slice(0, 400)}…` : text;
  }
  const fmtDetail = (detail: unknown): string => {
    if (detail == null) return "";
    if (typeof detail === "string") return detail;
    if (typeof detail === "number" || typeof detail === "boolean") return String(detail);
    if (Array.isArray(detail)) {
      return detail
        .map((item) => {
          if (item && typeof item === "object" && "msg" in item) {
            const rec = item as { loc?: unknown; msg?: unknown };
            const loc = Array.isArray(rec.loc)
              ? rec.loc.filter((p) => p !== "body" && p !== "query").map(String).join(".")
              : "";
            const msg = String(rec.msg ?? "invalid value").replace(/^Value error,\s*/i, "");
            return loc ? `${loc}: ${msg}` : msg;
          }
          return fmtDetail(item);
        })
        .filter(Boolean)
        .join("; ");
    }
    if (typeof detail === "object") {
      const rec = detail as Record<string, unknown>;
      if ("detail" in rec) return fmtDetail(rec.detail);
      if ("message" in rec) return fmtDetail(rec.message);
      if ("msg" in rec) return fmtDetail(rec.msg);
      if ("error" in rec) return fmtDetail(rec.error);
      try {
        return JSON.stringify(detail);
      } catch {
        return "";
      }
    }
    return String(detail);
  };
  return fmtDetail(parsed) || fallback;
}

/** A request that failed. `status` is null when the server did not answer at all. */
export class ApiError extends Error {
  readonly status: number | null;
  /** The server does not have this page's sky models any more: the session ended, or it was restarted. */
  readonly sessionGone: boolean;

  constructor(message: string, status: number | null, sessionGone = false) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.sessionGone = sessionGone;
  }

  /** Asking again can help: no answer, or a server fault rather than a refused plan. */
  get temporary(): boolean {
    return this.status == null || this.status >= 500;
  }
}

/** fetch() that throws a readable ApiError unless the server answered with success. */
async function request(url: string, init?: RequestInit): Promise<Response> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch (e) {
    // Browsers report a lost connection as a bare TypeError ("Failed to fetch"). Aborts pass through.
    if (e instanceof TypeError) {
      throw new ApiError("The planner server does not answer. Check that it is still running.", null);
    }
    throw e;
  }
  if (!res.ok) {
    const body = await res.text();
    const sessionGone = res.status === 410 && /"code":\s*"session_gone"/.test(body);
    throw new ApiError(formatApiError(body, res.status), res.status, sessionGone);
  }
  return res;
}

async function jsonReq<T>(url: string, init?: RequestInit): Promise<T> {
  return (await (await request(url, init)).json()) as T;
}

export const api = {
  health: () => jsonReq<HealthInfo>("/api/health"),
  telescopes: () => jsonReq<TelescopesResponse>("/api/telescopes"),
  presets: () => jsonReq<PresetsResponse>("/api/presets"),
  resolveName: (q: string, online = true) =>
    jsonReq<{
      resolved: boolean;
      ra_deg?: number;
      dec_deg?: number;
      source?: string;
      name?: string;
      formatted?: string;
    }>(`/api/resolve-name?q=${encodeURIComponent(q)}&online=${online}`),

  loadDemos: (
    sessionId: string | null,
    centerRa?: number,
    centerDec?: number,
    center?: string | null,
    config?: unknown,
  ) =>
    jsonReq<{
      session_id: string;
      center_ra_deg: number;
      center_dec_deg: number;
      /** True when no phase centre or non-demo model fixed the centre (RA 150°, Dec −30° used). */
      fallback_center?: boolean;
      models: StoredModelInfo[];
    }>("/api/models/demos", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(
        center?.trim()
          ? { session_id: sessionId, center: center.trim() }
          : config !== undefined
            ? { session_id: sessionId, config }
            : {
                session_id: sessionId,
                center_ra_deg: centerRa ?? 150,
                center_dec_deg: centerDec ?? -30,
              },
      ),
    }),

  generateBackgroundSources: (body: {
    extended_agn?: boolean;
    session_id: string | null;
    pb_fraction?: number;
    field_diameter_deg?: number;
    n_sources?: number;
    density_per_deg2?: number;
    seed: number;
    config?: SimConfigPayload;
    track_mode?: PlannerState["track_mode"];
    beam_model?: BeamModel;
    flagged_stations?: number[];
    low_model?: PlannerState["low_model"];
    min_el_deg?: number;
    center_ra_deg?: number;
    center_dec_deg?: number;
    frequency_mhz?: number;
    pb_fwhm_deg?: number;
  }) =>
    jsonReq<{
      session_id: string;
      model: StoredModelInfo | null;
      summary: BackgroundSourcesSummary;
    }>("/api/models/background", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      },
    ),

  uploadModel: async (
    file: File,
    opts: {
      sessionId: string | null;
      kind?: string;
      attachToModelId?: string;
      centerRaDeg?: number;
      centerDecDeg?: number;
    },
  ) => {
    const fd = new FormData();
    fd.append("file", file);
    if (opts.sessionId) fd.append("session_id", opts.sessionId);
    if (opts.kind) fd.append("kind", opts.kind);
    if (opts.attachToModelId) fd.append("attach_to_model_id", opts.attachToModelId);
    if (opts.centerRaDeg != null) fd.append("center_ra_deg", String(opts.centerRaDeg));
    if (opts.centerDecDeg != null) fd.append("center_dec_deg", String(opts.centerDecDeg));
    return jsonReq<{ session_id: string; model: StoredModelInfo; models?: StoredModelInfo[] }>(
      "/api/models",
      {
        method: "POST",
        body: fd,
      },
    );
  },

  uploadModelDirectory: async (
    entries: Array<{ file: File; relpath: string }>,
    opts: {
      sessionId: string | null;
      kind?: string;
      attachToModelId?: string;
      centerRaDeg?: number;
      centerDecDeg?: number;
    },
  ) => {
    const fd = new FormData();
    for (const item of entries) {
      fd.append("files", item.file, item.file.name);
      fd.append("relpaths", item.relpath);
    }
    if (opts.sessionId) fd.append("session_id", opts.sessionId);
    if (opts.kind) fd.append("kind", opts.kind);
    if (opts.attachToModelId) fd.append("attach_to_model_id", opts.attachToModelId);
    if (opts.centerRaDeg != null) fd.append("center_ra_deg", String(opts.centerRaDeg));
    if (opts.centerDecDeg != null) fd.append("center_dec_deg", String(opts.centerDecDeg));
    return jsonReq<{ session_id: string; model: StoredModelInfo; models?: StoredModelInfo[] }>(
      "/api/models/upload-dir",
      {
        method: "POST",
        body: fd,
      },
    );
  },

  attachLocalModel: (body: {
    session_id: string | null;
    path: string;
    kind?: string;
    attach_to_model_id?: string | null;
  }) =>
    jsonReq<{ session_id: string; model: StoredModelInfo; models?: StoredModelInfo[] }>(
      "/api/models/local",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      },
    ),

  upsertBuilderModel: (body: {
    session_id: string | null;
    model_id?: string | null;
    name: string;
    center_ra_deg: number;
    center_dec_deg: number;
    sources: InlineSourceInput[];
  }) =>
    jsonReq<{ session_id: string; model: StoredModelInfo }>("/api/models/builder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  listModels: (sessionId: string) =>
    jsonReq<{ session_id: string; models: StoredModelInfo[] }>(
      `/api/models?session_id=${encodeURIComponent(sessionId)}`,
    ),

  toggleModel: (modelId: string, sessionId: string, enabled: boolean) =>
    jsonReq<{ session_id: string; model: StoredModelInfo }>(
      `/api/models/${encodeURIComponent(modelId)}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, enabled }),
      },
    ),

  moveModel: (
    modelId: string,
    body: {
      session_id: string;
      target_ra_deg?: number;
      target_dec_deg?: number;
      center?: string;
      restore?: boolean;
      center_ra_deg?: number;
      center_dec_deg?: number;
    },
  ) =>
    jsonReq<{ session_id: string; model: StoredModelInfo }>(
      `/api/models/${encodeURIComponent(modelId)}/move`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      },
    ),

  deleteModel: (modelId: string, sessionId: string) =>
    jsonReq<{ deleted: string }>(
      `/api/models/${encodeURIComponent(modelId)}?session_id=${encodeURIComponent(sessionId)}`,
      { method: "DELETE" },
    ),

  estimate: (body: Record<string, unknown>, signal?: AbortSignal) =>
    jsonReq<EstimateResponse>("/api/estimate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    }),

  solveTime: (body: Record<string, unknown> & { target_rms_jy: number; mode: SolveMode }) =>
    jsonReq<SolveTimeResponse>(
      "/api/solve-time",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      },
    ),

  psf: (body: Record<string, unknown>, signal?: AbortSignal) =>
    jsonReq<PsfResponse>("/api/psf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    }),

  uv: (body: Record<string, unknown>, signal?: AbortSignal) =>
    jsonReq<UvResponse>("/api/uv", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    }),

  preview: async (body: Record<string, unknown>, signal?: AbortSignal): Promise<PreviewResult> => {
    const res = await request("/api/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    const metaHeader = res.headers.get("X-Preview-Meta");
    if (!metaHeader) throw new Error("Missing X-Preview-Meta header");
    const meta = JSON.parse(metaHeader) as PreviewMeta;
    const buf = await res.arrayBuffer();
    const expectedBytes = meta.size * meta.size * 4;
    if (buf.byteLength !== expectedBytes) {
      throw new Error(`Truncated preview payload (${buf.byteLength} / ${expectedBytes} B)`);
    }
    const renderedZoom = typeof body.zoom === "number" && body.zoom > 0 ? body.zoom : 1;
    return { data: new Float32Array(buf), meta, renderedZoom };
  },

  previewFits: async (body: Record<string, unknown>): Promise<{ blob: Blob; filename: string }> => {
    const res = await request("/api/preview/fits", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const cd = res.headers.get("Content-Disposition") ?? "";
    const match = cd.match(/filename="?([^"]+)"?/i);
    const filename = match?.[1] ?? "skasim-preview.fits";
    return { blob: await res.blob(), filename };
  },

  generateSefd: (body: {
    telescope: string;
    telescope_version?: string | null;
    frequency_mhz: number;
    bandwidth_mhz?: number;
    low_model?: PlannerState["low_model"];
  }) =>
    jsonReq<{ filename: string; json: string; n_stations: number; band: string; provenance: Provenance }>(
      "/api/sefd/generate",
      { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) },
    ),

  downloadCatalogue: async (modelId: string, sessionId: string): Promise<string> => {
    const res = await request(
      `/api/models/${encodeURIComponent(modelId)}/catalogue?session_id=${encodeURIComponent(sessionId)}`,
    );
    return res.text();
  },

  exportConfig: (
    config: SimConfigPayload,
    extra_flags: Record<string, string>,
    session_id?: string | null,
    model_ids?: string[],
    merge_catalogues = true,
    low_model?: PlannerState["low_model"],
  ) =>
    jsonReq<{
      json: string;
      parsed: Record<string, unknown>;
      catalogues: Record<string, unknown[]>;
      component_catalogue_count?: number;
      /** Every relative file the config references (all go into the run bundle). */
      files?: ExportFile[];
      /** Absolute paths on the server's disk: referenced but not bundled. */
      external_files?: string[];
    }>("/api/config/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ config, extra_flags, session_id, model_ids, merge_catalogues, low_model }),
    }),

  /** Run bundle: zip of the config and every sky-model file it references. */
  exportBundle: async (body: {
    config: SimConfigPayload;
    extra_flags: Record<string, string>;
    session_id?: string | null;
    model_ids?: string[];
    merge_catalogues?: boolean;
    low_model?: PlannerState["low_model"];
    /** Use this config text (edited in the Config tab) instead of the generated one. */
    config_text?: string;
    folder?: string;
  }): Promise<Blob> => {
    const res = await request("/api/config/bundle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return res.blob();
  },

  importConfig: (
    payload:
      | string
      | {
          raw_json?: string;
          filename?: string;
          config_path?: string;
          session_id?: string | null;
          /** Validate and convert only: no session is created or cleared (config editor). */
          parse_only?: boolean;
        },
  ) =>
    jsonReq<{
      config: ImportedSimConfig;
      extra_flags: Record<string, string>;
      checks: DiagnosticCheck[];
      dump_time_s?: number;
      session_id?: string;
      models?: StoredModelInfo[];
      /** Model files the config names but the server could not load (then none is loaded). */
      models_not_loaded?: { name: string; reason: string }[];
    }>("/api/config/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(typeof payload === "string" ? { raw_json: payload } : payload),
    }),

  exportSummary: async (body: Record<string, unknown>): Promise<string> => {
    const res = await request("/api/export/summary", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return res.text();
  },

  /** The WSClean command SKASim runs for each imaging pass, and a shell script of them. */
  wscleanCommands: (body: Record<string, unknown>) =>
    jsonReq<WscleanCommandsResponse>("/api/wsclean-commands", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  exportSession: (body: { state: Record<string, unknown>; ui?: unknown; sky_models?: unknown[] }) =>
    jsonReq<{ json: string }>("/api/session/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  importSession: (raw_json: string) =>
    jsonReq<{
      format_version: number;
      state: PlannerState;
      ui: unknown;
      /** null for a version-1 file (no models saved). */
      sky_models: unknown[] | null;
    }>("/api/session/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ raw_json }),
    }),
};
