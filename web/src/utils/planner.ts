import type {
  EstimateResponse,
  ImagingPassConfig,
  ImportedSimConfig,
  PlannerState,
  ReceiverBand,
  SimConfigPayload,
  StoredModelInfo,
  TelescopeConfiguration,
  TelescopeInfo,
} from "../api/client";
import { fmtSkasimCenter } from "./format.ts";

type Observation = SimConfigPayload["observation"];
export type SpectralPair = "bw-n" | "bw-width" | "n-width";

export function spectralPair(obs: Observation): SpectralPair {
  if (obs.channel_width_mhz == null) return "bw-n";
  return obs.bandwidth_mhz == null ? "n-width" : "bw-width";
}

export function spectralGrid(obs: Observation) {
  const { bandwidth_mhz: bw, n_channels: n, channel_width_mhz: width } = obs;
  const ratio = bw != null && width != null ? bw / width : 8;
  const floor = Math.floor(ratio);
  // SKASim rounds exact half-channel ties to the nearest even integer.
  const channels = n ?? Math.max(1, ratio - floor === 0.5 ? floor + floor % 2 : Math.round(ratio));
  const bandwidth = bw ?? (n != null && width != null ? n * width : 100);
  const channelWidth = width ?? bandwidth / channels;
  return { bandwidth: channels * channelWidth, channels, channelWidth };
}

/** Effective output channel count for the active imaging pass, matching backend `effective_cube_channels`. */
export function effectiveOutputChannels(state: PlannerState): number {
  const nCh = spectralGrid(state.config.observation).channels;
  const pass =
    state.config.imaging.find((p) => p.tag === state.active_tag) ?? state.config.imaging[0];
  if (!pass || pass.spectral_mode !== "cube" || (pass.imager ?? "oskar-dirty") !== "wsclean") {
    return nCh;
  }
  const combined = `${pass.wsclean_command ?? ""} ${state.extra_flags?.[pass.tag] ?? ""}`.trim();
  let flagChOut: number | null = null;
  if (combined) {
    const tokens = tokenizeFlags(combined);
    for (let i = 0; i < tokens.length; i++) {
      const low = tokens[i].toLowerCase();
      if ((low === "-channels-out" || low === "--channels-out") && i + 1 < tokens.length) {
        const parsed = Number(tokens[i + 1]);
        if (Number.isInteger(parsed) && parsed >= 1) {
          flagChOut = parsed;
        }
      }
    }
  }
  const chOut = flagChOut ?? pass.channels_out ?? null;
  if (chOut == null) return nCh;
  return Math.max(1, Math.min(Math.trunc(chOut), nCh));
}

// The import endpoint preserves omitted fields. Fill in the scalar SKASim defaults
// the form needs while keeping optional grid and geometry fields absent.
export function editableConfig(config: ImportedSimConfig): SimConfigPayload {
  return {
    ...config,
    telescope: config.telescope ?? "SKA1MID",
    center: config.center ?? null,
    observation: {
      ...config.observation,
      frequency_mhz: config.observation?.frequency_mhz ?? 700,
      observation_time_s: config.observation?.observation_time_s ?? 600,
    },
    imaging: (config.imaging ?? [{}]).map((pass) => ({
      ...pass,
      tag: pass.tag ?? "default",
      imager: pass.imager ?? "oskar-dirty",
    })),
  };
}

const MID_TABLE_BANDS = new Set(["1", "2", "5a", "5b"]);

// Match the registry's preference for bundled tables in overlapping MID bands.
export function receiverBand(bands: ReceiverBand[], frequency: number) {
  const candidates = bands.filter((b) => b.lo_mhz <= frequency && frequency <= b.hi_mhz);
  return candidates.sort((a, b) =>
    Number(MID_TABLE_BANDS.has(b.id)) - Number(MID_TABLE_BANDS.has(a.id)) ||
    Math.abs(frequency - a.center_mhz) - Math.abs(frequency - b.center_mhz),
  )[0]?.id;
}

/** Human-readable receiver band label across SKA, VLA, e-MERLIN, MeerKAT, LOFAR, ATCA, ALMA, SMA and CARMA. */
export function formatReceiverBandName(instrument: string | null | undefined, bandId: string, hiMhz?: number): string {
  if (bandId === "LOW") return "LOW";
  if (
    instrument === "MID" ||
    instrument === "ALMA" ||
    (hiMhz != null && hiMhz > 200 && /^(?:[1-9]|10)[ab]?$/.test(bandId))
  ) {
    return `Band ${bandId}`;
  }
  if (instrument === "SMA" || /^(?:230|345)$/.test(bandId)) return `${bandId} GHz`;
  if (/^\d+(?:cm|mm)$/.test(bandId)) return `${bandId} band`;
  if (bandId === "UHF" || bandId === "LBA" || bandId.startsWith("HBA") || /^S[0-4]$/.test(bandId)) {
    return bandId;
  }
  return `${bandId}-band`;
}

export function bundledSefd(telescope: string, band: string | undefined) {
  if (telescope === "SKA-MID-AAstar" && band && MID_TABLE_BANDS.has(band)) {
    return `data/sefd/ska-mid-aastar-band${band}-sefd.json`;
  }
  if (telescope === "SKA-LOW-AAstar" && band === "LOW") {
    return "data/sefd/ska-low-aastar-200mhz-300mhzbw-sefd.json";
  }
  return null;
}

/** Observatories for which the planner bundles published, literature-cited default SEFDs. */
export const LITERATURE_SEFD_OBSERVATORIES = new Set(["LOFAR", "ATCA", "ALMA", "CARMA", "SMA"]);

export function hasLiteratureSefd(t: TelescopeInfo | undefined, observatory?: string): boolean {
  if (t?.has_literature_sefd != null) return t.has_literature_sefd;
  return LITERATURE_SEFD_OBSERVATORIES.has(t?.name ?? observatory ?? "");
}

function sefdBandSlug(band: string): string {
  return band.trim().replace(/[^A-Za-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
}

/** Filename the backend's /api/sefd/generate endpoint uses for a station table
 * (`<array name lower>-band<id>-sefd.json`, or `lofar-<version>-band<id>-sefd.json` for LOFAR),
 * so the downloaded file and the config entry always match. */
export function generatedSefdName(
  telescope: string,
  band: string | undefined,
  version?: string | null,
) {
  const slug = sefdBandSlug(band ?? "X");
  if (telescope.toUpperCase() === "LOFAR" && version) {
    return `lofar-${version.toLowerCase()}-band${slug}-sefd.json`;
  }
  return `${telescope.toLowerCase()}-band${slug}-sefd.json`;
}

/** True when `file` matches the planner's auto-generated SEFD filename convention. */
export function isGeneratedSefdFile(file: string | null | undefined): boolean {
  return !!file && !isBundledSefd(file) && /^[a-z0-9._-]+-band[A-Za-z0-9._-]+-sefd\.json$/.test(file);
}

/** SEFD table for a receiver: the SKASim bundled table when one exists,
 * otherwise the generated per-array/band table name. Never null. */
export function sefdFileFor(
  telescope: string,
  band: string | undefined,
  version?: string | null,
) {
  return bundledSefd(telescope, band) ?? generatedSefdName(telescope, band, version);
}

export function isBundledSefd(file: string | null | undefined) {
  return !!file && file.startsWith("data/sefd/");
}

function nearestReceiverBandId(bands: ReceiverBand[], frequency: number): string | undefined {
  const hit = receiverBand(bands, frequency);
  if (hit) return hit;
  if (!bands.length) return undefined;
  return [...bands].sort((a, b) => {
    const da = frequency < a.lo_mhz ? a.lo_mhz - frequency : frequency > a.hi_mhz ? frequency - a.hi_mhz : 0;
    const db = frequency < b.lo_mhz ? b.lo_mhz - frequency : frequency > b.hi_mhz ? frequency - b.hi_mhz : 0;
    return da - db || Math.abs(frequency - a.center_mhz) - Math.abs(frequency - b.center_mhz);
  })[0]?.id;
}

/** Receiver band of an SKA array (undefined for non-SKA telescopes, which have no SKA bands). */
export function receiverBandOf(state: PlannerState, bands: Record<string, ReceiverBand[]>) {
  const inst = skaInstrumentOf(state.config.telescope);
  if (!inst) return undefined;
  return receiverBand(bands[inst] ?? [], state.config.observation.frequency_mhz);
}

// SEFD-based thermal noise stays ON across every SKA array and literature-SEFD observatory.
// On a receiver or version change, the SEFD table follows the receiver (bundled table when
// SKASim ships one, otherwise the generated table name) while preserving any user-supplied
// custom SEFD path and the noise mode the user picked.
export function updateSefdForReceiver(
  prev: PlannerState,
  next: PlannerState,
  bands: Record<string, ReceiverBand[]>,
): PlannerState {
  const telescope = next.config.telescope;
  const isSka = isSkaTelescope(telescope);
  const isLit = LITERATURE_SEFD_OBSERVATORIES.has(telescope);
  if (!isSka && !isLit) return next;
  const inst = isSka ? (skaInstrumentOf(telescope) ?? "MID") : telescope;
  const instBands = bands[inst] ?? [];
  const band = isSka
    ? receiverBand(instBands, next.config.observation.frequency_mhz)
    : nearestReceiverBandId(instBands, next.config.observation.frequency_mhz);
  const prevBand = isSka
    ? receiverBand(instBands, prev.config.observation.frequency_mhz)
    : nearestReceiverBandId(instBands, prev.config.observation.frequency_mhz);
  if (
    prev.config.telescope === telescope &&
    prev.config.telescope_version === next.config.telescope_version &&
    prevBand === band &&
    (!telescope.startsWith("SKA-LOW") || prev.low_model === next.low_model)
  ) {
    return next;
  }
  const noise = next.config.noise_injection;
  if (isLit && noise?.sefd_file && !isGeneratedSefdFile(noise.sefd_file)) {
    return next;
  }
  const enabled = noise?.enabled ?? true;
  return {
    ...next,
    config: {
      ...next.config,
      noise_injection: {
        enabled,
        sefd_file: sefdFileFor(telescope, band, next.config.telescope_version),
        eta_c: noise?.eta_c ?? 0.88,
      },
    },
  };
}

/* ------------------------------------------------------------------ */
/* Telescopes: matching, observatory grouping, labels                  */
/* ------------------------------------------------------------------ */

/** SKA arrays (SKA-MID-*, SKA-LOW-*, SKA1MID, SKA1LOW). */
export function isSkaTelescope(name: string | null | undefined): boolean {
  return !!name && /^ska/i.test(name.trim());
}

/** "MID" / "LOW" for SKA arrays, null for every other telescope. */
export function skaInstrumentOf(name: string | null | undefined): "MID" | "LOW" | null {
  if (!isSkaTelescope(name)) return null;
  return /low/i.test(name!) ? "LOW" : "MID";
}

/** Unique configuration key (e.g. "VLA:a"), with the documented fallback. */
export function telescopeKey(t: TelescopeInfo): string {
  return t.key ?? `${t.name}:${t.telescope_version ?? ""}`;
}

/** Observatory family of a configuration (e.g. "SKA-MID", "VLA", "ATCA"). */
export function observatoryOf(t: TelescopeInfo): string {
  return t.observatory ?? (t.instrument === "MID" ? "SKA-MID" : t.instrument === "LOW" ? "SKA-LOW" : t.name);
}

/** Selected telescope configuration: exact name + version match, falling back to the first
 * entry with the same name. All VLA configurations share `name: "VLA"` and differ only by
 * `telescope_version`, so the version is essential. */
export function findTelescope(
  telescopes: TelescopeInfo[],
  name: string | null | undefined,
  version?: string | null,
): TelescopeInfo | undefined {
  if (!name) return undefined;
  const lname = name.toLowerCase();
  const sameName = telescopes.filter((t) => t.name.toLowerCase() === lname);
  if (version == null) return sameName[0];
  return sameName.find((t) => t.telescope_version === version) ?? sameName[0];
}

/** Observatories shown as prominent pills (in this order) when present in /api/telescopes. */
export const CORE_OBSERVATORIES = ["SKA-MID", "SKA-LOW", "MeerKAT", "VLA", "e-MERLIN", "LOFAR"] as const;

/** Background field diameter options as fractions of the primary-beam FWHM. */
export const BG_PB_FRACTION_OPTIONS = [0.1, 0.25, 0.5, 1.0, 1.2, 1.5, 2.0] as const;
export const BG_FIELD_DEG_MIN = 0.01;
export const BG_FIELD_DEG_MAX = 10;

/** Background surface-density options (sources/deg²) with equivalent 1.4 GHz flux limits
 * from Matthews et al. (2021) integral counts (N(S_min < S < 1 Jy) = density). */
export const BG_DENSITY_OPTIONS: ReadonlyArray<{
  density: number;
  label: string;
  fluxLimitLabel: string;
}> = [
  { density: 10, label: "10", fluxLimitLabel: "18.6 mJy" },
  { density: 30, label: "30", fluxLimitLabel: "4.52 mJy" },
  { density: 100, label: "100", fluxLimitLabel: "782 µJy" },
  { density: 300, label: "300", fluxLimitLabel: "247 µJy" },
  { density: 1000, label: "1,000", fluxLimitLabel: "98 µJy" },
  { density: 3000, label: "3,000", fluxLimitLabel: "44 µJy" },
  { density: 10000, label: "10,000", fluxLimitLabel: "16 µJy" },
  { density: 30000, label: "30,000", fluxLimitLabel: "4.4 µJy" },
];

/** Group configurations by observatory: core observatories first, then the rest alphabetically. */
export function groupByObservatory(telescopes: TelescopeInfo[]): Array<{ observatory: string; arrays: TelescopeInfo[] }> {
  const groups = new Map<string, TelescopeInfo[]>();
  for (const t of telescopes) {
    const obs = observatoryOf(t);
    const list = groups.get(obs);
    if (list) list.push(t);
    else groups.set(obs, [t]);
  }
  const rank = (o: string) => {
    const i = (CORE_OBSERVATORIES as readonly string[]).indexOf(o);
    return i < 0 ? CORE_OBSERVATORIES.length : i;
  };
  return [...groups.entries()]
    .map(([observatory, arrays]) => ({ observatory, arrays }))
    .sort((a, b) => rank(a.observatory) - rank(b.observatory) || a.observatory.localeCompare(b.observatory));
}

/** Plural noun for the array elements: stations (aperture arrays), dishes or antennas. */
export function stationNoun(t: TelescopeInfo | null | undefined): "stations" | "dishes" | "antennas" {
  if (!t) return "stations";
  const obs = observatoryOf(t);
  if (obs === "SKA-LOW" || obs === "LOFAR" || t.instrument === "LOW") return "stations";
  if (obs === "SKA-MID" || obs === "MeerKAT" || t.instrument === "MID") return "dishes";
  return "antennas";
}

const fmtDiameter = (m: number) => `${Number(m.toPrecision(3))} m`;

/** Station sizes: "15 m", or "80 × 15 m + 64 × 13.5 m" when they differ. */
export function stationSizes(t: TelescopeInfo): string {
  const count = new Map<number, number>();
  for (const d of t.station_diameters_m) count.set(d, (count.get(d) ?? 0) + 1);
  const sizes = [...count].sort((a, b) => b[1] - a[1] || b[0] - a[0]);
  if (sizes.length < 2) return sizes.map(([d]) => fmtDiameter(d)).join("");
  return sizes.map(([d, n]) => (n > 1 ? `${n} × ` : "") + fmtDiameter(d)).join(" + ");
}

/** Short description of one array element (hover tips, flag notes). */
export function stationKindLabel(t: TelescopeInfo | null | undefined, index: number): string {
  if (!t) return "station";
  if (t.station_types?.[index] === "M") return "MeerKAT 13.5 m dish";
  const obs = observatoryOf(t);
  if (obs === "SKA-MID") return "SKA 15 m dish";
  if (obs === "SKA-LOW") return "SKA-Low station";
  if (obs === "LOFAR") return "LOFAR station";
  const size = t.station_diameters_m[index];
  const d = size ? ` ${fmtDiameter(size)}` : "";
  return `${obs}${d} ${stationNoun(t) === "dishes" ? "dish" : "antenna"}`;
}

/* ------------------------------------------------------------------ */
/* Observatory switching: receiver retuning and noise defaults          */
/* ------------------------------------------------------------------ */

/** Bundled SKASim SEFD tables per observatory (used when /api/telescopes omits default_sefd_file). */
const FALLBACK_SEFD: Record<string, string> = {
  "SKA-MID": "data/sefd/ska-mid-aastar-band2-sefd.json",
  "SKA-LOW": "data/sefd/ska-low-aastar-200mhz-300mhzbw-sefd.json",
  MeerKAT: "data/sefd/meerkat-sefd-Lband.json",
  VLA: "data/sefd/vla-sefd-Lband.json",
  "e-MERLIN": "data/sefd/emerlin-sefd.json",
};

/** Preferred configuration when an observatory is selected. */
const PREFERRED_CONFIG: Record<string, { name?: string; version?: string | null }> = {
  "SKA-MID": { name: "SKA-MID-AAstar" },
  "SKA-LOW": { name: "SKA-LOW-AAstar" },
  VLA: { name: "VLA", version: "a" },
  LOFAR: { name: "LOFAR", version: "dutch" },
};

interface ExampleTuning {
  freq: number;
  bw: number;
  /** Fixed channel width (MHz) instead of 64 channels. */
  width?: number;
}

/** Fallback observation tunings used when no continuum preset of the new observatory covers the
 * current frequency: SKA-MID band 2 continuum, SKA-Low full band, SKASim example configs (`configs/`)
 * for MeerKAT, VLA and e-MERLIN, LoTSS HBA defaults for LOFAR and the band-3 / 230 GHz /
 * 16 cm continuum presets for ALMA, SMA, CARMA and ATCA. */
const SKASIM_EXAMPLE_TUNING: Record<string, ExampleTuning> = {
  "SKA-MID": { freq: 1355, bw: 810 },
  "SKA-LOW": { freq: 200, bw: 300 },
  MeerKAT: { freq: 1284, bw: 856 },
  VLA: { freq: 1500, bw: 1000 },
  "e-MERLIN": { freq: 1510, bw: 512 },
  LOFAR: { freq: 144, bw: 48 },
  ATCA: { freq: 2100, bw: 2048 },
  ALMA: { freq: 97500, bw: 7500 },
  SMA: { freq: 230000, bw: 12000 },
  CARMA: { freq: 100000, bw: 4000 },
};

/** Default configuration of an observatory group. */
export function defaultConfigFor(observatory: string, arrays: TelescopeInfo[]): TelescopeInfo | undefined {
  const pref = PREFERRED_CONFIG[observatory];
  if (pref) {
    const hit = arrays.find((t) =>
      (pref.name == null || t.name === pref.name) && (pref.version === undefined || t.telescope_version === pref.version));
    if (hit) return hit;
  }
  return arrays[0];
}

/** SKASim SEFD table for a configuration, or null when SKASim bundles none. */
export function defaultSefdFor(t: TelescopeInfo | undefined, observatory: string): string | null {
  if (t && t.default_sefd_file !== undefined) return t.default_sefd_file ?? null;
  return FALLBACK_SEFD[observatory] ?? null;
}

/** "SKA-MID AA*", "VLA-A", "ATCA 6a", "MeerKAT". */
export function telescopeTitle(t: TelescopeInfo): string {
  const obs = observatoryOf(t);
  return t.label.toLowerCase().includes(obs.toLowerCase()) ? t.label : `${obs} ${t.label}`;
}

/** Titles of the worked examples and quick setups, which name a telescope and a band. */
export const QUICK_SETUP_TITLES = {
  meerkat: "MeerKAT — L-band continuum",
  vlaA: "VLA-A — L-band continuum (COSMOS)",
  midAA2: "SKA-MID AA2 — Band 2 Continuum",
  lowAAstar: "SKA-LOW AA* — Full Band 50–350 MHz",
} as const;
export const PRESET_TITLES = new Set<string>(Object.values(QUICK_SETUP_TITLES));

/** Plan title after a change of telescope: a title the user wrote stays, one that the planner
 * wrote for another telescope does not (it goes into the exported reports). */
export function titleForTelescope(title: string, arr: TelescopeInfo | undefined, telescopes: TelescopeInfo[]): string {
  const ours = PRESET_TITLES.has(title) || telescopes.some((t) => title === `${telescopeTitle(t)} plan`);
  return arr && ours ? `${telescopeTitle(arr)} plan` : title;
}

/** Switch the plan to another observatory: select its default configuration, retune the
 * receiver when the current frequency is outside `arr.freq_range_mhz` (or crossing between
 * SKA-Low/LOFAR <=350 MHz and GHz-band SKASim examples) and pick the bundled SEFD table. Without
 * one, no noise is set: there is no sensitivity until the user gives a noise level. Imaging
 * passes, FoV, pixels and WSClean flags are never touched. */
export type ContinuumPresetTable = Record<string, { freq_mhz: number; bandwidth_mhz: number }>;

/** Continuum preset of `table` for receiver band `band`: the entry with the band's id (SKA-Low
 * `LOW` -> `full`), else the widest preset that fits inside the band, ties broken by the
 * preset nearest the band centre (e.g. MeerKAT `S` -> `S2`). Undefined when none fits. */
export function continuumPresetForBand(
  table: ContinuumPresetTable | undefined,
  band: ReceiverBand,
): { freq_mhz: number; bandwidth_mhz: number } | undefined {
  if (!table) return undefined;
  const direct = table[band.id] ?? (band.id === "LOW" ? table.full : undefined);
  if (direct) return direct;
  const inside = Object.values(table)
    .filter((p) => p.freq_mhz - p.bandwidth_mhz / 2 >= band.lo_mhz - 1e-6 && p.freq_mhz + p.bandwidth_mhz / 2 <= band.hi_mhz + 1e-6)
    .sort((a, b) =>
      b.bandwidth_mhz - a.bandwidth_mhz ||
      Math.abs(a.freq_mhz - band.center_mhz) - Math.abs(b.freq_mhz - band.center_mhz));
  return inside[0];
}

/** Continuum preset of `table` for `frequency` (MHz): the widest preset whose `freq ± bw/2`
 * contains it (ties: nearest centre); otherwise the preset of the receiver band in `instBands`
 * that holds the frequency (RF coverage can be wider than the preset's IF window). */
export function continuumPresetCovering(
  table: ContinuumPresetTable | undefined,
  frequency: number,
  instBands: ReceiverBand[] = [],
): { freq_mhz: number; bandwidth_mhz: number } | null {
  if (!table) return null;
  const hits = Object.values(table)
    .filter((b) => Math.abs(frequency - b.freq_mhz) <= b.bandwidth_mhz / 2 + 1e-9)
    .sort((a, b) =>
      b.bandwidth_mhz - a.bandwidth_mhz || Math.abs(frequency - a.freq_mhz) - Math.abs(frequency - b.freq_mhz));
  if (hits.length) return hits[0];
  const holding = instBands
    .filter((b) => b.lo_mhz <= frequency && frequency <= b.hi_mhz)
    .sort((a, b) => Math.abs(frequency - a.center_mhz) - Math.abs(frequency - b.center_mhz));
  for (const band of holding) {
    const preset = continuumPresetForBand(table, band);
    if (preset) return preset;
  }
  return null;
}

export function switchObservatory(
  prev: PlannerState,
  observatory: string,
  arr: TelescopeInfo | undefined,
  continuum?: ContinuumPresetTable,
  instBands: ReceiverBand[] = [],
): PlannerState {
  const obs = prev.config.observation;
  // Every observatory switch resets the bandwidth to the new observatory's continuum preset for
  // the band that holds the current frequency, so a narrow setup (e.g. the 25 MHz SKASim HI
  // example) never carries over to another telescope's wideband receiver.
  const covering = continuumPresetCovering(continuum, obs.frequency_mhz, instBands);
  const rule = SKASIM_EXAMPLE_TUNING[observatory];
  const range = arr?.freq_range_mhz ?? null;
  const outOfRange = range != null && (obs.frequency_mhz < range[0] || obs.frequency_mhz > range[1]);
  const crossRegime =
    rule != null &&
    ((rule.freq <= 350 && obs.frequency_mhz > 350) || (rule.freq > 350 && obs.frequency_mhz <= 350));
  const lofarInLba = obs.frequency_mhz >= 10 && obs.frequency_mhz <= 90 && (obs.bandwidth_mhz == null || obs.bandwidth_mhz <= 80);
  const lofarInHba = obs.frequency_mhz >= 110 && obs.frequency_mhz <= 250 && (obs.bandwidth_mhz == null || obs.bandwidth_mhz <= 96);
  const lofarOutOfBand = observatory === "LOFAR" && !(lofarInLba || lofarInHba);
  const noPresetCovers = continuum != null && Object.keys(continuum).length > 0 && covering == null;
  const retune = rule != null && (outOfRange || crossRegime || lofarOutOfBand || noPresetCovers);
  const observation = covering && !outOfRange
    ? {
        ...obs,
        frequency_mhz: covering.freq_mhz,
        bandwidth_mhz: covering.bandwidth_mhz,
        n_channels: 64,
        channel_width_mhz: null,
      }
    : retune
    ? {
        ...obs,
        frequency_mhz: rule.freq,
        bandwidth_mhz: rule.bw,
        n_channels: rule.width != null ? null : 64,
        channel_width_mhz: rule.width ?? null,
      }
    : obs;
  // SKA arrays and observatories with published literature SEFDs keep SEFD injection ON.
  const litBand = hasLiteratureSefd(arr, observatory)
    ? nearestReceiverBandId(instBands, observation.frequency_mhz)
    : undefined;
  const sefd = defaultSefdFor(arr, observatory) ??
    (isSkaTelescope(arr?.name)
      ? FALLBACK_SEFD[observatory] ?? FALLBACK_SEFD["SKA-MID"]
      : hasLiteratureSefd(arr, observatory) && arr
        ? generatedSefdName(arr.name, litBand, arr.telescope_version)
        : null);
  const eta_c = prev.config.noise_injection?.eta_c ?? 0.88;
  const noise = sefd
    ? { noise_injection: { enabled: true, sefd_file: sefd, eta_c }, rms: false, noise_rms_start: null, noise_rms_end: null }
    : { noise_injection: { enabled: false, sefd_file: null, eta_c }, rms: false, noise_rms_start: null, noise_rms_end: null };
  return {
    ...prev,
    config: {
      ...prev.config,
      telescope: arr?.name ?? prev.config.telescope,
      telescope_version: arr ? arr.telescope_version ?? null : prev.config.telescope_version ?? null,
      observation,
      ...noise,
    },
  };
}

/** Receiver bands for the Spectrum tab: served directly from the backend registry
 * (strictly SKASim/Karabo metadata only — no hand-written client band tables). */
export function displayBandsFor(
  t: TelescopeInfo | null | undefined,
  bands: Record<string, ReceiverBand[]>,
): ReceiverBand[] {
  if (!t) return bands.MID ?? [];
  return bands[t.instrument] ?? [];
}

/* ------------------------------------------------------------------ */
/* Active-array baselines                                              */
/* ------------------------------------------------------------------ */

/** Exact min / max 3-D baseline (m) over the active stations (excluded indices skipped). */
export function activeBaselineRange(
  t: TelescopeInfo | null | undefined,
  excluded: (i: number) => boolean,
): { bminM: number; bmaxM: number } | null {
  if (!t || !t.e.length) return null;
  const { e, n, u } = t;
  const idx: number[] = [];
  for (let i = 0; i < e.length; i++) if (!excluded(i)) idx.push(i);
  if (idx.length < 2) return null;
  let bmin = Infinity;
  let bmax = 0;
  for (let a = 0; a < idx.length; a++) {
    const i = idx[a];
    const ei = e[i];
    const ni = n[i] ?? 0;
    const ui = u[i] ?? 0;
    for (let b = a + 1; b < idx.length; b++) {
      const j = idx[b];
      const d = Math.hypot(e[j] - ei, (n[j] ?? 0) - ni, (u[j] ?? 0) - ui);
      if (d > bmax) bmax = d;
      if (d > 0 && d < bmin) bmin = d;
    }
  }
  return Number.isFinite(bmin) && bmax > 0 ? { bminM: bmin, bmaxM: bmax } : null;
}

/* ------------------------------------------------------------------ */
/* Station-subset configurations (e.g. e-MERLIN with/without Lovell)   */
/* ------------------------------------------------------------------ */

export const CUSTOM_CONFIG_ID = "__custom__";

/** Match the current station flags against a telescope's named configurations.
 * Returns the matching configuration's `id`, `CUSTOM_CONFIG_ID` when the flags do not
 * match any configuration (e.g. manual flagging in the Array tab), or `null` when the
 * telescope defines no configurations. */
export function matchTelescopeConfiguration(
  configs: readonly TelescopeConfiguration[] | null | undefined,
  flaggedStations: readonly number[],
): string | null {
  if (!configs || !configs.length) return null;
  const current = [...new Set(flaggedStations)].sort((a, b) => a - b);
  for (const cfg of configs) {
    const target = [...new Set(cfg.flagged_stations)].sort((a, b) => a - b);
    if (
      target.length === current.length &&
      target.every((v, idx) => v === current[idx])
    ) {
      return cfg.id;
    }
  }
  return CUSTOM_CONFIG_ID;
}

/** Active station count and longest baseline (m) for a named station-subset configuration. */
export function configurationStats(
  tel: TelescopeInfo,
  cfg: TelescopeConfiguration,
): { activeCount: number; bmaxM: number | null } {
  const flagged = new Set(cfg.flagged_stations);
  const activeCount = tel.e.length > 0
    ? tel.e.reduce((acc, _, i) => acc + (flagged.has(i) ? 0 : 1), 0)
    : Math.max(0, tel.n_stations - flagged.size);
  const range = tel.has_layout === false ? null : activeBaselineRange(tel, (i) => flagged.has(i));
  return { activeCount, bmaxM: range?.bmaxM ?? null };
}

/* ------------------------------------------------------------------ */
/* Receiver-band station exclusions                                    */
/* ------------------------------------------------------------------ */

/** MeerKAT dishes carry UHF/L/S-band receivers only: none for SKA-MID Bands 3, 4, 5a, 5b. */
export const MEERKAT_MAX_FREQ_MHZ = 1760;
/** ATCA antenna CA06 (index 5) has no 3mm receiver; midpoint between 7mm (50 GHz) and 3mm (83 GHz). */
export const ATCA_3MM_MIN_FREQ_MHZ = 66500;

/** Instant client-side rule: station indices without a receiver at `freqMhz`. */
export function clientBandExcluded(tel: TelescopeInfo | null | undefined, freqMhz: number): number[] {
  if (!tel) return [];
  if (tel.name === "ATCA" && tel.e.length >= 6 && freqMhz >= ATCA_3MM_MIN_FREQ_MHZ) {
    return [5];
  }
  if (tel.instrument !== "MID" || !tel.station_types || !(freqMhz > MEERKAT_MAX_FREQ_MHZ)) return [];
  const out: number[] = [];
  const types = tel.station_types;
  for (let i = 0; i < types.length; i++) if (types[i] === "M") out.push(i);
  return out;
}

/** Band-excluded stations: the backend list when it is still valid for the current
 * frequency, otherwise the client rule (so a band change updates instantly). */
export function resolveBandExcluded(
  tel: TelescopeInfo | null | undefined,
  freqMhz: number,
  estimate: EstimateResponse | null | undefined,
): number[] {
  const local = clientBandExcluded(tel, freqMhz);
  const served = estimate?.band_excluded_stations;
  if (!tel || !estimate || !Array.isArray(served)) return local;
  // The served list is stale when the client rule flips between the estimate's band and now.
  if (clientBandExcluded(tel, estimate.grid.mean_freq_mhz).length !== local.length) return local;
  const n = tel.e.length;
  return served.filter((i) => Number.isInteger(i) && i >= 0 && i < n);
}

/* ------------------------------------------------------------------ */
/* uv-range cuts carried as WSClean flags (-minuv-l / -maxuv-l)         */
/* ------------------------------------------------------------------ */

const UV_FLAG_RE = /(^|\s)-(minuv|maxuv)-l(?:\s+(?!--?[a-z])(\S+))?(?=\s|$)/gi;

export interface UvCut {
  min: number | null;
  max: number | null;
}

/** Parse `-minuv-l <λ>` / `-maxuv-l <λ>` out of a WSClean extra-flags string. */
export function parseUvCut(flags: string | null | undefined): UvCut {
  const cut: UvCut = { min: null, max: null };
  if (!flags) return cut;
  for (const m of flags.matchAll(UV_FLAG_RE)) {
    if (m[3] === undefined) continue;
    const v = Number(m[3]);
    if (!Number.isFinite(v) || v <= 0) continue;
    if (m[2].toLowerCase() === "minuv") cut.min = v;
    else cut.max = v;
  }
  return cut;
}

/** Replace (or strip) the uv-range tokens, preserving every other flag. */
export function withUvCut(flags: string | null | undefined, min: number | null, max: number | null): string {
  const rest = (flags ?? "").replace(UV_FLAG_RE, " ").replace(/\s{2,}/g, " ").trim();
  const fmt = (v: number) => String(Number(v.toPrecision(4)));
  const parts = [rest];
  if (min != null && min > 0) parts.push(`-minuv-l ${fmt(min)}`);
  if (max != null && max > 0) parts.push(`-maxuv-l ${fmt(max)}`);
  return parts.filter(Boolean).join(" ");
}

/* ------------------------------------------------------------------ */
/* Primary-beam cutoff carried as WSClean flag (-primary-beam-limit)  */
/* ------------------------------------------------------------------ */

export const DEFAULT_PB_CUTOFF = 0.2;

const PB_LIMIT_FLAG_RE = /(^|\s)--?primary-beam-limit(?:\s+(?!--?[a-z])(\S+))?(?=\s|$)/gi;

/** Parse `-primary-beam-limit <0..1>` out of a WSClean flags string (last valid occurrence wins). */
export function parsePbLimit(flags: string | null | undefined): number | null {
  if (!flags) return null;
  let found: number | null = null;
  for (const m of flags.matchAll(PB_LIMIT_FLAG_RE)) {
    if (m[2] === undefined) continue;
    const v = Number(m[2]);
    if (Number.isFinite(v) && v > 0 && v < 1) found = v;
  }
  return found;
}

/** Resolve the active pass's PB cutoff from its WSClean flags (default 0.2 when absent). */
export function effectivePassPbCutoff(
  pass: Pick<ImagingPassConfig, "imager" | "wsclean_command"> | null | undefined,
  extraFlags: string | null | undefined,
): { value: number; fromFlag: boolean } {
  if (!pass || (pass.imager ?? "wsclean") !== "wsclean") {
    return { value: DEFAULT_PB_CUTOFF, fromFlag: false };
  }
  const combined = `${pass.wsclean_command ?? ""} ${extraFlags ?? ""}`.trim();
  const parsed = parsePbLimit(combined);
  return parsed != null ? { value: parsed, fromFlag: true } : { value: DEFAULT_PB_CUTOFF, fromFlag: false };
}

/** Format a fractional PB power level (e.g. 0.2 -> "20%", 0.005 -> "0.5%"). */
export function fmtPbPct(cutoff: number): string {
  return `${Number((cutoff * 100).toPrecision(3))}%`;
}

/* ------------------------------------------------------------------ */
/* Collision-free sync between structured WSClean fields & extra_flags */
/* ------------------------------------------------------------------ */

export type ManagedWscleanKey =
  | "clean_iterations"
  | "mgain"
  | "auto_mask"
  | "auto_threshold"
  | "channels_out"
  | "padding"
  | "threads"
  | "multiscale_scales"
  | "multiscale"
  | "join_channels"
  | "local_rms";

const VALUE_FLAG_TO_KEY: Record<string, ManagedWscleanKey> = {
  "-niter": "clean_iterations",
  "--niter": "clean_iterations",
  "-mgain": "mgain",
  "--mgain": "mgain",
  "-auto-mask": "auto_mask",
  "--auto-mask": "auto_mask",
  "-auto-threshold": "auto_threshold",
  "--auto-threshold": "auto_threshold",
  "-channels-out": "channels_out",
  "--channels-out": "channels_out",
  "-padding": "padding",
  "--padding": "padding",
  "-j": "threads",
  "-multiscale-scales": "multiscale_scales",
  "--multiscale-scales": "multiscale_scales",
};

const BOOL_FLAG_TO_ENTRY: Record<string, { key: "multiscale" | "join_channels" | "local_rms"; value: boolean }> = {
  "-multiscale": { key: "multiscale", value: true },
  "--multiscale": { key: "multiscale", value: true },
  "-no-multiscale": { key: "multiscale", value: false },
  "--no-multiscale": { key: "multiscale", value: false },
  "-join-channels": { key: "join_channels", value: true },
  "--join-channels": { key: "join_channels", value: true },
  "-no-join-channels": { key: "join_channels", value: false },
  "--no-join-channels": { key: "join_channels", value: false },
  "-local-rms": { key: "local_rms", value: true },
  "--local-rms": { key: "local_rms", value: true },
  "-no-local-rms": { key: "local_rms", value: false },
  "--no-local-rms": { key: "local_rms", value: false },
};

export const ALL_MANAGED_KEYS: readonly ManagedWscleanKey[] = [
  "clean_iterations",
  "mgain",
  "auto_mask",
  "auto_threshold",
  "channels_out",
  "padding",
  "threads",
  "multiscale_scales",
  "multiscale",
  "join_channels",
  "local_rms",
];

const IS_FLAG_RE = /^--?(?!(?:inf(?:inity)?|nan)$)[a-z]/i;

function quoteFlagToken(tok: string): string {
  return /\s/.test(tok) ? JSON.stringify(tok) : tok;
}

function tokenizeFlags(text: string): string[] {
  const tokens: string[] = [];
  const re = /"([^"\\]*(?:\\.[^"\\]*)*)"|'([^']*)'|(\S+)/g;
  for (const m of text.matchAll(re)) {
    const unquoted = m[1] !== undefined ? m[1].replace(/\\(.)/g, "$1") : m[2] !== undefined ? m[2] : m[3];
    // Split --flag=value or -flag=value for managed flags
    const eq = unquoted.match(/^(--?[a-z][a-z0-9-]*)=(.+)$/i);
    if (eq && (VALUE_FLAG_TO_KEY[eq[1].toLowerCase()] || BOOL_FLAG_TO_ENTRY[eq[1].toLowerCase()])) {
      tokens.push(eq[1], eq[2]);
    } else {
      tokens.push(unquoted);
    }
  }
  return tokens;
}

function applyManagedValueFlag(
  valKey: ManagedWscleanKey,
  raw: string,
  patch: Partial<ImagingPassConfig>,
): boolean {
  const trimmed = raw.trim();
  if (!trimmed) return false;
  if (valKey === "multiscale_scales") {
    const parts = trimmed.split(",");
    if (!parts.length || parts.some((p) => !p.trim())) return false;
    const scales = parts.map((p) => Number(p));
    if (scales.every((n) => Number.isFinite(n) && Number.isInteger(n) && n >= 0)) {
      patch.multiscale_scales = scales;
      return true;
    }
    return false;
  }
  const num = Number(trimmed);
  if (!Number.isFinite(num)) return false;
  if (valKey === "clean_iterations" && Number.isInteger(num) && num >= 0) {
    patch.clean_iterations = num;
    return true;
  }
  if (valKey === "channels_out" && Number.isInteger(num) && num >= 1) {
    patch.channels_out = num;
    return true;
  }
  if (valKey === "mgain" && num > 0 && num <= 1) {
    patch.mgain = num;
    return true;
  }
  if ((valKey === "auto_mask" || valKey === "auto_threshold") && num >= 0) {
    patch[valKey] = num;
    return true;
  }
  if (valKey === "padding" && num > 0) {
    patch.padding = num;
    return true;
  }
  if (valKey === "threads" && Number.isInteger(num) && num >= 1) {
    patch.threads = num;
    return true;
  }
  return false;
}

/** `-weight briggs R` at `tokens[i]` sets the pass's robust value, which is what SKASim passes on. */
function applyBriggsFlag(tokens: string[], i: number, patch: Partial<ImagingPassConfig>): boolean {
  if (!/^--?weight$/i.test(tokens[i]) || tokens[i + 1]?.toLowerCase() !== "briggs") return false;
  const robust = Number(tokens[i + 2]?.trim() || NaN);
  if (!Number.isFinite(robust)) return false;
  patch.robust = robust;
  return true;
}

/** Strip specific managed WSClean flags from an extra_flags string so form fields never collide. */
export function stripManagedWscleanFlags(
  extra: string | null | undefined,
  keys: readonly ManagedWscleanKey[],
): string {
  if (!extra?.trim() || !keys.length) return extra?.trim() ?? "";
  const drop = new Set<ManagedWscleanKey>(keys);
  const tokens = tokenizeFlags(extra);
  const out: string[] = [];
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const low = tok.toLowerCase();
    const valKey = VALUE_FLAG_TO_KEY[low];
    if (valKey && drop.has(valKey)) {
      if (i + 1 < tokens.length && !IS_FLAG_RE.test(tokens[i + 1])) i++;
      continue;
    }
    const boolEntry = BOOL_FLAG_TO_ENTRY[low];
    if (boolEntry && drop.has(boolEntry.key)) {
      continue;
    }
    out.push(quoteFlagToken(tok));
  }
  return out.join(" ");
}

/** Format all non-default managed WSClean fields + passthrough extra flags, one flag per line. */
export function formatWscleanFlagsLines(
  pass: ImagingPassConfig,
  extra: string | null | undefined,
): string {
  const lines: string[] = [];
  if (pass.clean_iterations != null && pass.clean_iterations !== 5000) {
    lines.push(`-niter ${pass.clean_iterations}`);
  }
  if (pass.mgain != null) {
    lines.push(`-mgain ${pass.mgain}`);
  }
  if (pass.auto_mask != null) {
    lines.push(`-auto-mask ${pass.auto_mask}`);
  }
  if (pass.auto_threshold != null) {
    lines.push(`-auto-threshold ${pass.auto_threshold}`);
  }
  if (pass.channels_out != null) {
    lines.push(`-channels-out ${pass.channels_out}`);
  }
  if (pass.padding != null) {
    lines.push(`-padding ${pass.padding}`);
  }
  if (pass.threads != null) {
    lines.push(`-j ${pass.threads}`);
  }
  if (pass.multiscale === true) {
    lines.push("-multiscale");
  }
  if (pass.multiscale_scales?.length) {
    lines.push(`-multiscale-scales ${pass.multiscale_scales.join(",")}`);
  }
  if (pass.join_channels === false) {
    lines.push("-no-join-channels");
  }
  if (pass.local_rms === false) {
    lines.push("-no-local-rms");
  }
  // Strip valid managed flags already rendered above while preserving any invalid tokens in extra.
  const { cleanedExtra: cleanExtra } = syncExtraWscleanFlags(extra ?? "");
  if (cleanExtra) {
    const tokens = tokenizeFlags(cleanExtra);
    let current: string[] = [];
    for (const tok of tokens) {
      const emitted = quoteFlagToken(tok);
      if (IS_FLAG_RE.test(tok) && current.length) {
        lines.push(current.join(" "));
        current = [emitted];
      } else {
        current.push(emitted);
      }
    }
    if (current.length) lines.push(current.join(" "));
  }
  return lines.join("\n");
}

/** Parse the multiline WSClean flags editor back into full managed pass fields + passthrough extra_flags.
 * Managed flags omitted from the editor reset back to their defaults (preserving explicit `true` for
 * `join_channels` / `local_rms` since they are omitted as defaults when formatted); invalid managed value
 * flags remain in `cleanedExtra` so backend diagnostics report `invalid_wsclean_flag`. */
export function parseWscleanFlagsEditor(
  text: string,
  currentPass?: ImagingPassConfig,
): {
  patch: Partial<ImagingPassConfig>;
  cleanedExtra: string;
} {
  const tokens = tokenizeFlags(text);
  const patch: Partial<ImagingPassConfig> = {
    clean_iterations: 5000,
    mgain: null,
    auto_mask: null,
    auto_threshold: null,
    channels_out: null,
    padding: null,
    threads: null,
    multiscale_scales: null,
    multiscale: false,
    join_channels: currentPass?.join_channels === true ? true : null,
    local_rms: currentPass?.local_rms === true ? true : null,
  };
  const kept: string[] = [];
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (applyBriggsFlag(tokens, i, patch)) {
      i += 2;
      continue;
    }
    const low = tok.toLowerCase();
    const valKey = VALUE_FLAG_TO_KEY[low];
    if (valKey) {
      if (i + 1 < tokens.length && !IS_FLAG_RE.test(tokens[i + 1])) {
        if (applyManagedValueFlag(valKey, tokens[i + 1], patch)) {
          i++;
          continue;
        }
        kept.push(quoteFlagToken(tok), quoteFlagToken(tokens[i + 1]));
        i++;
        continue;
      }
      kept.push(quoteFlagToken(tok));
      continue;
    }
    const boolEntry = BOOL_FLAG_TO_ENTRY[low];
    if (boolEntry) {
      patch[boolEntry.key] = boolEntry.value;
      continue;
    }
    kept.push(quoteFlagToken(tok));
  }
  return { patch, cleanedExtra: kept.join(" ") };
}

/** Extract any valid managed WSClean flags typed into extra_flags into structured pass fields. */
export function syncExtraWscleanFlags(extra: string): {
  patch: Partial<ImagingPassConfig>;
  cleanedExtra: string;
} {
  const tokens = tokenizeFlags(extra);
  const patch: Partial<ImagingPassConfig> = {};
  const kept: string[] = [];
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (applyBriggsFlag(tokens, i, patch)) {
      i += 2;
      continue;
    }
    const low = tok.toLowerCase();
    const valKey = VALUE_FLAG_TO_KEY[low];
    if (valKey) {
      if (i + 1 < tokens.length && !IS_FLAG_RE.test(tokens[i + 1])) {
        if (applyManagedValueFlag(valKey, tokens[i + 1], patch)) {
          i++;
          continue;
        }
        kept.push(quoteFlagToken(tok), quoteFlagToken(tokens[i + 1]));
        i++;
        continue;
      }
      kept.push(quoteFlagToken(tok));
      continue;
    }
    const boolEntry = BOOL_FLAG_TO_ENTRY[low];
    if (boolEntry) {
      patch[boolEntry.key] = boolEntry.value;
      continue;
    }
    kept.push(quoteFlagToken(tok));
  }
  return { patch, cleanedExtra: kept.join(" ") };
}

/* ------------------------------------------------------------------ */
/* Sky-model intrinsic centre and FoV                                  */
/* ------------------------------------------------------------------ */

export interface ModelSkyBounds {
  raDeg: number;
  decDeg: number;
  centerStr: string;
  fovDeg: number | null;
}

/** Combined sky centre and enclosing square FoV for one or more sky models. */
export function combinedModelBounds(models: StoredModelInfo[]): ModelSkyBounds | null {
  const valid = models.filter(
    (m) => m.center_ra_deg != null && m.center_dec_deg != null &&
      Number.isFinite(m.center_ra_deg) && Number.isFinite(m.center_dec_deg),
  );
  if (!valid.length) return null;
  if (valid.length === 1) {
    const m = valid[0];
    const raDeg = m.center_ra_deg!;
    const decDeg = m.center_dec_deg!;
    return {
      raDeg,
      decDeg,
      centerStr: m.center_str ?? fmtSkasimCenter(raDeg, decDeg),
      fovDeg: m.model_fov_deg != null && m.model_fov_deg > 0 ? Number(m.model_fov_deg.toPrecision(4)) : null,
    };
  }
  let vx = 0;
  let vy = 0;
  let vz = 0;
  for (const m of valid) {
    const ra = (m.center_ra_deg! * Math.PI) / 180;
    const dec = (m.center_dec_deg! * Math.PI) / 180;
    vx += Math.cos(dec) * Math.cos(ra);
    vy += Math.cos(dec) * Math.sin(ra);
    vz += Math.sin(dec);
  }
  const norm = Math.hypot(vx, vy, vz);
  const raDeg = norm > 1e-9 ? (((Math.atan2(vy, vx) * 180) / Math.PI) % 360 + 360) % 360 : valid[0].center_ra_deg!;
  const decDeg = norm > 1e-9 ? (Math.asin(Math.max(-1, Math.min(1, vz / norm))) * 180) / Math.PI : valid[0].center_dec_deg!;
  const dec0 = (decDeg * Math.PI) / 180;

  let maxHalf = 0;
  let bounded = true;
  for (const m of valid) {
    const dRa = ((m.center_ra_deg! - raDeg) * Math.PI) / 180;
    const dec1 = (m.center_dec_deg! * Math.PI) / 180;
    const cosC = Math.sin(dec0) * Math.sin(dec1) + Math.cos(dec0) * Math.cos(dec1) * Math.cos(dRa);
    if (cosC <= 0.15) {
      bounded = false;
      break;
    }
    const dlDeg = ((Math.cos(dec1) * Math.sin(dRa)) / cosC) * (180 / Math.PI);
    const dmDeg =
      ((Math.cos(dec0) * Math.sin(dec1) - Math.sin(dec0) * Math.cos(dec1) * Math.cos(dRa)) / cosC) *
      (180 / Math.PI);
    const halfM = (m.model_fov_deg ?? 0) / 2;
    maxHalf = Math.max(maxHalf, Math.abs(dlDeg) + halfM, Math.abs(dmDeg) + halfM);
  }
  const fovDeg = bounded && maxHalf > 1e-4 ? Math.min(180, Number((2 * maxHalf * 1.04).toPrecision(4))) : null;
  return { raDeg, decDeg, centerStr: fmtSkasimCenter(raDeg, decDeg), fovDeg };
}
