import type { EstimateResponse, ImportedSimConfig, PlannerState, ReceiverBand, SimConfigPayload, TelescopeInfo } from "../api/client";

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

export function bundledSefd(telescope: string, band: string | undefined) {
  if (telescope === "SKA-MID-AAstar" && band && MID_TABLE_BANDS.has(band)) {
    return `data/sefd/ska-mid-aastar-band${band}-sefd.json`;
  }
  if (telescope === "SKA-LOW-AAstar" && band === "LOW") {
    return "data/sefd/ska-low-aastar-200mhz-300mhzbw-sefd.json";
  }
  return null;
}

/** Filename the backend's /api/sefd/generate endpoint uses for a station table
 * (`<array name lower>-band<id>-sefd.json`), so the downloaded file and the
 * config entry always match. */
export function generatedSefdName(telescope: string, band: string | undefined) {
  return `${telescope.toLowerCase()}-band${band ?? "X"}-sefd.json`;
}

/** SEFD table for a receiver: the SKASim bundled table when one exists,
 * otherwise the generated per-array/band table name. Never null. */
export function sefdFileFor(telescope: string, band: string | undefined) {
  return bundledSefd(telescope, band) ?? generatedSefdName(telescope, band);
}

export function isBundledSefd(file: string | null | undefined) {
  return !!file && file.startsWith("data/sefd/");
}

export function receiverBandOf(state: PlannerState, bands: Record<"MID" | "LOW", ReceiverBand[]>) {
  return receiverBand(
    bands[state.config.telescope.startsWith("SKA-LOW") ? "LOW" : "MID"],
    state.config.observation.frequency_mhz,
  );
}

// SEFD-based thermal noise stays ON across every array and band. On a receiver
// change, the SEFD table follows the receiver (bundled table when SKASim ships
// one, otherwise the generated table name) and the noise mode the user picked
// is preserved — we never silently switch noise off.
export function updateSefdForReceiver(
  prev: PlannerState,
  next: PlannerState,
  bands: Record<"MID" | "LOW", ReceiverBand[]>,
): PlannerState {
  const band = receiverBandOf(next, bands);
  const telescope = next.config.telescope;
  if (prev.config.telescope === telescope && receiverBandOf(prev, bands) === band &&
      (!telescope.startsWith("SKA-LOW") || prev.low_model === next.low_model)) return next;
  const noise = next.config.noise_injection;
  const enabled = noise?.enabled ?? true;
  return {
    ...next,
    config: {
      ...next.config,
      noise_injection: { enabled, sefd_file: sefdFileFor(telescope, band), eta_c: noise?.eta_c ?? 0.88 },
    },
  };
}

/* ------------------------------------------------------------------ */
/* Receiver-band station exclusions                                    */
/* ------------------------------------------------------------------ */

/** MeerKAT dishes carry UHF/L/S-band receivers only: none for SKA-MID Bands 3, 4, 5a, 5b. */
export const MEERKAT_MAX_FREQ_MHZ = 1760;

/** Instant client-side rule: station indices without a receiver at `freqMhz`. */
export function clientBandExcluded(tel: TelescopeInfo | null | undefined, freqMhz: number): number[] {
  if (!tel || tel.instrument !== "MID" || !tel.station_types || !(freqMhz > MEERKAT_MAX_FREQ_MHZ)) return [];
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

const UV_FLAG_RE = /(^|\s)-(minuv|maxuv)-l(?:\s+(\S+))?(?=\s|$)/g;

export interface UvCut {
  min: number | null;
  max: number | null;
}

/** Parse `-minuv-l <λ>` / `-maxuv-l <λ>` out of a WSClean extra-flags string. */
export function parseUvCut(flags: string | null | undefined): UvCut {
  const cut: UvCut = { min: null, max: null };
  if (!flags) return cut;
  for (const m of flags.matchAll(UV_FLAG_RE)) {
    const v = Number(m[3]);
    if (!Number.isFinite(v) || v <= 0) continue;
    if (m[2] === "minuv") cut.min = v;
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
