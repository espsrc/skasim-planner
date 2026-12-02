import type { ImportedSimConfig, PlannerState, ReceiverBand, SimConfigPayload } from "../api/client";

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
