/* Key results of the active imaging pass, in two layouts:
 *   - ResultsRail: right-hand column (hero continuum rms, tile grid, checks, details);
 *   - ResultsBand: one-line band above the workspace when the rail is hidden.
 * ChecksList is shared by the rail and the header's checks popover. */

import { memo, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import type {
  DiagnosticCheck,
  EstimateResponse,
  ImagingPassConfig,
  Provenance,
  SimConfigPayload,
  TelescopeInfo,
} from "../api/client";
import { fmtAngleArcsec, fmtBytes, fmtDeg, fmtDuration, fmtFreq, fmtKelvin, fmtLength, fmtRaDecShort, fmtRms } from "../utils/format";
import { observatoryOf, telescopeTitle, stationSizes } from "../utils/planner";
import { Icon } from "./Icons";
import { ProvenanceBadge } from "./ProvenanceBadge";

/** SKASim 0.5 pipeline correlator dump time (s), used when the estimate omits it. */
const DEFAULT_DUMP_S = 8;

interface ResultItem {
  id: string;
  label: ReactNode;
  /** Formatted value, e.g. "4.66 µJy/b"; the trailing unit is set lighter. */
  value: string;
  provenance?: Provenance;
  formula?: string;
  hint?: string;
  tone?: "warn" | "err" | null;
}

/** Split "4.66 µJy/b" into number and unit; values like "2.23″ × 1.99″" stay whole. */
function splitValue(v: string): [string, string] {
  const m = v.match(/^([−-]?[\d.,]+)\s+(\S.*)$/);
  return m ? [m[1], m[2]] : [v, ""];
}

function Value({ value }: { value: string }) {
  const [num, unit] = splitValue(value);
  return (
    <>
      {num}
      {unit && <small>{unit}</small>}
    </>
  );
}

/** The plan simulates no thermal noise, so it has no sensitivity. */
const isNoiseless = (estimate: EstimateResponse | null) => estimate?.kpis.continuum_rms_jy.value === 0;
const NOISELESS_HINT = "No thermal noise in this plan, so no sensitivity: set a noise level in Noise & engine";

function resultItems(estimate: EstimateResponse | null, siteLabel?: string): ResultItem[] {
  const k = estimate?.kpis;
  const noiseless = isNoiseless(estimate);
  const track = estimate?.track;
  const transitTone = !track ? null : track.transit_deg <= 0 ? "err" : track.fraction_below_limit > 0 ? "warn" : null;
  const at = siteLabel ? ` at ${siteLabel}` : "";
  return [
    {
      id: "cont",
      label: "Continuum rms",
      value: fmtRms(k?.continuum_rms_jy.value),
      provenance: noiseless ? undefined : k?.continuum_rms_jy.provenance,
      formula: noiseless ? undefined : k?.continuum_rms_jy.formula,
      hint: noiseless ? NOISELESS_HINT : "Weighted continuum image rms over the full band (pass weighting included)",
    },
    {
      id: "chan",
      label: "Channel rms",
      value: fmtRms(k?.channel_rms_jy.value),
      provenance: noiseless ? undefined : k?.channel_rms_jy.provenance,
      formula: noiseless ? undefined : k?.channel_rms_jy.formula,
      hint: noiseless
        ? NOISELESS_HINT
        : estimate
        ? `Per-channel image rms (Δν = ${Number(((estimate.grid.output_channel_width_mhz ?? estimate.grid.channel_width_mhz) * 1000).toPrecision(4))} kHz)`
        : "Per-channel image rms",
    },
    {
      id: "tb",
      label: (
        <span>
          ΔT<sub>b</sub>
        </span>
      ),
      value: noiseless ? "—" : fmtKelvin(k?.brightness_temp_k.value),
      provenance: noiseless ? undefined : k?.brightness_temp_k.provenance,
      formula: noiseless ? undefined : k?.brightness_temp_k.formula,
      hint: noiseless
        ? NOISELESS_HINT
        : "Brightness-temperature rms of the image noise: ΔT_b = σ λ² / (2 k_B Ω_beam), Ω_beam = 1.133 θ_maj θ_min",
    },
    {
      id: "psf",
      label: k ? `PSF · PA ${k.psf_pa_deg.value.toFixed(0)}°` : "PSF",
      value: k ? `${fmtAngleArcsec(k.psf_maj_arcsec.value)} × ${fmtAngleArcsec(k.psf_min_arcsec.value)}` : "—",
      provenance: k?.psf_maj_arcsec.provenance,
      formula: k?.psf_maj_arcsec.formula,
      hint: `Synthesised beam FWHM of pass “${estimate?.active_tag ?? "—"}”`,
    },
    {
      id: "pb",
      label: "PB FWHM",
      value: k ? fmtDeg(k.pb_fwhm_deg.value) : "—",
      provenance: k?.pb_fwhm_deg.provenance,
      formula: k?.pb_fwhm_deg.formula,
      hint: "Primary-beam full width at half maximum at the band centre",
    },
    {
      id: "las",
      label: "Largest scale",
      value: k ? fmtAngleArcsec(k.las_arcsec.value) : "—",
      provenance: k?.las_arcsec.provenance,
      formula: k?.las_arcsec.formula,
      hint: "Largest angular scale recoverable from the shortest baseline",
    },
    {
      id: "transit",
      label: "Transit el.",
      value: track ? `${track.transit_deg.toFixed(1)}°` : "—",
      provenance: track ? "estimate" : undefined,
      formula: "sin(el_max) = sin φ sin δ + cos φ cos δ (site latitude φ, target declination δ)",
      tone: transitTone,
      hint: track
        ? track.transit_deg <= 0
          ? `Target never rises above the horizon${at || " at this site"}`
          : track.fraction_below_limit > 0
            ? `${(track.fraction_below_limit * 100).toFixed(0)}% of the track is below the ${track.min_el_deg}° elevation limit${at}; the estimates exclude it${track.on_source_time_s != null ? ` (on source ${fmtDuration(track.on_source_time_s)})` : ""}`
            : `Whole track above the ${track.min_el_deg}° elevation limit${at}`
        : "Maximum elevation at transit",
    },
    {
      id: "ms",
      label: "MS size",
      value: k ? fmtBytes(k.ms_size_bytes.value) : "—",
      provenance: k?.ms_size_bytes.provenance,
      formula: k?.ms_size_bytes.formula,
      hint: "Estimated Measurement Set size of the full SKASim run",
    },
  ];
}

function tooltip(it: ResultItem): string | undefined {
  return [it.hint, it.formula ? `Formula: ${it.formula}` : null].filter(Boolean).join("\n") || undefined;
}

/* ------------------------------------------------------------------ */
/* Checks                                                              */
/* ------------------------------------------------------------------ */

type CheckFilter = "all" | "error" | "warning" | "info";

/** Errors first; checks of the same severity keep the order of the server. */
const SEV_ORDER = { error: 0, warning: 1, info: 2 } as const;

const SEV_ICON = { error: "error", warning: "alert", info: "info" } as const;

/** "[cont] message" → ["cont", "message"]. */
function splitPassTag(message: string): [string | null, string] {
  const m = message.match(/^\[([^\]]+)\]\s*(.*)$/s);
  return m ? [m[1], m[2]] : [null, message];
}

export function checkCounts(checks: DiagnosticCheck[]) {
  return {
    error: checks.filter((c) => c.severity === "error").length,
    warning: checks.filter((c) => c.severity === "warning").length,
    info: checks.filter((c) => c.severity === "info").length,
  };
}

interface ChecksListProps {
  /** null: the plan has not been checked (see `missing`). */
  checks: DiagnosticCheck[] | null;
  /** Why there are no checks: still computing, or the reason the estimate failed. */
  missing: string;
  onFocusField: (field: string | null) => void;
  /** Extra classes for the list container (e.g. a max-height in the popover). */
  className?: string;
}

/** Severity filter + check rows. Clicking a row with a field jumps to that setting. */
export function ChecksList({ checks, missing, onFocusField, className }: ChecksListProps) {
  const [filter, setFilter] = useState<CheckFilter>("all");
  if (!checks) return <div className="checks-empty">{missing}</div>;
  const n = checkCounts(checks);
  const shown = checks
    .filter((c) => filter === "all" || c.severity === filter)
    .sort((a, b) => SEV_ORDER[a.severity] - SEV_ORDER[b.severity]);
  const labels: Record<CheckFilter, string> = { all: "All", error: "Errors", warning: "Warnings", info: "Info" };
  return (
    <div className={`checks${className ? ` ${className}` : ""}`}>
      <div className="seg seg-full checks-filter" role="tablist" aria-label="Filter checks by severity">
        {(["all", "error", "warning", "info"] as const).map((f) => (
          <button
            key={f}
            role="tab"
            aria-selected={filter === f}
            className={`${filter === f ? "active" : ""} ${f !== "all" && n[f] > 0 ? `has-${f}` : ""}`}
            onClick={() => setFilter(f)}
          >
            {labels[f]} <span className="seg-count">{f === "all" ? checks.length : n[f]}</span>
          </button>
        ))}
      </div>
      {shown.length === 0 ? (
        <div className="checks-empty">
          {checks.length === 0 ? (
            <>
              <Icon name="check" size={14} /> No issues with this plan.
            </>
          ) : (
            "No checks match this filter."
          )}
        </div>
      ) : (
        <ul className="checks-list">
          {shown.map((c, i) => {
            const [tag, msg] = splitPassTag(c.message);
            return (
              <li key={i}>
                <button
                  className={`check-row sev-${c.severity} ${c.field ? "has-field" : ""}`}
                  onClick={() => onFocusField(c.field)}
                  title={c.field ? `Go to the setting (${c.field})` : undefined}
                >
                  <span className="check-ic">
                    <Icon name={SEV_ICON[c.severity]} size={15} />
                  </span>
                  <span className="check-body">
                    <span className="check-src">
                      {c.source}
                      {tag && <span className="pass-tag">{tag}</span>}
                    </span>
                    <span className="check-msg">{msg}</span>
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Plan summary (what the results are for)                             */
/* ------------------------------------------------------------------ */

/** The setup the results belong to: telescope, active stations and the observation. */
export interface PlanInfo {
  telescope: TelescopeInfo | null;
  /** Stations left after flags and band exclusions (null: unknown). */
  activeStations: number | null;
  observation: SimConfigPayload["observation"];
  /** Correlator dump time (s) from the plan, used until the estimate reports one. */
  dumpTimeS?: number;
}

function stationWord(t: TelescopeInfo): string {
  return t.instrument === "LOW" || observatoryOf(t) === "LOFAR" ? "stations" : "dishes";
}

function fmtMHz(mhz: number): string {
  return mhz >= 1000 ? `${Number((mhz / 1000).toPrecision(4))} GHz` : `${Number(mhz.toPrecision(4))} MHz`;
}

interface PlanRow {
  id: string;
  label: string;
  value: string;
  title?: string;
}

function planRows(plan: PlanInfo, estimate: EstimateResponse | null, pass: ImagingPassConfig | undefined): PlanRow[] {
  const obs = plan.observation;
  const g = estimate?.grid;
  const freq = g ? g.mean_freq_mhz : obs.frequency_mhz;
  const bw = g ? g.bandwidth_mhz : obs.bandwidth_mhz;
  const nch = g ? g.n_channels : obs.n_channels;
  const dump = estimate?.sampling.dump_time_s ?? plan.dumpTimeS ?? DEFAULT_DUMP_S;
  const rows: PlanRow[] = [
    {
      id: "freq",
      label: "Frequency",
      value: [fmtFreq(freq), bw ? fmtMHz(bw) : null, nch ? `${nch.toLocaleString()} ch` : null].filter(Boolean).join(" · "),
      title: g ? `Band ${fmtFreq(g.band_edges_mhz[0])} – ${fmtFreq(g.band_edges_mhz[1])}` : undefined,
    },
    {
      id: "time",
      label: "Time",
      value: `${fmtDuration(obs.observation_time_s)} · τ ${dump} s`,
      title: "Observation length · correlator dump time",
    },
  ];
  if (estimate) {
    rows.push({
      id: "target",
      label: "Target",
      value: `${fmtRaDecShort(estimate.center_ra_deg, estimate.center_dec_deg)} · ↑${estimate.track.transit_deg.toFixed(0)}°`,
      title: `Phase centre · transit elevation ${estimate.track.transit_deg.toFixed(1)}°`,
    });
    rows.push({
      id: "image",
      label: "Image",
      value: `${fmtDeg(estimate.geometry.effective_fov_deg)} · ${estimate.geometry.effective_pixels} px · ${fmtAngleArcsec(estimate.geometry.effective_cell_size_arcsec)}`,
      title: `Active pass ${estimate.active_tag}: field of view · pixels · cell (${estimate.spectral_mode}${pass ? `, ${weightingLabel(pass)}` : ""})`,
    });
  }
  return rows;
}

function PlanCard({ plan, estimate, pass }: { plan: PlanInfo; estimate: EstimateResponse | null; pass: ImagingPassConfig | undefined }) {
  const t = plan.telescope;
  const rows = planRows(plan, estimate, pass);
  const total = t?.e.length ?? t?.n_stations ?? 0;
  const active = plan.activeStations ?? total;
  return (
    <section className="rail-plan" aria-label="Plan">
      {t && (
        <div className="plan-tel">
          <span className="plan-tel-icon" aria-hidden>
            <Icon name="dish" size={17} />
          </span>
          <div className="plan-tel-text">
            <div className="plan-tel-name">
              {telescopeTitle(t)}
              <span className="plan-tel-site" title={`Site latitude ${t.lat_deg.toFixed(2)}°, longitude ${t.lon_deg.toFixed(2)}°`}>
                {t.lat_deg >= 0 ? "+" : "−"}
                {Math.abs(t.lat_deg).toFixed(1)}°
              </span>
            </div>
            <div className="plan-tel-sub">
              <span className={active < total ? "plan-flagged" : ""} title={active < total ? `${total - active} flagged or without this band's receiver` : undefined}>
                {active < total ? `${active}/${total}` : total} {stationWord(t)}
              </span>
              {" · "}
              {t.station_diameters_m.every((d) => d === t.station_diameters_m[0]) ? "Ø " : ""}{stationSizes(t)}
              {" · "}B<sub>max</sub> {fmtLength(t.bmax_m)}
            </div>
          </div>
        </div>
      )}
      <dl className="plan-rows">
        {rows.map((r) => (
          <div key={r.id} className="plan-row" title={r.title}>
            <dt>{r.label}</dt>
            <dd>{r.value}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Rail                                                                */
/* ------------------------------------------------------------------ */

function weightingLabel(pass: ImagingPassConfig | undefined): string {
  if (!pass) return "";
  if (pass.imager === "oskar-dirty") return "natural (OSKAR dirty)";
  const r = pass.robust ?? 0;
  return `Briggs ${r.toFixed(1)}`;
}

interface DetailRow {
  label: string;
  value: ReactNode;
  provenance?: Provenance;
  formula?: string;
}

function detailGroups(e: EstimateResponse): Array<{ title: string; rows: DetailRow[] }> {
  const k = e.kpis;
  return [
    {
      title: `Resolution (${e.active_tag})`,
      rows: [
        { label: "PSF major × minor", value: `${fmtAngleArcsec(k.psf_maj_arcsec.value)} × ${fmtAngleArcsec(k.psf_min_arcsec.value)}`, provenance: k.psf_maj_arcsec.provenance, formula: k.psf_maj_arcsec.formula },
        { label: "PSF position angle", value: `${k.psf_pa_deg.value.toFixed(1)}°`, provenance: k.psf_pa_deg.provenance },
        { label: "Highest sidelobe", value: k.max_sidelobe.value == null ? "—" : `${(k.max_sidelobe.value * 100).toFixed(1)}%`, provenance: k.max_sidelobe.provenance },
        { label: "Cell / pixels", value: `${fmtAngleArcsec(e.geometry.effective_cell_size_arcsec)} · ${e.geometry.effective_pixels} px`, provenance: "skasim_rule" },
        { label: "Largest angular scale", value: fmtAngleArcsec(k.las_arcsec.value), provenance: k.las_arcsec.provenance, formula: k.las_arcsec.formula },
      ],
    },
    {
      title: "Sensitivity",
      rows: [
        { label: "Natural-weighting rms", value: fmtRms(k.natural_rms_jy.value), provenance: k.natural_rms_jy.provenance, formula: k.natural_rms_jy.formula },
        { label: "Weighting factor", value: `×${k.weighting_factor.value.toFixed(2)}`, provenance: k.weighting_factor.provenance, formula: k.weighting_factor.formula },
        { label: "Continuum rms", value: fmtRms(k.continuum_rms_jy.value), provenance: k.continuum_rms_jy.provenance },
        { label: "Channel rms", value: fmtRms(k.channel_rms_jy.value), provenance: k.channel_rms_jy.provenance },
        { label: "Brightness temp. rms", value: isNoiseless(e) ? "—" : fmtKelvin(k.brightness_temp_k.value), provenance: k.brightness_temp_k.provenance, formula: k.brightness_temp_k.formula },
        ...(e.sefd
          ? [
              {
                label: `Station SEFD (${e.sefd.band})`,
                value:
                  e.sefd.min_jy != null &&
                  e.sefd.max_jy != null &&
                  Math.abs(e.sefd.max_jy - e.sefd.min_jy) > 1
                    ? `${Math.round(e.sefd.min_jy).toLocaleString()}–${Math.round(e.sefd.max_jy).toLocaleString()} Jy`
                    : `${Math.round(e.sefd.median_jy).toLocaleString()} Jy`,
                provenance: e.sefd.provenance,
                formula: [e.sefd.source, e.sefd.note].filter(Boolean).join(" — "),
              },
            ]
          : []),
      ],
    },
    {
      title: "Field, data & sampling",
      rows: [
        { label: "Primary beam FWHM", value: fmtDeg(k.pb_fwhm_deg.value), provenance: k.pb_fwhm_deg.provenance },
        { label: "Active pass FoV", value: fmtDeg(e.geometry.effective_fov_deg), provenance: "skasim_rule" },
        { label: "Transit elevation", value: `${e.track.transit_deg.toFixed(1)}°`, provenance: "estimate" },
        { label: "Shadowed weight", value: `${(k.shadow_fraction.value * 100).toFixed(2)}%`, provenance: "estimate" },
        { label: "OSKAR dumps", value: `${e.sampling.n_timesteps.toLocaleString()} (τ ${e.sampling.dump_time_s ?? DEFAULT_DUMP_S} s)`, provenance: "estimate" },
        ...(e.sampling.n_timesteps_up != null && e.sampling.n_timesteps_up !== e.sampling.n_timesteps
          ? [
              {
                label: `Above ${e.track.min_el_deg}° elevation`,
                value: `${e.sampling.n_timesteps_up.toLocaleString()} dumps · ${fmtDuration(e.sampling.on_source_time_s ?? 0)} on source`,
                provenance: "estimate" as const,
              },
            ]
          : []),
        { label: "MS size", value: fmtBytes(k.ms_size_bytes.value), provenance: "estimate" },
        { label: "Engine sampling", value: `${e.sampling.exact ? "Exact" : "Adaptive"} (${e.sampling.gridding})` },
      ],
    },
  ];
}

interface RailProps {
  estimate: EstimateResponse | null;
  /** Why there is no estimate (shown when `estimate` is null). */
  missing: string;
  passes: ImagingPassConfig[];
  activeTag: string;
  onSelectPass: (tag: string) => void;
  siteLabel?: string;
  plan: PlanInfo;
  showProvText: boolean;
  onFocusField: (field: string | null) => void;
  /** Bumped by the header's checks chip: scroll the checks into view. */
  checksPing: number;
}

export const ResultsRail = memo(function ResultsRail({
  estimate,
  missing,
  passes,
  activeTag,
  onSelectPass,
  siteLabel,
  plan,
  showProvText,
  onFocusField,
  checksPing,
}: RailProps) {
  const checksRef = useRef<HTMLElement>(null);
  const [detailsOpen, setDetailsOpen] = useState(false);

  useLayoutEffect(() => {
    if (checksPing > 0) checksRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [checksPing]);

  const items = resultItems(estimate, siteLabel);
  const hero = items[0];
  const tiles = items.slice(1);
  if (estimate) {
    tiles.push({
      id: "dumps",
      label: `Dumps · τ ${estimate.sampling.dump_time_s ?? DEFAULT_DUMP_S} s`,
      value: estimate.sampling.n_timesteps.toLocaleString(),
      provenance: "estimate",
      hint:
        estimate.sampling.n_timesteps_up != null && estimate.sampling.n_timesteps_up !== estimate.sampling.n_timesteps
          ? `OSKAR correlator dumps in the full SKASim run; ${estimate.sampling.n_timesteps_up.toLocaleString()} are above the ${estimate.track.min_el_deg}° elevation limit and used by the estimates`
          : "OSKAR correlator dumps in the full SKASim run",
    });
  }
  const k = estimate?.kpis;
  const pass = passes.find((p) => p.tag === activeTag);

  return (
    <aside className="results-rail" aria-label="Results">
      <div className="rail-head">
        <h2>Results</h2>
        {passes.length > 1 ? (
          <div className="seg seg-sm" role="tablist" aria-label="Imaging pass">
            {passes.map((p) => (
              <button
                key={p.tag}
                role="tab"
                aria-selected={p.tag === activeTag}
                className={p.tag === activeTag ? "active" : ""}
                onClick={() => onSelectPass(p.tag)}
              >
                {p.tag}
              </button>
            ))}
          </div>
        ) : (
          <span className="rail-pass">
            pass <span className="pass-tag">{activeTag}</span>
          </span>
        )}
      </div>

      <PlanCard plan={plan} estimate={estimate} pass={pass} />

      <div className="rail-hero" title={tooltip(hero)}>
        <div className="rail-hero-label">
          {hero.provenance && <ProvenanceBadge provenance={hero.provenance} formula={hero.formula} showText={showProvText} />}
          Continuum rms{pass ? ` · ${weightingLabel(pass)}` : ""}
        </div>
        <div className="rail-hero-value">
          <Value value={hero.value} />
        </div>
        {isNoiseless(estimate) ? (
          <div className="rail-hero-sub">
            No thermal noise in this plan.
            <button type="button" className="link-btn" onClick={() => onFocusField("noise_injection")}>
              Set a noise level…
            </button>
          </div>
        ) : k && k.natural_rms_jy.value != null && (
          <div className="rail-hero-sub">
            natural {fmtRms(k.natural_rms_jy.value)} × weighting {k.weighting_factor.value.toFixed(2)}
          </div>
        )}
      </div>

      <div className="rail-tiles">
        {tiles.map((t) => (
          <div key={t.id} className={`rail-tile ${t.tone ? `tone-${t.tone}` : ""}`} title={tooltip(t)}>
            <div className="rail-tile-label">
              {t.provenance && <ProvenanceBadge provenance={t.provenance} formula={t.formula} showText={showProvText} />}
              {t.label}
            </div>
            <div className="rail-tile-value">
              <Value value={t.value} />
            </div>
          </div>
        ))}
      </div>

      <section className="rail-section" ref={checksRef}>
        <h3>Checks</h3>
        <ChecksList checks={estimate?.checks ?? null} missing={missing} onFocusField={onFocusField} />
      </section>

      {estimate && (
        <section className="rail-section">
          <button className="rail-disclosure" aria-expanded={detailsOpen} onClick={() => setDetailsOpen((o) => !o)}>
            <Icon name="chev" size={14} className={detailsOpen ? "" : "rot-90"} />
            All details
          </button>
          {detailsOpen &&
            detailGroups(estimate).map((g) => (
              <div key={g.title} className="rail-kv">
                <h4>{g.title}</h4>
                {g.rows.map((r) => (
                  <div key={r.label} className="kv-row">
                    <span>{r.label}</span>
                    <span className="kv-val">
                      {r.value}
                      {r.provenance && <ProvenanceBadge provenance={r.provenance} formula={r.formula} showText={showProvText} />}
                    </span>
                  </div>
                ))}
                {g.title === "Sensitivity" && estimate.sefd?.citations && estimate.sefd.citations.length > 0 && (
                  <details className="sefd-provenance-details">
                    <summary>SEFD provenance &amp; citations</summary>
                    {estimate.sefd.assumptions && <p>{estimate.sefd.assumptions}</p>}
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
                  </details>
                )}
              </div>
            ))}
        </section>
      )}
    </aside>
  );
});

/* ------------------------------------------------------------------ */
/* Band                                                                */
/* ------------------------------------------------------------------ */

interface BandProps {
  estimate: EstimateResponse | null;
  siteLabel?: string;
  plan: PlanInfo;
  showProvText: boolean;
  /** Open the results rail (the "+N" overflow button). */
  onShowAll: () => void;
}

/** One-line results band; items that do not fit collapse into a "+N" button. */
export const ResultsBand = memo(function ResultsBand({ estimate, siteLabel, plan, showProvText, onShowAll }: BandProps) {
  const items = resultItems(estimate, siteLabel);
  const rowRef = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(items.length);

  // Count the items that fit; when some do not, keep room for the "+N" button (absolutely
  // positioned over the row's right end, so it never changes the row width it is measured against).
  useLayoutEffect(() => {
    const row = rowRef.current;
    if (!row) return;
    const measure = () => {
      const cells = Array.from(row.querySelectorAll<HTMLElement>(".band-item"));
      const right = (c: HTMLElement) => c.offsetLeft + c.offsetWidth;
      const w = row.clientWidth;
      const last = cells[cells.length - 1];
      if (!last || right(last) <= w) {
        setVisible(cells.length);
        return;
      }
      const n = cells.filter((c) => right(c) <= w - 52).length;
      setVisible(Math.max(1, n));
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(row);
    return () => ro.disconnect();
  }, [estimate, showProvText]);

  const hidden = items.length - visible;
  return (
    <div className="results-band" role="region" aria-label="Key results">
      {plan.telescope && (
        <button
          type="button"
          className="band-plan"
          onClick={onShowAll}
          title={`${telescopeTitle(plan.telescope)} · ${planRows(plan, estimate, undefined)
            .map((r) => `${r.label}: ${r.value}`)
            .join(" · ")}\nShow the plan and all results in the side column`}
        >
          <Icon name="dish" size={16} />
          <span className="band-plan-text">
            <span className="band-plan-name">{telescopeTitle(plan.telescope)}</span>
            <span className="band-plan-sub">
              {fmtFreq(estimate?.grid.mean_freq_mhz ?? plan.observation.frequency_mhz)} ·{" "}
              {fmtDuration(plan.observation.observation_time_s)}
            </span>
          </span>
        </button>
      )}
      <div className="band-row" ref={rowRef}>
        {items.map((it, i) => (
          <div
            key={it.id}
            className={`band-item ${i === 0 ? "band-hero" : ""} ${it.tone ? `tone-${it.tone}` : ""}`}
            style={i >= visible ? { visibility: "hidden" } : undefined}
            aria-hidden={i >= visible || undefined}
            title={tooltip(it)}
          >
            <span className="band-label">
              {it.provenance && <ProvenanceBadge provenance={it.provenance} formula={it.formula} showText={showProvText} />}
              {it.label}
            </span>
            <span className="band-value">
              <Value value={it.value} />
            </span>
          </div>
        ))}
      </div>
      {hidden > 0 && (
        <button className="band-more" onClick={onShowAll} title="Show all results in the side column">
          +{hidden}
        </button>
      )}
    </div>
  );
});
