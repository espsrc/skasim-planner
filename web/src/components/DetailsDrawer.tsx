import { memo, useState } from "react";
import type { EstimateResponse } from "../api/client";
import { fmtAngleArcsec, fmtBytes, fmtDeg, fmtJy } from "../utils/format";
import { ProvenanceBadge } from "./ProvenanceBadge";

/** SKASim 0.5 pipeline correlator dump time (s), used when the estimate omits it. */
const DEFAULT_DUMP_S = 8;

interface Props {
  estimate: EstimateResponse | null;
  showProvText: boolean;
  onFocusField: (field: string | null) => void;
}

export const DetailsDrawer = memo(function DetailsDrawer({ estimate, showProvText, onFocusField }: Props) {
  const [filter, setFilter] = useState<"all" | "error" | "warning" | "info">("all");

  if (!estimate) {
    return (
      <aside className="details-drawer">
        <div className="kv-group">
          <h4>Details &amp; checks</h4>
          <p style={{ color: "var(--ink-muted)", margin: 0 }}>Computing observation estimate…</p>
        </div>
      </aside>
    );
  }

  const k = estimate.kpis;
  const checks = estimate.checks.filter((c) => filter === "all" || c.severity === filter);

  return (
    <aside className="details-drawer">
      <div className="kv-group">
        <h4>Resolution ({estimate.active_tag})</h4>
        <div className="kv-row">
          <span>PSF major × minor</span>
          <span className="kv-val">
            {fmtAngleArcsec(k.psf_maj_arcsec.value)} × {fmtAngleArcsec(k.psf_min_arcsec.value)}
            <ProvenanceBadge
              provenance={k.psf_maj_arcsec.provenance}
              formula={k.psf_maj_arcsec.formula}
              showText={showProvText}
            />
          </span>
        </div>
        <div className="kv-row">
          <span>PSF position angle</span>
          <span className="kv-val">
            {k.psf_pa_deg.value.toFixed(1)}°
            <ProvenanceBadge provenance={k.psf_pa_deg.provenance} showText={showProvText} />
          </span>
        </div>
        <div className="kv-row">
          <span>Highest sidelobe</span>
          <span className="kv-val">
            {k.max_sidelobe.value == null ? "—" : `${(k.max_sidelobe.value * 100).toFixed(1)}%`}
            <ProvenanceBadge provenance={k.max_sidelobe.provenance} showText={showProvText} />
          </span>
        </div>
        <div className="kv-row">
          <span>Cell / pixels</span>
          <span className="kv-val">
            {fmtAngleArcsec(estimate.geometry.effective_cell_size_arcsec)} ·{" "}
            {estimate.geometry.effective_pixels} px
            <ProvenanceBadge provenance="skasim_rule" showText={showProvText} />
          </span>
        </div>
        <div className="kv-row">
          <span>Largest angular scale</span>
          <span className="kv-val">
            {fmtAngleArcsec(k.las_arcsec.value)}
            <ProvenanceBadge
              provenance={k.las_arcsec.provenance}
              formula={k.las_arcsec.formula}
              showText={showProvText}
            />
          </span>
        </div>
      </div>

      <div className="kv-group">
        <h4>Sensitivity</h4>
        <div className="kv-row">
          <span>Natural-weighting rms</span>
          <span className="kv-val">
            {fmtJy(k.natural_rms_jy.value, "/b")}
            <ProvenanceBadge
              provenance={k.natural_rms_jy.provenance}
              formula={k.natural_rms_jy.formula}
              showText={showProvText}
            />
          </span>
        </div>
        <div className="kv-row">
          <span>Weighting factor</span>
          <span className="kv-val">
            ×{k.weighting_factor.value.toFixed(2)}
            <ProvenanceBadge
              provenance={k.weighting_factor.provenance}
              formula={k.weighting_factor.formula}
              showText={showProvText}
            />
          </span>
        </div>
        <div className="kv-row">
          <span>Continuum rms</span>
          <span className="kv-val">
            {fmtJy(k.continuum_rms_jy.value, "/b")}
            <ProvenanceBadge provenance={k.continuum_rms_jy.provenance} showText={showProvText} />
          </span>
        </div>
        <div className="kv-row">
          <span>Channel rms</span>
          <span className="kv-val">
            {fmtJy(k.channel_rms_jy.value, "/b")}
            <ProvenanceBadge provenance={k.channel_rms_jy.provenance} showText={showProvText} />
          </span>
        </div>
        <div className="kv-row">
          <span>Brightness temp. rms</span>
          <span className="kv-val">
            {k.brightness_temp_k.value == null ? "—" : `${k.brightness_temp_k.value.toPrecision(3)} K`}
            <ProvenanceBadge
              provenance={k.brightness_temp_k.provenance}
              formula={k.brightness_temp_k.formula}
              showText={showProvText}
            />
          </span>
        </div>
      </div>

      <div className="kv-group">
        <h4>Field, data &amp; sampling</h4>
        <div className="kv-row">
          <span>Primary beam FWHM</span>
          <span className="kv-val">
            {fmtDeg(k.pb_fwhm_deg.value)}
            <ProvenanceBadge provenance="skasim_rule" showText={showProvText} />
          </span>
        </div>
        <div className="kv-row">
          <span>Active pass FoV</span>
          <span className="kv-val">
            {fmtDeg(estimate.geometry.effective_fov_deg)}
            <ProvenanceBadge provenance="skasim_rule" showText={showProvText} />
          </span>
        </div>
        <div className="kv-row">
          <span>Transit elevation</span>
          <span className="kv-val">
            {estimate.track.transit_deg.toFixed(1)}°
            <ProvenanceBadge provenance="estimate" showText={showProvText} />
          </span>
        </div>
        <div className="kv-row">
          <span>Shadowed weight</span>
          <span className="kv-val">
            {(k.shadow_fraction.value * 100).toFixed(2)}%
            <ProvenanceBadge provenance="estimate" showText={showProvText} />
          </span>
        </div>
        <div className="kv-row">
          <span>OSKAR dumps / MS size</span>
          <span className="kv-val">
            {estimate.sampling.n_timesteps.toLocaleString()} (τ {estimate.sampling.dump_time_s ?? DEFAULT_DUMP_S} s) · {fmtBytes(k.ms_size_bytes.value)}
            <ProvenanceBadge provenance="estimate" showText={showProvText} />
          </span>
        </div>
        <div className="kv-row">
          <span>Engine sampling</span>
          <span className="kv-val">
            {estimate.sampling.exact ? "Exact" : "Adaptive"} ({estimate.sampling.gridding})
          </span>
        </div>
      </div>

      <div className="kv-group" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
          <h4 style={{ margin: 0 }}>Checks ({estimate.checks.length})</h4>
          <div className="seg">
            {(["all", "error", "warning", "info"] as const).map((f) => (
              <button key={f} className={filter === f ? "active" : ""} onClick={() => setFilter(f)}>
                {f[0].toUpperCase() + f.slice(1)}
              </button>
            ))}
          </div>
        </div>
        {checks.length === 0 ? (
          <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
            No checks match this filter.
          </div>
        ) : (
          checks.map((c, i) => (
            <button
              key={i}
              className={`check-card sev-${c.severity}`}
              onClick={() => onFocusField(c.field)}
            >
              <div className="check-meta">
                <span>{c.source}</span>
                <span>{c.severity[0].toUpperCase() + c.severity.slice(1)}</span>
              </div>
              <div style={{ fontSize: 11.5 }}>{c.message}</div>
            </button>
          ))
        )}
      </div>
    </aside>
  );
});
