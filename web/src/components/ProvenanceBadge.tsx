import type { Provenance } from "../api/client";

const LABELS: Record<Provenance, string> = {
  skasim_rule: "SKASim",
  estimate: "Est",
  placeholder: "Placeholder",
  full_sim_needed: "Full sim",
};

const TITLES: Record<Provenance, string> = {
  skasim_rule: "SKASim rule (authoritative config/runtime rule)",
  estimate: "Planner analytical/Fourier estimate",
  placeholder: "Placeholder value (awaiting validated SKASim table)",
  full_sim_needed: "Requires a full visibility/CLEAN SKASim run",
};

interface Props {
  provenance: Provenance;
  formula?: string;
  showText?: boolean;
}

export function ProvenanceBadge({ provenance, formula, showText = false }: Props) {
  const title = formula ? `${TITLES[provenance]}\nFormula: ${formula}` : TITLES[provenance];
  if (showText) {
    return (
      <span className={`prov-tag prov-${provenance}`} title={title}>
        {LABELS[provenance]}
      </span>
    );
  }
  return <span className={`prov-dot prov-${provenance}`} title={title} aria-label={title} />;
}
