/* Labelled on/off switch row (label left, switch right), shared by the sky inspector and the config tab. */

interface SwitchProps {
  on: boolean;
  onChange: () => void;
  label: string;
  hint?: string;
  title?: string;
  disabled?: boolean;
}

export function Switch({ on, onChange, label, hint, title, disabled = false }: SwitchProps) {
  return (
    <label className={`switch-row ${disabled ? "is-disabled" : ""}`} title={title}>
      <span className="switch-label">
        {label}
        {hint && <span className="switch-hint">{hint}</span>}
      </span>
      <input type="checkbox" role="switch" className="switch" checked={on} disabled={disabled} onChange={onChange} />
    </label>
  );
}
