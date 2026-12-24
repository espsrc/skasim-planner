import { useRef, useState, type InputHTMLAttributes, type KeyboardEvent } from "react";

/**
 * Numeric input that never fights the user while typing.
 *
 * While focused it keeps a local string draft: the user can select, delete,
 * clear the field or type intermediate values ("", "0.", "2", "25", "1e-") with
 * NO parsing, clamping, re-rendering from props or server requests. The value
 * is parsed, validated, clamped (and rounded for integers) only when the user
 * commits with Enter or by leaving the field. Escape reverts to the last
 * committed value. Arrow Up/Down nudge the draft by `step` (still uncommitted).
 */
type NativeProps = Omit<
  InputHTMLAttributes<HTMLInputElement>,
  "value" | "defaultValue" | "onChange" | "type" | "min" | "max" | "step"
>;

export interface BufferedNumberInputProps extends NativeProps {
  value: number | null | undefined;
  onCommit: (value: number) => void;
  min?: number;
  max?: number;
  /** Arrow-key nudge size (draft only). */
  step?: number;
  /** Round the committed value to an integer. */
  integer?: boolean;
  /** Display formatting when not editing. Defaults to 10 significant digits. */
  format?: (value: number) => string;
  /** Allow committing an empty field (calls `onClear`). Otherwise empty reverts. */
  allowEmpty?: boolean;
  onClear?: () => void;
  /** Units accepted after the number, lower case, as factors to the unit of the field. */
  units?: Record<string, number>;
}

/** Frequency units for a field in MHz. */
export const MHZ_UNITS = { hz: 1e-6, khz: 1e-3, mhz: 1, ghz: 1e3 };
export const KHZ_UNITS = { hz: 1e-3, khz: 1, mhz: 1e3, ghz: 1e6 };

const UNIT_NAMES: Record<string, string> = { hz: "Hz", khz: "kHz", mhz: "MHz", ghz: "GHz" };

const defaultFormat = (v: number) => String(Number(v.toPrecision(10)));

export function BufferedNumberInput({
  value,
  onCommit,
  min,
  max,
  step,
  integer = false,
  format = integer ? (v: number) => String(Math.round(v)) : defaultFormat,
  allowEmpty = false,
  onClear,
  units,
  onFocus,
  onBlur,
  onKeyDown,
  className,
  ...rest
}: BufferedNumberInputProps) {
  const [draft, setDraft] = useState<string | null>(null);
  const skipBlurCommit = useRef(false);
  const shown = value == null || !Number.isFinite(value) ? "" : format(value);

  const parse = (text: string): number | null | "empty" => {
    const t = text.trim().replace(/\s+/g, "").replace(",", ".");
    if (t === "") return "empty";
    const unit = units && t.match(/^(.*[\d.])([a-z]+)$/i);
    const factor = unit ? units[unit[2].toLowerCase()] : 1;
    const v = Number(unit ? unit[1] : t) * (factor ?? NaN);
    return Number.isFinite(v) ? Number(v.toPrecision(12)) : null;
  };

  const clampValue = (v: number) => {
    let out = integer ? Math.round(v) : v;
    if (min != null) out = Math.max(min, out);
    if (max != null) out = Math.min(max, out);
    return out;
  };

  /** Commit the draft; returns the committed display string (or null on revert). */
  const commit = (): string | null => {
    if (draft == null) return null;
    // Untouched text: nothing to commit (avoids float-format round-trip refetches).
    if (draft === shown) return shown;
    const parsed = parse(draft);
    if (parsed === "empty") {
      if (allowEmpty) {
        if (value != null) onClear?.();
        return "";
      }
      return null;
    }
    if (parsed == null) return null;
    const next = clampValue(parsed);
    if (value == null || Math.abs(next - value) > 1e-12 * Math.max(Math.abs(value), Math.abs(next))) {
      onCommit(next);
    }
    return format(next);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    onKeyDown?.(e);
    if (e.defaultPrevented) return;
    if (e.key === "Enter") {
      e.preventDefault();
      if (draft != null && parse(draft) === null) {
        // Say so instead of silently going back to the old value.
        e.currentTarget.setCustomValidity(
          units ? `Not a number. Units you can add: ${Object.keys(units).map((u) => UNIT_NAMES[u] ?? u).join(", ")}.` : "Not a number.",
        );
        e.currentTarget.reportValidity();
        return;
      }
      const committed = commit();
      setDraft(committed ?? shown);
    } else if (e.key === "Escape") {
      e.preventDefault();
      skipBlurCommit.current = true;
      setDraft(null);
      e.currentTarget.blur();
    } else if ((e.key === "ArrowUp" || e.key === "ArrowDown") && step) {
      e.preventDefault();
      const parsed = parse(draft ?? shown);
      const base = typeof parsed === "number" ? parsed : value ?? 0;
      const dir = e.key === "ArrowUp" ? 1 : -1;
      const factor = e.shiftKey ? 10 : 1;
      setDraft(format(clampValue(base + dir * step * factor)));
    }
  };

  return (
    <input
      {...rest}
      className={className}
      type="text"
      inputMode={integer ? "numeric" : "decimal"}
      autoComplete="off"
      spellCheck={false}
      value={draft ?? shown}
      onFocus={(e) => {
        skipBlurCommit.current = false;
        setDraft(shown);
        onFocus?.(e);
      }}
      onChange={(e) => {
        e.target.setCustomValidity("");
        setDraft(e.target.value);
      }}
      onKeyDown={handleKeyDown}
      onBlur={(e) => {
        e.target.setCustomValidity("");
        if (!skipBlurCommit.current) commit();
        skipBlurCommit.current = false;
        setDraft(null);
        onBlur?.(e);
      }}
    />
  );
}

type NativeTextProps = Omit<InputHTMLAttributes<HTMLInputElement>, "value" | "defaultValue" | "onChange">;

export interface BufferedTextInputProps extends NativeTextProps {
  value: string;
  onCommit: (value: string) => void;
}

/** Text twin of BufferedNumberInput: commits on Enter / blur, Escape reverts.
 * Used for free-form fields (e.g. extra WSClean flags) whose partial values
 * ("-taper-gaussian" without its argument) must not hit the server. */
export function BufferedTextInput({ value, onCommit, onFocus, onBlur, onKeyDown, ...rest }: BufferedTextInputProps) {
  const [draft, setDraft] = useState<string | null>(null);
  const skipBlurCommit = useRef(false);
  const commit = () => {
    if (draft != null && draft !== value) onCommit(draft);
  };
  return (
    <input
      {...rest}
      type="text"
      spellCheck={false}
      value={draft ?? value}
      onFocus={(e) => {
        skipBlurCommit.current = false;
        setDraft(value);
        onFocus?.(e);
      }}
      onChange={(e) => setDraft(e.target.value)}
      onKeyDown={(e) => {
        onKeyDown?.(e);
        if (e.defaultPrevented) return;
        if (e.key === "Enter") {
          e.preventDefault();
          commit();
        } else if (e.key === "Escape") {
          e.preventDefault();
          skipBlurCommit.current = true;
          setDraft(null);
          e.currentTarget.blur();
        }
      }}
      onBlur={(e) => {
        if (!skipBlurCommit.current) commit();
        skipBlurCommit.current = false;
        setDraft(null);
        onBlur?.(e);
      }}
    />
  );
}
