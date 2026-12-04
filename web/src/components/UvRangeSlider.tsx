import { useEffect, useMemo, useRef, useState } from "react";
import { fmtLambda, fmtLength } from "../utils/format";

/** Log-scale track resolution (positions 0..STEPS). */
const STEPS = 1000;
/** Minimum thumb separation in track steps. */
const MIN_GAP = 12;
/** Commit drags after this pause (ms); pointer release commits at once. */
const COMMIT_DEBOUNCE_MS = 350;

interface Props {
  /** Natural uv range of the array in wavelengths (track ends). */
  lo: number;
  hi: number;
  /** Current cut in wavelengths; null = no cut on that side. */
  min: number | null;
  max: number | null;
  /** Observing wavelength (m) for the physical-baseline readout. */
  lambdaM: number;
  disabledReason?: string | null;
  onPreview?: (min: number | null, max: number | null) => void;
  onCommit: (min: number | null, max: number | null) => void;
  /** Narrow layout (setup panel): no "uv range" label, physical lengths in the tooltip. */
  compact?: boolean;
}

const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

/** Dual-thumb logarithmic uv-range slider (left = -minuv-l, right = -maxuv-l).
 *
 * A thumb parked at its track end means "no cut" on that side. Dragging updates a
 * local draft (smooth, no requests) and commits after a short pause or on release. */
export function UvRangeSlider({ lo, hi, min, max, lambdaM, disabledReason = null, onPreview, onCommit, compact = false }: Props) {
  const valid = lo > 0 && hi > lo && Number.isFinite(lo) && Number.isFinite(hi);
  const llo = Math.log10(valid ? lo : 1);
  const lhi = Math.log10(valid ? hi : 10);
  const toPos = (v: number) => Math.round(((Math.log10(v) - llo) / (lhi - llo)) * STEPS);
  const toVal = (p: number) => 10 ** (llo + (p / STEPS) * (lhi - llo));

  const propA = min == null ? 0 : clamp(toPos(min), 1, STEPS - MIN_GAP);
  const propB = max == null ? STEPS : clamp(toPos(max), MIN_GAP, STEPS - 1);
  const [draft, setDraft] = useState<{ a: number; b: number } | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const a = draft?.a ?? propA;
  const b = draft?.b ?? propB;

  // Drop the draft once the committed props catch up (or change externally).
  useEffect(() => {
    setDraft(null);
  }, [min, max, lo, hi]);
  useEffect(() => () => window.clearTimeout(timer.current), []);

  const valuesOf = (pa: number, pb: number) => ({
    min: pa <= 0 ? null : Number(toVal(pa).toPrecision(4)),
    max: pb >= STEPS ? null : Number(toVal(pb).toPrecision(4)),
  });
  const commit = (pa: number, pb: number) => {
    window.clearTimeout(timer.current);
    const next = valuesOf(pa, pb);
    if (next.min === min && next.max === max) {
      setDraft(null);
      onPreview?.(next.min, next.max);
      return;
    }
    onCommit(next.min, next.max);
  };
  const update = (pa: number, pb: number) => {
    setDraft({ a: pa, b: pb });
    const next = valuesOf(pa, pb);
    onPreview?.(next.min, next.max);
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => commit(pa, pb), COMMIT_DEBOUNCE_MS);
  };
  const commitNow = () => {
    if (draft) commit(draft.a, draft.b);
  };

  // While dragging show the thumb values; otherwise the committed flags exactly.
  const shown = draft ? valuesOf(a, b) : { min, max };
  const cutActive = min != null || max != null;
  const disabled = !valid || !!disabledReason;

  // Decade ticks along the track.
  const ticks = useMemo(() => {
    if (!valid) return [];
    const out: Array<{ pct: number; label: string }> = [];
    for (let p = Math.ceil(llo); p <= Math.floor(lhi); p++) {
      out.push({ pct: ((p - llo) / (lhi - llo)) * 100, label: fmtLambda(10 ** p).replace(" ", "") });
    }
    return out.length > 6 ? out.filter((_, i) => i % 2 === 0) : out;
  }, [valid, llo, lhi]);

  const minLam = shown.min ?? lo;
  const maxLam = shown.max ?? hi;
  const physText = !valid || !(lambdaM > 0)
    ? null
    : shown.min == null && shown.max == null
      ? `${fmtLength(minLam * lambdaM)} – ${fmtLength(maxLam * lambdaM)}`
      : shown.max == null
        ? `≥ ${fmtLength(minLam * lambdaM)}`
        : shown.min == null
          ? `≤ ${fmtLength(maxLam * lambdaM)}`
          : `${fmtLength(minLam * lambdaM)} – ${fmtLength(maxLam * lambdaM)}`;
  const title = disabledReason ??
    (compact && physText ? `Baselines ${physText} at the band centre.\n` : "") +
    "Drag the left thumb to drop short baselines (-minuv-l) and the right thumb to drop long ones (-maxuv-l). " +
    "A thumb at its end means no cut. Updates the PSF, uv weights, thermal rms and LAS.";

  return (
    <div className={`uv-range ${compact ? "compact" : ""} ${disabled ? "is-disabled" : ""} ${cutActive ? "is-cut" : ""}`} title={title}>
      <div className="uv-range-head">
        {!compact && <span className="uv-range-label">uv range</span>}
        <span className="uv-range-values">
          {shown.min == null && shown.max == null ? (
            <b className="uncut">all baselines</b>
          ) : shown.max == null ? (
            <b>≥ {fmtLambda(shown.min)}</b>
          ) : shown.min == null ? (
            <b>≤ {fmtLambda(shown.max)}</b>
          ) : (
            <>
              <b>{fmtLambda(shown.min)}</b>
              <span className="uv-range-dash">–</span>
              <b>{fmtLambda(shown.max)}</b>
            </>
          )}
          {physText && !compact && (
            <span className="uv-range-phys" title="Equivalent physical baseline lengths at the band centre">
              {physText}
            </span>
          )}
        </span>
        {cutActive && !disabledReason && (
          <button type="button" className="link-btn" onClick={() => onCommit(null, null)} title="Remove -minuv-l / -maxuv-l">
            Reset
          </button>
        )}
      </div>
      <div className="uv-range-track-wrap">
        <div className="uv-range-track">
          <div className="uv-range-fill" style={{ left: `${(a / STEPS) * 100}%`, width: `${((b - a) / STEPS) * 100}%` }} />
        </div>
        <input
          type="range"
          className="uv-range-input"
          min={0}
          max={STEPS}
          step={1}
          value={a}
          disabled={disabled}
          aria-label="Minimum uv distance (-minuv-l)"
          aria-valuetext={shown.min == null ? "no minimum cut" : fmtLambda(shown.min)}
          style={{ zIndex: a > STEPS - 100 ? 4 : 3 }}
          onChange={(e) => update(Math.min(Number(e.target.value), b - MIN_GAP), b)}
          onPointerUp={commitNow}
          onKeyUp={commitNow}
          onBlur={commitNow}
        />
        <input
          type="range"
          className="uv-range-input"
          min={0}
          max={STEPS}
          step={1}
          value={b}
          disabled={disabled}
          aria-label="Maximum uv distance (-maxuv-l)"
          aria-valuetext={shown.max == null ? "no maximum cut" : fmtLambda(shown.max)}
          style={{ zIndex: 3 }}
          onChange={(e) => update(a, Math.max(Number(e.target.value), a + MIN_GAP))}
          onPointerUp={commitNow}
          onKeyUp={commitNow}
          onBlur={commitNow}
        />
      </div>
      <div className="uv-range-ticks" aria-hidden>
        {ticks.map((t) => (
          <span key={t.label} style={{ left: `${t.pct}%` }}>{t.label}</span>
        ))}
      </div>
    </div>
  );
}
