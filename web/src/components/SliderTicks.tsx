import type { ReactNode } from "react";

type Tick = { pct: number; label?: string };

export function SliderTicks({ ticks }: { ticks: Tick[] }) {
  return (
    <span className="slider-scale" aria-hidden>
      {ticks.map(({ pct, label }) => (
        <span key={pct} style={{ left: `${pct}%` }}>{label}</span>
      ))}
    </span>
  );
}

const ROBUST_TICKS = Array.from({ length: 9 }, (_, i) => ({
  pct: i * 12.5,
  label: i % 2 === 0 ? String(i / 2 - 2) : undefined,
}));

export function RobustSliderScale({ children }: { children: ReactNode }) {
  return (
    <span className="robust-slider">
      {children}
      <SliderTicks ticks={ROBUST_TICKS} />
    </span>
  );
}
