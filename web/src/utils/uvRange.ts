/* Track ends of the uv-range slider, shared by the Array & PSF toolbar and the Imaging passes
 * section so both sliders map the same -minuv-l / -maxuv-l values to the same thumb positions. */

import { useMemo, useRef } from "react";
import type { TelescopeInfo, UvResponse } from "../api/client";
import type { UvCut } from "./planner";

const C_M_S = 299792458;

export interface UvRange {
  /** Natural uv range of the active array over the band, in wavelengths (padded). */
  lo: number;
  hi: number;
}

interface Args {
  telescope: TelescopeInfo | null;
  /** Shortest / longest baseline (m) of the active array (flags and band exclusions removed). */
  bminM: number;
  bmaxM: number;
  /** Lowest / highest frequency of the band (MHz). */
  bandLoMhz: number;
  bandHiMhz: number;
  /** Projected uv extrema from /api/uv, when available. */
  uv: UvResponse | null;
  /** Committed cut of the active pass (kept inside the track). */
  cut: UvCut;
}

/** The natural range only ever widens for one active array & band, so thumbs never jump when
 * the backend reports cut-dependent extrema; it resets when the array, band or B_max changes. */
export function useUvRange({ telescope, bminM, bmaxM, bandLoMhz, bandHiMhz, uv, cut }: Args): UvRange | null {
  const memo = useRef<{ key: string; lo: number; hi: number } | null>(null);
  return useMemo(() => {
    const pos = (v: number | null | undefined) => (v != null && Number.isFinite(v) && v > 0 ? v : null);
    const los = [pos(uv?.qmin_lambda), bandLoMhz > 0 ? pos((bminM * bandLoMhz * 1e6) / C_M_S) : null].filter(
      (v): v is number => v != null,
    );
    const his = [
      pos(uv?.qmax_lambda),
      pos(uv?.umax_lambda),
      bandHiMhz > 0 ? pos((bmaxM * bandHiMhz * 1e6) / C_M_S) : null,
    ].filter((v): v is number => v != null);
    if (!los.length || !his.length) return null;
    const key = `${telescope?.key ?? telescope?.name}|${telescope?.telescope_version ?? ""}|${bandLoMhz.toFixed(3)}|${bandHiMhz.toFixed(3)}|${Math.round(bmaxM)}|${Math.round(bminM)}`;
    const prev = memo.current?.key === key ? memo.current : null;
    const lo = Math.min(...los, prev?.lo ?? Infinity);
    const hi = Math.max(...his, prev?.hi ?? 0);
    memo.current = { key, lo, hi };
    // Pad so a thumb at the track end is clearly "no cut"; include any typed cut.
    return {
      lo: Math.min(lo * 0.8, cut.min != null ? cut.min * 0.9 : Infinity),
      hi: Math.max(hi * 1.1, cut.max != null ? cut.max * 1.1 : 0),
    };
  }, [uv, telescope, bminM, bmaxM, bandLoMhz, bandHiMhz, cut.min, cut.max]);
}
