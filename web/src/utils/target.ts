export interface LowTarget {
  raDeg: number;
  /** Declination nearest to the target's that reaches 60° at this site (whole degrees). */
  decDeg: number;
  /** Elevation limit that leaves part of the track, or null when the target hardly rises. */
  minElDeg: number | null;
}

/** What could be changed when a target stays below the elevation limit at a site all day;
 * null when it does come above it. */
export function lowTarget(latDeg: number, [raDeg, dec]: [number, number], minElDeg: number): LowTarget | null {
  const transit = 90 - Math.abs(latDeg - dec);
  if (transit >= minElDeg) return null;
  return {
    raDeg,
    decDeg: Math.round(latDeg + (dec < latDeg ? -30 : 30)),
    minElDeg: transit >= 2 ? Math.floor(transit / 2) : null,
  };
}

/** Text that starts with a number and has only what positions are written with: never sent to a
 * name service. Names such as M31 have the same characters but start with a letter. */
export function looksLikeCoordinates(text: string): boolean {
  return /^[+\-−–]?\s*[\d.][\d\s+\-−–.,:;/hmsdº°'"′″]*$/i.test(text.trim());
}
