/* Concise astronomy unit formatting helpers (tabular-friendly). */

/** `digits` significant digits, never in exponent form ("1000", not "1.00e+3"). */
export function sig(value: number, digits = 3): string {
  const text = value.toPrecision(digits);
  return text.includes("e") ? String(Number(text)) : text;
}

export function fmtJy(val: number | null | undefined, suffix = ""): string {
  if (val == null || !Number.isFinite(val)) return "—";
  const a = Math.abs(val);
  if (a === 0) return `0 Jy${suffix}`;
  if (a < 1e-6) return `${sig(val * 1e9)} nJy${suffix}`;
  if (a < 1e-3) return `${sig(val * 1e6)} µJy${suffix}`;
  if (a < 1) return `${sig(val * 1e3)} mJy${suffix}`;
  return `${sig(val)} Jy${suffix}`;
}

/** Image noise per beam: "—" when unknown, and when the plan has no thermal noise (0 Jy is what
 * SKASim simulates then, but it is not a sensitivity). */
export function fmtRms(jy: number | null | undefined): string {
  return jy ? fmtJy(jy, "/b") : "—";
}

export function fmtAngleArcsec(arcsec: number | null | undefined): string {
  if (arcsec == null || !Number.isFinite(arcsec)) return "—";
  const a = Math.abs(arcsec);
  if (a >= 3600) return `${sig(arcsec / 3600)}°`;
  if (a >= 60) return `${sig(arcsec / 60)}′`;
  return `${sig(arcsec)}″`;
}

export function fmtDeg(deg: number | null | undefined): string {
  if (deg == null || !Number.isFinite(deg)) return "—";
  return fmtAngleArcsec(deg * 3600);
}

/** Brightness temperature: K / mK / µK with 3 significant digits. */
export function fmtKelvin(k: number | null | undefined): string {
  if (k == null || !Number.isFinite(k)) return "—";
  const a = Math.abs(k);
  if (a === 0) return "0 K";
  if (a >= 1) return `${sig(k)} K`;
  if (a >= 1e-3) return `${sig(k * 1e3)} mK`;
  return `${sig(k * 1e6)} µK`;
}

export function fmtBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return "—";
  if (bytes >= 1e12) return `${sig(bytes / 1e12)} TB`;
  if (bytes >= 1e9) return `${sig(bytes / 1e9)} GB`;
  if (bytes >= 1e6) return `${sig(bytes / 1e6)} MB`;
  return `${sig(bytes / 1e3)} KB`;
}

export function fmtDuration(seconds: number): string {
  if (!Number.isFinite(seconds)) return "—";
  if (seconds < 120) return `${Math.round(seconds)} s`;
  if (seconds < 7200) return `${(seconds / 60).toFixed(1)} min`;
  if (seconds < 172800) return `${(seconds / 3600).toFixed(2)} h`;
  return `${(seconds / 86400).toFixed(2)} d (${(seconds / 3600).toFixed(1)} h)`;
}

export function fmtFreq(mhz: number): string {
  if (mhz >= 1000) return `${(mhz / 1000).toFixed(3)} GHz`;
  return `${mhz.toFixed(2)} MHz`;
}

export function fmtRaDec(raDeg: number, decDeg: number): string {
  // Round first, so that seconds never read 60.
  const ds = Math.round((((raDeg % 360) + 360) % 360) / 15 * 36000) % (24 * 36000); // 0.1 s
  const as = Math.round(Math.min(90, Math.abs(decDeg)) * 3600);
  const sign = decDeg < 0 && as > 0 ? "−" : "+";
  const pad = (n: number, w = 2) => String(n).padStart(w, "0");
  return `${pad(Math.floor(ds / 36000))}h${pad(Math.floor(ds / 600) % 60)}m${((ds % 600) / 10).toFixed(1).padStart(4, "0")}s ` +
    `${sign}${pad(Math.floor(as / 3600))}°${pad(Math.floor(as / 60) % 60)}′${pad(as % 60)}″`;
}

export const MODEL_COLORS = [
  "#38bdf8",
  "#f472b6",
  "#4ade80",
  "#fbbf24",
  "#a78bfa",
  "#fb7185",
];

export function modelColor(index: number): string {
  return MODEL_COLORS[((index % MODEL_COLORS.length) + MODEL_COLORS.length) % MODEL_COLORS.length];
}

/** Baseline length in wavelengths: "850 λ", "12.5 kλ", "1.20 Mλ". */
export function fmtLambda(lam: number | null | undefined): string {
  if (lam == null || !Number.isFinite(lam)) return "—";
  const a = Math.abs(lam);
  if (a >= 1e6) return `${Number((lam / 1e6).toPrecision(3))} Mλ`;
  if (a >= 1e3) return `${Number((lam / 1e3).toPrecision(3))} kλ`;
  return `${Number(lam.toPrecision(3))} λ`;
}

/** Physical length: "320 m", "5.2 km", "85 km". */
export function fmtLength(m: number | null | undefined): string {
  if (m == null || !Number.isFinite(m)) return "—";
  const a = Math.abs(m);
  if (a >= 1000) return `${Number((m / 1000).toPrecision(a >= 1e4 ? 3 : 2))} km`;
  return `${Number(m.toPrecision(a >= 100 ? 3 : 2))} m`;
}

/** Compact sexagesimal position for summaries: "10h00m −30d00m". */
export function fmtRaDecShort(raDeg: number, decDeg: number): string {
  const totalMin = Math.round(((((raDeg % 360) + 360) % 360) / 15) * 60) % (24 * 60);
  const decMin = Math.round(Math.abs(decDeg) * 60);
  const pad = (n: number) => String(n).padStart(2, "0");
  const sign = decDeg < 0 ? "−" : "+";
  return `${pad(Math.floor(totalMin / 60))}h${pad(totalMin % 60)}m ${sign}${pad(Math.floor(decMin / 60))}d${pad(decMin % 60)}m`;
}

/** SKASim-compatible sexagesimal position: "10h00m00.00s -30d00m00.00s". */
export function fmtSkasimCenter(raDeg: number, decDeg: number): string {
  const raCs = Math.round(((((raDeg % 360) + 360) % 360) / 15) * 360000) % (24 * 360000);
  const h = Math.floor(raCs / 360000);
  const remRa = raCs % 360000;
  const m = Math.floor(remRa / 6000);
  const s = (remRa % 6000) / 100;

  const decCs = Math.round(Math.min(90, Math.abs(decDeg)) * 360000);
  const d = Math.floor(decCs / 360000);
  const remDec = decCs % 360000;
  const dm = Math.floor(remDec / 6000);
  const ds = (remDec % 6000) / 100;

  const pad = (n: number) => String(n).padStart(2, "0");
  const sign = decDeg < 0 ? "-" : "+";
  return `${pad(h)}h${pad(m)}m${s.toFixed(2).padStart(5, "0")}s ${sign}${pad(d)}d${pad(dm)}m${ds.toFixed(2).padStart(5, "0")}s`;
}
