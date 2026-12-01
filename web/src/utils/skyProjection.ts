const RAD = Math.PI / 180;

export function lmToRadec(lDeg: number, mDeg: number, centerRa: number, centerDec: number) {
  const l = lDeg * RAD;
  const m = mDeg * RAD;
  const radiusSquared = l * l + m * m;
  if (radiusSquared > 1) return null;
  const n = Math.sqrt(1 - radiusSquared);
  const dec0 = centerDec * RAD;
  const ra = centerRa + Math.atan2(l, n * Math.cos(dec0) - m * Math.sin(dec0)) / RAD;
  const sinDec = m * Math.cos(dec0) + n * Math.sin(dec0);
  return [(ra % 360 + 360) % 360, Math.asin(Math.max(-1, Math.min(1, sinDec))) / RAD] as const;
}

export function sinRadiusDeg(thetaDeg: number): number {
  return Math.sin(thetaDeg * RAD) / RAD;
}

export function skySeparationDeg(ra1: number, dec1: number, ra2: number, dec2: number): number {
  const a = Math.sin((dec2 - dec1) * RAD / 2) ** 2 +
    Math.cos(dec1 * RAD) * Math.cos(dec2 * RAD) * Math.sin((ra2 - ra1) * RAD / 2) ** 2;
  return 2 * Math.asin(Math.sqrt(Math.max(0, Math.min(1, a)))) / RAD;
}
