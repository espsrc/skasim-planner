/** Three-way merge for the Config editor: the user's edits on top of the current plan. */

type Json = unknown;

const isObject = (v: Json): v is Record<string, Json> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

/** Same JSON value (the order of keys does not matter). */
export function sameJson(a: Json, b: Json): boolean {
  if (Array.isArray(a) && Array.isArray(b)) {
    return a.length === b.length && a.every((v, i) => sameJson(v, b[i]));
  }
  if (isObject(a) && isObject(b)) {
    const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
    return [...keys].every((k) => k in a && k in b && sameJson(a[k], b[k]));
  }
  return a === b;
}

/** Changes made between `base` and `edited`, applied to `current`. Where both changed the same
 * value the edit wins. Lists are merged item by item only while all three have the same length:
 * otherwise the items cannot be matched, and an edited list is taken whole. */
export function mergeEdits(base: Json, edited: Json, current: Json): Json {
  if (sameJson(base, edited)) return current;
  if (sameJson(base, current)) return edited;
  if (isObject(base) && isObject(edited) && isObject(current)) {
    const out: Record<string, Json> = {};
    for (const key of new Set([...Object.keys(current), ...Object.keys(edited)])) {
      const value = mergeEdits(base[key], edited[key], current[key]);
      if (value !== undefined) out[key] = value;
    }
    return out;
  }
  if (
    Array.isArray(base) && Array.isArray(edited) && Array.isArray(current) &&
    base.length === edited.length && base.length === current.length
  ) {
    return base.map((item, i) => mergeEdits(item, edited[i], current[i]));
  }
  return edited;
}
