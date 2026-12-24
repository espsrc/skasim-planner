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

/** The items by their `tag` (imaging passes), or null when they do not all have one of their own. */
function byTag(list: Json[]): Map<string, Json> | null {
  const out = new Map<string, Json>();
  for (const item of list) {
    const tag = isObject(item) ? item.tag : undefined;
    if (typeof tag !== "string" || out.has(tag)) return null;
    out.set(tag, item);
  }
  return out;
}

function mergeTagged(base: Map<string, Json>, edited: Map<string, Json>, current: Map<string, Json>): Json[] {
  const out: Json[] = [];
  for (const [tag, item] of edited) {
    if (current.has(tag)) out.push(mergeEdits(base.get(tag), item, current.get(tag)));
    else if (!base.has(tag)) out.push(item);
    else if (!sameJson(base.get(tag), item)) {
      throw new Error(`“${tag}” was edited here, but the plan no longer has it. Discard the edits, or rename it here to add it.`);
    }
  }
  for (const [tag, item] of current) if (!edited.has(tag) && !base.has(tag)) out.push(item);
  return out;
}

/** Changes made between `base` and `edited`, applied to `current`. Where both changed the same
 * value the edit wins. Imaging passes are matched by tag. Other lists are merged item by item only while all three have the same length:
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
  if (Array.isArray(base) && Array.isArray(edited) && Array.isArray(current)) {
    const [b, e, c] = [byTag(base), byTag(edited), byTag(current)];
    if (b?.size && e?.size && c?.size) return mergeTagged(b, e, c);
  }
  if (
    Array.isArray(base) && Array.isArray(edited) && Array.isArray(current) &&
    base.length === edited.length && base.length === current.length
  ) {
    return base.map((item, i) => mergeEdits(item, edited[i], current[i]));
  }
  return edited;
}
