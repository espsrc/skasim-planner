/**
 * The plan of this browser tab, kept in the browser so that reloading the page does not lose it,
 * and the last plan of any tab, offered on the next visit. The text is a planner session, the
 * same as a saved session file. Nothing is sent anywhere.
 */
const TAB_KEY = "skasim-planner.plan";
const LAST_KEY = "skasim-planner.lastPlan";

export interface SavedPlan {
  /** Server session with the uploaded files, if it still exists when the plan is opened. */
  sessionId: string | null;
  title: string;
  /** ms since the epoch */
  savedAt: number;
  text: string;
}

function read(storage: () => Storage, key: string): SavedPlan | null {
  try {
    const plan = JSON.parse(storage().getItem(key) ?? "null") as Partial<SavedPlan> | null;
    return plan && typeof plan.text === "string"
      ? { sessionId: plan.sessionId ?? null, title: String(plan.title ?? ""), savedAt: Number(plan.savedAt) || 0, text: plan.text }
      : null;
  } catch {
    return null; // storage unavailable (private mode) or not ours
  }
}

/** The plan this tab had before it was reloaded. */
export const reloadedPlan = () => read(() => window.sessionStorage, TAB_KEY);
/** The last plan that was changed, in any tab. */
export const lastPlan = () => read(() => window.localStorage, LAST_KEY);

/** `changed`: the plan is not the default one, so it is worth offering on the next visit. */
export function keepPlan(plan: SavedPlan, changed: boolean): void {
  try {
    const text = JSON.stringify(plan);
    window.sessionStorage.setItem(TAB_KEY, text);
    if (changed) window.localStorage.setItem(LAST_KEY, text);
  } catch {
    // storage unavailable or full: the plan just isn't kept
  }
}

export function forgetReloadedPlan(): void {
  try {
    window.sessionStorage.removeItem(TAB_KEY);
  } catch {
    // nothing was kept
  }
}
