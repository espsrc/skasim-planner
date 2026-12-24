/**
 * One browser tab per server session. A session holds the sky models of one plan: two tabs in the
 * same session would switch off, move and delete each other's models. The browser keeps a lock on
 * the session's name until the tab is closed or reloaded.
 */
let held: { id: string; mine: Promise<boolean>; release: () => void } | null = null;

/** Hold the session for this tab, and let go of the one it had. Resolves to false when another
 * tab has it. */
export function holdSession(id: string): Promise<boolean> {
  if (held?.id === id) return held.mine;
  if (!navigator.locks) return Promise.resolve(true); // a server reached over plain http
  const previous = held;
  let release = () => {};
  const mine = new Promise<boolean>((resolve) => {
    navigator.locks
      .request(`skasim-planner.session.${id}`, { ifAvailable: true }, (lock) => {
        resolve(lock != null);
        return lock ? new Promise<void>((done) => (release = done)) : undefined;
      })
      .catch(() => resolve(true));
  });
  const entry = { id, mine, release: () => release() };
  held = entry;
  return mine.then((ok) => {
    if (ok) previous?.release();
    else if (held === entry) held = previous;
    return ok;
  });
}

/** The session of a kept plan, if no other tab is using it. Reloading a page can take a moment to
 * free its lock. */
export async function takeSession(id: string | null): Promise<string | null> {
  if (!id) return null;
  if (!navigator.locks) {
    // Without locks, only a reload is certain to be the same tab.
    const [entry] = performance.getEntriesByType("navigation") as PerformanceNavigationTiming[];
    return entry?.type === "reload" ? id : null;
  }
  for (let i = 0; i < 5; i++) {
    if (await holdSession(id)) return id;
    await new Promise((resolve) => setTimeout(resolve, 150));
  }
  return null;
}
