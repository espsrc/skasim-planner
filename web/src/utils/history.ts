import { sameJson } from "./mergeConfig.ts";

export const MAX_HISTORY = 50;
export const DEFAULT_COALESCE_MS = 400;

export interface HistoryStack<T> {
  past: T[];
  future: T[];
  lastCoalesceKey?: string | null;
  lastPushAt?: number;
}

export interface HistoryState<T> extends HistoryStack<T> {
  present: T | null;
}

export interface CoalesceOptions {
  key: string | null;
  now: number;
  windowMs?: number;
}

export function emptyHistory<T>(present: T | null = null): HistoryState<T> {
  return { present, past: [], future: [], lastCoalesceKey: null, lastPushAt: 0 };
}

/** Record a transition `prev -> next`, skipping no-op or structurally identical states.
 * Rapid consecutive edits with the same non-null `coalesce.key` within `windowMs` keep the
 * original pre-burst snapshot on top of `past` instead of flooding the undo stack. */
export function pushHistory<T>(
  stack: HistoryStack<T>,
  prev: T,
  next: T,
  maxDepth = MAX_HISTORY,
  coalesce?: CoalesceOptions,
): HistoryStack<T> {
  if (prev === next || sameJson(prev, next)) return stack;
  const key = coalesce?.key ?? null;
  const now = coalesce?.now ?? 0;
  const windowMs = coalesce?.windowMs ?? DEFAULT_COALESCE_MS;
  if (
    key != null &&
    stack.lastCoalesceKey === key &&
    stack.lastPushAt != null &&
    now - stack.lastPushAt <= windowMs &&
    stack.past.length > 0
  ) {
    return {
      past: stack.past,
      future: [],
      lastCoalesceKey: key,
      lastPushAt: now,
    };
  }
  const past = stack.past.length >= maxDepth
    ? [...stack.past.slice(stack.past.length - maxDepth + 1), prev]
    : [...stack.past, prev];
  return { past, future: [], lastCoalesceKey: key, lastPushAt: now };
}

/** Step one entry back in history, returning null if nothing to undo. */
export function undoHistory<T>(
  stack: HistoryStack<T>,
  current: T,
  maxDepth = MAX_HISTORY,
): { current: T; stack: HistoryStack<T> } | null {
  if (!stack.past.length) return null;
  const previous = stack.past[stack.past.length - 1];
  const past = stack.past.slice(0, -1);
  const future = [current, ...stack.future].slice(0, maxDepth);
  return {
    current: previous,
    stack: { past, future, lastCoalesceKey: null, lastPushAt: 0 },
  };
}

/** Step one entry forward in history, returning null if nothing to redo. */
export function redoHistory<T>(
  stack: HistoryStack<T>,
  current: T,
  maxDepth = MAX_HISTORY,
): { current: T; stack: HistoryStack<T> } | null {
  if (!stack.future.length) return null;
  const [next, ...rest] = stack.future;
  const past = stack.past.length >= maxDepth
    ? [...stack.past.slice(stack.past.length - maxDepth + 1), current]
    : [...stack.past, current];
  return {
    current: next,
    stack: { past, future: rest, lastCoalesceKey: null, lastPushAt: 0 },
  };
}
