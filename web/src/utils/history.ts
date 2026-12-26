import { sameJson } from "./mergeConfig.ts";

export const MAX_HISTORY = 50;

export interface HistoryStack<T> {
  past: T[];
  future: T[];
}

export interface HistoryState<T> extends HistoryStack<T> {
  present: T | null;
}

export function emptyHistory<T>(present: T | null = null): HistoryState<T> {
  return { present, past: [], future: [] };
}

/** Record a transition `prev -> next`, skipping no-op or structurally identical states. */
export function pushHistory<T>(
  stack: HistoryStack<T>,
  prev: T,
  next: T,
  maxDepth = MAX_HISTORY,
): HistoryStack<T> {
  if (prev === next || sameJson(prev, next)) return stack;
  const past = stack.past.length >= maxDepth
    ? [...stack.past.slice(stack.past.length - maxDepth + 1), prev]
    : [...stack.past, prev];
  return { past, future: [] };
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
  return { current: previous, stack: { past, future } };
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
  return { current: next, stack: { past, future: rest } };
}
