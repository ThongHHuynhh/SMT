// Undo/redo stack of immutable snapshots.

export type History<T> = { past: T[]; future: T[] };

export const emptyHistory = <T>(): History<T> => ({ past: [], future: [] });

const LIMIT = 100;

/** Record `current` before a change. Clears redo. */
export function record<T>(h: History<T>, current: T): History<T> {
  return { past: [...h.past, current].slice(-LIMIT), future: [] };
}

export function undo<T>(h: History<T>, current: T): { history: History<T>; value: T } | null {
  const prev = h.past.at(-1);
  if (prev === undefined) return null;
  return { history: { past: h.past.slice(0, -1), future: [current, ...h.future] }, value: prev };
}

export function redo<T>(h: History<T>, current: T): { history: History<T>; value: T } | null {
  const next = h.future[0];
  if (next === undefined) return null;
  return { history: { past: [...h.past, current], future: h.future.slice(1) }, value: next };
}
