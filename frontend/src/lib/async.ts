// Guards for async responses that may arrive after the user moved on.

/**
 * Latest-request guard: `next()` before a request, `isCurrent(token)` when it returns.
 * `invalidate()` drops every pending response (e.g. when switching documents).
 */
export class Latest {
  private n = 0;
  next(): number {
    return ++this.n;
  }
  isCurrent(token: number): boolean {
    return token === this.n;
  }
  invalidate(): void {
    this.n++;
  }
  /** The newest token handed out; changes when another request starts. */
  get latest(): number {
    return this.n;
  }
}

/** Retry delay after `failures` consecutive failures: 1 s, 2 s, 4 s … capped at `max`. */
export function backoffMs(failures: number, base = 1000, max = 10000): number {
  if (failures <= 0) return base;
  return Math.min(max, base * 2 ** (failures - 1));
}
