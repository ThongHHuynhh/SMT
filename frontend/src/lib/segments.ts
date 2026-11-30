// Label segment helpers. The backend is the authority (PUT labels → 422); these give early feedback.
import type { Segment } from "../api";

export function sortSegments(segments: Segment[]): Segment[] {
  return [...segments].sort((a, b) => a.start_s - b.start_s || a.end_s - b.end_s);
}

/** Index pairs (into the given array) of segments that overlap. Touching ends do not overlap. */
export function findOverlaps(segments: Segment[]): [number, number][] {
  const order = segments.map((s, i) => ({ s, i })).sort((a, b) => a.s.start_s - b.s.start_s);
  const out: [number, number][] = [];
  for (let a = 0; a < order.length; a++) {
    for (let b = a + 1; b < order.length; b++) {
      const x = order[a]!, y = order[b]!;
      if (y.s.start_s >= x.s.end_s) break;
      out.push([Math.min(x.i, y.i), Math.max(x.i, y.i)]);
    }
  }
  return out;
}

/** Problems a save would hit, as short messages. */
export function segmentProblems(segments: Segment[], duration: number, stepIds: Set<string>): string[] {
  const problems: string[] = [];
  segments.forEach((s, i) => {
    const n = `#${i + 1}`;
    if (!(s.end_s > s.start_s)) problems.push(`${n} ends before it starts`);
    if (s.start_s < 0 || (duration > 0 && s.end_s > duration + 1e-6)) problems.push(`${n} outside the video`);
    if (!stepIds.has(s.step_id)) problems.push(`${n} unknown step ${s.step_id}`);
  });
  for (const [a, b] of findOverlaps(segments)) problems.push(`#${a + 1} overlaps #${b + 1}`);
  return problems;
}

/** Move one edge of segment `index` to `t`, keeping at least `minLen` and staying in [0, duration]. */
export function moveEdge(segments: Segment[], index: number, edge: "start" | "end", t: number, duration: number, minLen = 0.04): Segment[] {
  return segments.map((s, i) => {
    if (i !== index) return s;
    if (edge === "start") return { ...s, start_s: Math.max(0, Math.min(t, s.end_s - minLen)) };
    return { ...s, end_s: Math.min(duration > 0 ? duration : Infinity, Math.max(t, s.start_s + minLen)) };
  });
}

/** Comparable snapshot of what a label save sends (order-independent). */
export function labelsKey(procedureId: string, role: string, segments: Segment[]): string {
  return JSON.stringify({ p: procedureId, role, segments: sortSegments(segments) });
}

/** Unsaved when the snapshot differs; with nothing saved yet, only when segments exist. */
export function labelsDirty(current: string, saved: string | null, segmentCount: number): boolean {
  return saved === null ? segmentCount > 0 : current !== saved;
}

/** Parse a typed time in seconds; null when not a finite number ≥ 0. */
export function parseSeconds(text: string): number | null {
  const t = text.trim();
  if (!t) return null;
  const n = Number(t);
  return Number.isFinite(n) && n >= 0 ? n : null;
}
