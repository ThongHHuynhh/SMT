// Pose keypoints from run ticks, and the maths to draw them over a letterboxed video.
// Layout matches backend app/platform/types.py: BODY_POINTS (COCO 17) and HAND_POINTS (21).
import type { Tick } from "../api";

export type Point = [x: number, y: number, confidence: number]; // x, y: shares of the camera frame
export type PosePerson = { body: Point[] | null; left_hand: Point[] | null; right_hand: Point[] | null };
export type PoseFrame = { ts: number; people: PosePerson[] };
export type PoseTrack = { key: string; model: string; frames: PoseFrame[]; gap: number }; // gap: typical seconds between frames

export const MIN_CONFIDENCE = 0.3; // points below this are not drawn
export const COLORS = { body: "#a855f7", left_hand: "#22c55e", right_hand: "#f97316" } as const;

// Pairs of point indexes to connect.
export const BODY_EDGES: [number, number][] = [
  [0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
];
export const HAND_EDGES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
  [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** One track per pose output in the run, frames in time order. */
export function poseTracks(ticks: Tick[], portType: (node: string, port: string) => string | null): PoseTrack[] {
  const tracks = new Map<string, PoseTrack>();
  for (const tick of ticks) {
    for (const [node, ports] of Object.entries(tick.outputs)) {
      for (const [port, value] of Object.entries(ports)) {
        if (portType(node, port) !== "pose" || !isObj(value) || !Array.isArray(value.frames)) continue;
        const key = `${node}.${port}`;
        let track = tracks.get(key);
        if (!track) tracks.set(key, (track = { key, model: String(value.model ?? ""), frames: [], gap: 0 }));
        for (const f of value.frames) if (isObj(f) && typeof f.ts === "number" && Array.isArray(f.people)) track.frames.push(f as PoseFrame);
      }
    }
  }
  for (const t of tracks.values()) {
    t.frames.sort((a, b) => a.ts - b.ts);
    t.gap = trackGap(t.frames);
  }
  return [...tracks.values()];
}

/** The frame nearest to `t`, or null when none is within `maxGap` seconds. */
export function frameAt<F extends { ts: number }>(frames: F[], t: number, maxGap: number): F | null {
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid]!.ts < t) lo = mid + 1;
    else hi = mid;
  }
  let best: F | null = null;
  for (const i of [lo - 1, lo]) {
    const f = frames[i];
    if (f && Math.abs(f.ts - t) <= maxGap && (!best || Math.abs(f.ts - t) < Math.abs(best.ts - t))) best = f;
  }
  return best;
}

/** Typical gap between tracked frames; frames further than ~1.5 gaps from the playhead are stale. */
export function trackGap(frames: { ts: number }[]): number {
  const gaps: number[] = [];
  for (let i = 1; i < frames.length; i++) gaps.push(frames[i]!.ts - frames[i - 1]!.ts);
  gaps.sort((a, b) => a - b);
  return gaps.length ? gaps[gaps.length >> 1]! : 0.1;
}

/** Where a video of `vw` x `vh` sits inside a `bw` x `bh` box with object-fit: contain. */
export function containRect(vw: number, vh: number, bw: number, bh: number): { x: number; y: number; w: number; h: number } {
  if (!(vw > 0 && vh > 0 && bw > 0 && bh > 0)) return { x: 0, y: 0, w: 0, h: 0 };
  const scale = Math.min(bw / vw, bh / vh);
  const w = vw * scale;
  const h = vh * scale;
  return { x: (bw - w) / 2, y: (bh - h) / 2, w, h };
}

/** Runs of equal hand count (0, 1, 2+), for the timeline lane: one bar per run, not per frame. */
export function handRuns(track: PoseTrack): { start: number; end: number; hands: number }[] {
  const runs: { start: number; end: number; hands: number }[] = [];
  for (const f of track.frames) {
    const hands = Math.min(2, f.people.reduce((n, p) => n + (p.left_hand ? 1 : 0) + (p.right_hand ? 1 : 0), 0));
    const last = runs.at(-1);
    if (last && last.hands === hands && f.ts - last.end <= track.gap * 1.5) last.end = f.ts + track.gap;
    else runs.push({ start: f.ts, end: f.ts + track.gap, hands });
  }
  return runs;
}

/** Draw every person of `frame` onto `ctx`, inside `rect` (the video picture, in canvas pixels). */
export function drawPose(ctx: CanvasRenderingContext2D, frame: PoseFrame, rect: { x: number; y: number; w: number; h: number }, scale: number): void {
  const at = (p: Point): [number, number] => [rect.x + p[0] * rect.w, rect.y + p[1] * rect.h];
  ctx.lineCap = "round";
  for (const person of frame.people) {
    for (const part of ["body", "left_hand", "right_hand"] as const) {
      const points = person[part];
      if (!points) continue;
      const edges = part === "body" ? BODY_EDGES : HAND_EDGES;
      ctx.strokeStyle = ctx.fillStyle = COLORS[part];
      ctx.lineWidth = (part === "body" ? 3 : 2) * scale;
      ctx.beginPath();
      for (const [i, j] of edges) {
        const a = points[i];
        const b = points[j];
        if (!a || !b || a[2] < MIN_CONFIDENCE || b[2] < MIN_CONFIDENCE) continue;
        ctx.moveTo(...at(a));
        ctx.lineTo(...at(b));
      }
      ctx.stroke();
      for (const p of points) {
        if (p[2] < MIN_CONFIDENCE) continue;
        ctx.beginPath();
        ctx.arc(...at(p), 2.5 * scale, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
}
