// Object boxes from run or live ticks (detections outputs), and drawing them over the video.
// Layout matches backend app/runtime/jobs.py _detections: box = [x0, y0, x1, y1] as shares of the frame.
import type { Graph, NodeType, Tick } from "../api";
import { frameAt, trackGap } from "./pose";

export type Box = { label: string; score: number | null; box: [number, number, number, number] };
export type BoxFrame = { ts: number; boxes: Box[] };
export type BoxTrack = { key: string; node: string; model: string; frames: BoxFrame[]; gap: number };

// Fixed order, one colour per object name in order of first sight (never cycled by rank).
const PALETTE = ["#0ea5e9", "#eab308", "#ec4899", "#14b8a6", "#f43f5e", "#8b5cf6"] as const;

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

function isBox(v: unknown): v is Box {
  return isObj(v) && typeof v.label === "string" && Array.isArray(v.box) && v.box.length === 4
    && v.box.every((n) => typeof n === "number" && Number.isFinite(n))
    && (v.score === null || typeof v.score === "number");
}

/** One track per detections output, frames in time order. `sampleGap(node)` is the seconds
 * between the frames that node looks at (1 / its fps), so a box stays shown until the next
 * sample even when few samples are at hand. */
export function boxTracks(ticks: Tick[], portType: (node: string, port: string) => string | null,
  sampleGap: (node: string) => number = () => 0): BoxTrack[] {
  const tracks = new Map<string, BoxTrack>();
  for (const tick of ticks) {
    for (const [node, ports] of Object.entries(tick.outputs)) {
      for (const [port, value] of Object.entries(ports)) {
        if (portType(node, port) !== "detections" || !isObj(value) || !Array.isArray(value.frames)) continue;
        const key = `${node}.${port}`;
        let track = tracks.get(key);
        if (!track) tracks.set(key, (track = { key, node, model: String(value.model ?? ""), frames: [], gap: 0 }));
        for (const f of value.frames) {
          if (isObj(f) && typeof f.ts === "number" && Array.isArray(f.boxes)) track.frames.push({ ts: f.ts, boxes: f.boxes.filter(isBox) });
        }
      }
    }
  }
  for (const t of tracks.values()) {
    t.frames.sort((a, b) => a.ts - b.ts);
    t.gap = Math.max(t.frames.length > 1 ? trackGap(t.frames) : 0, sampleGap(t.node)) || 0.1;
  }
  return [...tracks.values()];
}

/** Only the last box output of each chain: a detector whose boxes are renamed downstream
 * (Match examples) would otherwise draw the same object twice with overlapping labels. */
export function lastBoxTracks(tracks: BoxTrack[], graph: Graph | undefined): BoxTrack[] {
  if (!graph) return tracks;
  const next = new Map<string, string[]>();
  for (const e of graph.edges) next.set(e.source, [...(next.get(e.source) ?? []), e.target]);
  const boxNodes = new Set(tracks.map((t) => t.node));
  const feedsAnother = (start: string): boolean => {
    const seen = new Set<string>([start]);
    const todo = [...(next.get(start) ?? [])];
    while (todo.length) {
      const n = todo.pop()!;
      if (seen.has(n)) continue;
      seen.add(n);
      if (boxNodes.has(n)) return true;
      todo.push(...(next.get(n) ?? []));
    }
    return false;
  };
  return tracks.filter((t) => !feedsAnother(t.node));
}

/** Seconds between samples of each node from its `fps` setting (or the setting's default);
 * a node without one (Match examples) takes the slowest rate of the nodes feeding it. */
export function fpsGaps(graph: Graph | undefined, byType: Map<string, NodeType>): (node: string) => number {
  const own = new Map<string, number>();
  for (const n of graph?.nodes ?? []) {
    const fps = Number(n.params.fps ?? byType.get(n.type)?.params_schema.properties?.fps?.default);
    if (Number.isFinite(fps) && fps > 0) own.set(n.id, 1 / fps);
  }
  const feeders = new Map<string, string[]>();
  for (const e of graph?.edges ?? []) feeders.set(e.target, [...(feeders.get(e.target) ?? []), e.source]);
  const memo = new Map<string, number>();
  const gap = (node: string, seen: Set<string>): number => {
    const known = own.get(node) ?? memo.get(node);
    if (known !== undefined) return known;
    if (seen.has(node)) return 0;
    seen.add(node);
    const value = Math.max(0, ...(feeders.get(node) ?? []).map((f) => gap(f, seen)));
    memo.set(node, value);
    return value;
  };
  return (node) => gap(node, new Set());
}

/** Colour of each object name across all tracks, in order of first sight. */
export function labelColors(tracks: BoxTrack[]): Map<string, string> {
  const colors = new Map<string, string>();
  for (const t of tracks) for (const f of t.frames) for (const b of f.boxes) {
    if (!colors.has(b.label)) colors.set(b.label, PALETTE[colors.size % PALETTE.length]!);
  }
  return colors;
}

export function boxFrameAt(track: BoxTrack, t: number): BoxFrame | null {
  return frameAt(track.frames, t, track.gap * 1.5);
}

/** Draw the boxes of `frame` inside `rect` (the video picture, in canvas pixels). */
export function drawBoxes(ctx: CanvasRenderingContext2D, frame: BoxFrame, rect: { x: number; y: number; w: number; h: number },
  scale: number, colors: Map<string, string>): void {
  ctx.lineWidth = 2 * scale;
  ctx.font = `${12 * scale}px system-ui, sans-serif`;
  ctx.textBaseline = "bottom";
  for (const b of frame.boxes) {
    const [x0, y0, x1, y1] = b.box;
    const x = rect.x + x0 * rect.w;
    const y = rect.y + y0 * rect.h;
    const color = colors.get(b.label) ?? PALETTE[0];
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.strokeRect(x, y, (x1 - x0) * rect.w, (y1 - y0) * rect.h);
    const text = b.score === null ? b.label : `${b.label} ${b.score.toFixed(2)}`;
    const pad = 3 * scale;
    const width = ctx.measureText(text).width + 2 * pad;
    const top = Math.max(rect.y + 16 * scale, y);
    ctx.fillRect(x, top - 16 * scale, width, 16 * scale);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(text, x + pad, top - 2 * scale);
  }
}
