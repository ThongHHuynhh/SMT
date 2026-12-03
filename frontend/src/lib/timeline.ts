// Time ↔ pixel mapping for timelines, plus run-tick → lane extraction.
import type { Tick } from "../api";

export function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/** Seconds → x in [0, width]. Duration ≤ 0 maps everything to 0. */
export function timeToX(t: number, duration: number, width: number): number {
  if (duration <= 0 || width <= 0) return 0;
  return clamp(t / duration, 0, 1) * width;
}

/** x → seconds in [0, duration]. */
export function xToTime(x: number, duration: number, width: number): number {
  if (duration <= 0 || width <= 0) return 0;
  return clamp(x / width, 0, 1) * duration;
}

/** Round to the nearest frame boundary. */
export function snapToFrame(t: number, fps: number): number {
  if (!(fps > 0)) return t;
  return Math.round(t * fps) / fps;
}

export function formatTime(t: number): string {
  if (!Number.isFinite(t)) return "–";
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `${m}:${s.toFixed(2).padStart(5, "0")}`;
}

export type SignalLane = { kind: "signal"; key: string; points: { ts: number; score: number; value: boolean }[]; max: number };
export type EventLane = { kind: "events"; key: string; events: { ts: number; category: string; score: number | null; detail?: string }[] };
export type ActionLane = { kind: "actions"; key: string; segments: { start: number; end: number; label: string; unknown: boolean }[] };
export type CountLane = { kind: "count"; key: string; points: { ts: number; value: number }[]; max: number };
export type Lane = SignalLane | EventLane | ActionLane | CountLane;

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

function guessType(v: unknown): string | null {
  if (Array.isArray(v)) return "events";
  if (isObj(v) && "score" in v && "value" in v) return "signal";
  if (isObj(v) && "top" in v && "label" in v) return "action_scores";
  if (isObj(v) && "value" in v && "groups" in v) return "count";
  return null;
}

/**
 * One lane per node output that the timeline can draw. `portType(node, port)` gives the
 * declared port type; when unknown the summary shape decides. Lanes keep first-seen order.
 */
export function lanesFromTicks(ticks: Tick[], stride: number, portType: (node: string, port: string) => string | null): Lane[] {
  const lanes = new Map<string, Lane>();
  for (const tick of ticks) {
    for (const [node, ports] of Object.entries(tick.outputs)) {
      for (const [port, value] of Object.entries(ports)) {
        const key = `${node}.${port}`;
        const type = portType(node, port) ?? guessType(value);
        if (type === "signal" && isObj(value) && typeof value.score === "number") {
          let lane = lanes.get(key) as SignalLane | undefined;
          if (!lane) lanes.set(key, (lane = { kind: "signal", key, points: [], max: 0 }));
          lane.points.push({ ts: tick.ts, score: value.score, value: Boolean(value.value) });
          lane.max = Math.max(lane.max, value.score);
        } else if (type === "events" && Array.isArray(value)) {
          let lane = lanes.get(key) as EventLane | undefined;
          if (!lane) lanes.set(key, (lane = { kind: "events", key, events: [] }));
          for (const e of value) {
            if (isObj(e) && typeof e.category === "string") {
              lane.events.push({ ts: typeof e.ts === "number" ? e.ts : tick.ts, category: e.category, score: typeof e.score === "number" ? e.score : null, detail: checkDetail(e) });
            }
          }
        } else if (type === "count" && isObj(value) && typeof value.value === "number") {
          let lane = lanes.get(key) as CountLane | undefined;
          if (!lane) lanes.set(key, (lane = { kind: "count", key, points: [], max: 0 }));
          lane.points.push({ ts: tick.ts, value: value.value });
          lane.max = Math.max(lane.max, value.value);
        } else if (type === "action_scores" && isObj(value)) {
          let lane = lanes.get(key) as ActionLane | undefined;
          if (!lane) lanes.set(key, (lane = { kind: "actions", key, segments: [] }));
          const unknown = Boolean(value.unknown);
          const label = unknown ? "unknown" : String(value.label ?? "unknown");
          const last = lane.segments.at(-1);
          if (last && last.label === label && Math.abs(last.end - tick.ts) <= stride * 1.5) last.end = tick.ts + stride;
          else lane.segments.push({ start: tick.ts, end: tick.ts + stride, label, unknown });
        }
      }
    }
  }
  return [...lanes.values()];
}

export const IDLE_COLOR = "#9ca3af"; // neutral: nothing happening
export const UNKNOWN_COLOR = "#f59e0b"; // warning: not like any taught step

/** Stable colour per label name; "idle" is neutral and "unknown" a warning colour. */
export function labelColor(label: string, unknown = false): string {
  if (unknown || label === "unknown") return UNKNOWN_COLOR;
  if (label === "idle") return IDLE_COLOR;
  let h = 7;
  for (const ch of label) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return `hsl(${h % 360} 60% 52%)`;
}

/** A state check's question and answer (or failure) for the event tooltip. */
export function checkDetail(e: Record<string, unknown>): string | undefined {
  if (typeof e.question !== "string") return undefined;
  const reply = typeof e.error === "string" ? `failed: ${e.error}` : `${String(e.answer ?? "")} · ${String(e.verification ?? "")}`;
  return `${e.question}
→ ${reply}`;
}
