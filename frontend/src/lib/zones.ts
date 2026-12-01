// Zones drawn on a camera frame: types, checks matching the backend, occupancy from run events.
// Must match backend app/nodes/zones.py (ZoneSpec) and app/logic/zones.py (inside).
import type { Graph, Tick } from "../api";

export type Corner = [x: number, y: number]; // shares of the camera frame, 0..1
export type ZoneDef = { id: string; polygon: Corner[] };

const NAME = /^[A-Za-z0-9_-]{1,64}$/;
const DEVICES = new Set(["con", "prn", "aux", "nul", ...Array.from({ length: 9 }, (_, i) => `com${i + 1}`), ...Array.from({ length: 9 }, (_, i) => `lpt${i + 1}`)]);
export const MAX_ZONES = 32;
export const MAX_CORNERS = 64;

export const clamp01 = (v: number) => Math.min(1, Math.max(0, v));

/** Zones from a node's params value; anything malformed is skipped. */
export function parseZones(value: unknown): ZoneDef[] {
  if (!Array.isArray(value)) return [];
  const out: ZoneDef[] = [];
  for (const z of value) {
    if (typeof z !== "object" || z === null) continue;
    const { id, polygon } = z as { id?: unknown; polygon?: unknown };
    if (typeof id !== "string" || !Array.isArray(polygon)) continue;
    const corners = polygon.filter((p): p is Corner => Array.isArray(p) && p.length === 2 && p.every((n) => typeof n === "number" && Number.isFinite(n)));
    out.push({ id, polygon: corners.map(([x, y]) => [x, y]) });
  }
  return out;
}

const MIN_AREA = 1e-5; // as backend app/logic/zones.py

function crosses(a: Corner, b: Corner, c: Corner, d: Corner): boolean {
  const turn = (p: Corner, q: Corner, r: Corner) => (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
  const on = (p: Corner, q: Corner, r: Corner) => Math.min(p[0], q[0]) <= r[0] && r[0] <= Math.max(p[0], q[0]) && Math.min(p[1], q[1]) <= r[1] && r[1] <= Math.max(p[1], q[1]);
  const [d1, d2, d3, d4] = [turn(c, d, a), turn(c, d, b), turn(a, b, c), turn(a, b, d)];
  if (d1 > 0 !== d2 > 0 && d1 !== 0 && d2 !== 0 && d3 > 0 !== d4 > 0 && d3 !== 0 && d4 !== 0) return true;
  return (d1 === 0 && on(c, d, a)) || (d2 === 0 && on(c, d, b)) || (d3 === 0 && on(a, b, c)) || (d4 === 0 && on(a, b, d));
}

/** Why a polygon cannot be a zone, matching backend polygon_problem; null when fine. */
export function polygonProblem(polygon: Corner[]): string | null {
  if (new Set(polygon.map(([x, y]) => `${x},${y}`)).size !== polygon.length) return "a corner is repeated";
  const n = polygon.length;
  let twiceArea = 0;
  for (let i = 0; i < n; i++) {
    const [x1, y1] = polygon[i]!;
    const [x2, y2] = polygon[(i + 1) % n]!;
    twiceArea += x1 * y2 - x2 * y1;
  }
  if (Math.abs(twiceArea) / 2 < MIN_AREA) return "the shape has no area";
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (j === i + 1 || (i === 0 && j === n - 1)) continue;
      if (crosses(polygon[i]!, polygon[(i + 1) % n]!, polygon[j]!, polygon[(j + 1) % n]!)) return "edges cross";
    }
  }
  return null;
}

/** Problems that the backend would refuse, one line each; empty when the zones are valid. */
export function zoneProblems(zones: ZoneDef[]): string[] {
  const problems: string[] = [];
  if (zones.length > MAX_ZONES) problems.push(`At most ${MAX_ZONES} zones`);
  const seen = new Set<string>();
  zones.forEach((z, i) => {
    const name = z.id || `Zone ${i + 1}`;
    if (!NAME.test(z.id) || DEVICES.has(z.id.toLowerCase())) problems.push(`${name}: name uses letters, digits, - or _`);
    else if (seen.has(z.id)) problems.push(`${name}: name used twice`);
    seen.add(z.id);
    if (z.polygon.length < 3) problems.push(`${name}: needs 3 corners`);
    if (z.polygon.length > MAX_CORNERS) problems.push(`${name}: at most ${MAX_CORNERS} corners`);
    if (z.polygon.some(([x, y]) => x < 0 || x > 1 || y < 0 || y > 1)) problems.push(`${name}: corner outside the frame`);
    else if (z.polygon.length >= 3) {
      const shape = polygonProblem(z.polygon);
      if (shape) problems.push(`${name}: ${shape}`);
    }
  });
  return problems;
}

/** First free name zone1, zone2, … */
export function nextZoneId(zones: ZoneDef[]): string {
  const taken = new Set(zones.map((z) => z.id));
  for (let i = 1; ; i++) if (!taken.has(`zone${i}`)) return `zone${i}`;
}

/** Even-odd ray casting, as the backend does. */
export function insidePolygon(x: number, y: number, polygon: Corner[]): boolean {
  let result = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const [x1, y1] = polygon[j]!;
    const [x2, y2] = polygon[i]!;
    if (y1 > y !== y2 > y && x < x1 + ((y - y1) * (x2 - x1)) / (y2 - y1)) result = !result;
  }
  return result;
}

/** Zones of every logic.zones node in a graph, keyed "node/zone" so two nodes may reuse a name. */
export function zonesFromGraph(graph: Graph): { key: string; nodeId: string; zone: ZoneDef }[] {
  return graph.nodes
    .filter((n) => n.type === "logic.zones")
    .flatMap((n) => parseZones(n.params?.zones).map((zone) => ({ key: `${n.id}/${zone.id}`, nodeId: n.id, zone })));
}

/**
 * Time spans each zone was occupied, from zone events in run ticks, keyed "node/zone".
 * A stay runs from zone_entered to the matching zone_exited of the same subject and track;
 * a stay still open at the end runs to `end`.
 */
export function zoneOccupancy(ticks: Tick[], end: number): Map<string, [number, number][]> {
  const open = new Map<string, number>();
  const spans = new Map<string, [number, number][]>();
  const add = (zoneKey: string, span: [number, number]) => {
    const list = spans.get(zoneKey) ?? [];
    list.push(span);
    spans.set(zoneKey, list);
  };
  const events: { node: string; ts: number; category: string; zone: string; who: string }[] = [];
  for (const tick of ticks) {
    for (const [node, ports] of Object.entries(tick.outputs)) {
      const list = ports.events;
      if (!Array.isArray(list)) continue;
      for (const e of list as Record<string, unknown>[]) {
        if (typeof e?.zone_id !== "string" || typeof e.ts !== "number" || typeof e.category !== "string") continue;
        events.push({ node, ts: e.ts, category: e.category, zone: e.zone_id, who: `${e.subject ?? ""}#${e.track_id ?? ""}` });
      }
    }
  }
  events.sort((a, b) => a.ts - b.ts);
  for (const e of events) {
    const zoneKey = `${e.node}/${e.zone}`;
    const stay = `${zoneKey}|${e.who}`;
    if (e.category === "zone_entered") open.set(stay, e.ts);
    else if (e.category === "zone_exited" && open.has(stay)) {
      add(zoneKey, [open.get(stay)!, e.ts]);
      open.delete(stay);
    }
  }
  for (const [stay, start] of open) add(stay.split("|")[0]!, [start, end]);
  return spans;
}

export function occupiedAt(spans: [number, number][] | undefined, t: number): boolean {
  return Boolean(spans?.some(([a, b]) => a <= t && t < b));
}

/** Occupancy from the server's list of open stays (Live page): each stay never ends. */
export function staysOccupancy(stays: { node: string; zone_id: string; since: number }[]): Map<string, [number, number][]> {
  const spans = new Map<string, [number, number][]>();
  for (const s of stays) {
    const key = `${s.node}/${s.zone_id}`;
    spans.set(key, [...(spans.get(key) ?? []), [s.since, Number.POSITIVE_INFINITY]]);
  }
  return spans;
}
