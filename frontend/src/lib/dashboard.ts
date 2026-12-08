// Dashboard model (backend app/dashboard): widgets on a 12-column grid, the chart rules, and
// the grid moves (place a widget, push overlapped ones down, pull everything up).
import type { EventFilterValue } from "./eventFilter";

export const COLUMNS = 12;
export const MAX_WIDGETS = 40;
export const MAX_H = 8;

export type Level = "station" | "camera" | "workflow" | "node";
export type Chart = "tile" | "line" | "bar" | "donut" | "passfail" | "table" | "nodes" | "picture";
export type Source = "events" | "inspections" | "occurrences" | "nodes";
export type Window = "1h" | "8h" | "24h" | "today" | "7d" | "30d";
export type NodeMeasure = "runs" | "failed" | "skipped" | "events" | "mean_ms" | "p95_ms";
export type Measure = "count" | "distinct_tracks" | "sum" | "mean" | "p50" | "p95" | "max" | "share_of_time" | "rate" | "state_time";
export type Group = "none" | "zone" | "subject" | "track" | "action" | "camera" | "station" | "node" | "result";

export type Widget = {
  id: string; title: string; chart: Chart; source: Source; where: EventFilterValue;
  measure: Measure; field_name: string; group_by: Group; rate_of: EventFilterValue | null;
  node_measure: NodeMeasure; window: Window; x: number; y: number; w: number; h: number;
};
export type Layout = { version: 1; widgets: Widget[] };
export type Scope = { station?: string; camera?: string; workflow?: string; node?: string };

export type TreeNode = { id: string; type: string; title: string };
export type TreeWorkflow = { key: string; title: string; revisions: number[]; latest: number; active: boolean; deployed_at?: string; nodes: TreeNode[] };
export type TreeCamera = { id: string; source: string; device: string | null; name: string };
export type Tree = { station: { id: string }; cameras: TreeCamera[]; workflows: TreeWorkflow[]; active_revision: number | null };

export type GroupValue = { name: string; kind: "value" | "none" | "other"; value: number | null };
export type Bucket = { start: string; end: string; label: string; value: number | null; groups: GroupValue[]; events: number };
export type NodeRow = { node_id: string; runs: number; ok: number; failed: number; skipped: number; mean_ms: number | null; p95_ms: number; max_ms: number; events: number; last_error: string | null; last_minute: string };
export type WidgetData = {
  from?: string; to?: string; error?: string; note?: string; unit?: string; total?: number | null;
  buckets?: Bucket[]; group_totals?: GroupValue[]; rows?: Record<string, unknown>[];
  nodes?: NodeRow[]; revisions?: number[]; truncated?: boolean;
};

export const CHART_LABEL: Record<Chart, string> = {
  tile: "Tile", line: "Line", bar: "Bars", donut: "Donut", passfail: "Pass / fail",
  table: "Table", nodes: "Node health", picture: "Camera picture",
};
export const CHART_TIP: Record<Chart, string> = {
  tile: "One number over the window", line: "A value per period", bar: "A value per period, stacked by split",
  donut: "Shares of a split", passfail: "Passed, failed, unknown", table: "Latest results",
  nodes: "Runs, failures and run time per node", picture: "The camera's picture",
};
export const WINDOW_LABEL: Record<Window, string> = { "1h": "1 h", "8h": "8 h", "24h": "24 h", today: "Today", "7d": "7 days", "30d": "30 days" };
export const WINDOW_PERIOD: Record<Window, string> = { "1h": "5min", "8h": "hour", "24h": "hour", today: "hour", "7d": "day", "30d": "day" };
export const SOURCE_LABEL: Record<Source, string> = { events: "Events", inspections: "Inspections", occurrences: "Actions", nodes: "Node behaviour" };
export const NODE_MEASURE_LABEL: Record<NodeMeasure, string> = { runs: "Runs", failed: "Failed", skipped: "Skipped", events: "Events emitted", mean_ms: "Mean run time (ms)", p95_ms: "Run time p95 (ms)" };
export const MEASURE_LABEL: Record<Measure, string> = {
  count: "Count", distinct_tracks: "Distinct tracks", sum: "Sum", mean: "Mean", p50: "Median", p95: "p95", max: "Max",
  share_of_time: "Share of time", rate: "Rate (%)", state_time: "Time in state",
};
export const GROUP_LABEL: Record<Group, string> = {
  none: "None", zone: "Zone", subject: "Subject", track: "Track", action: "Action", camera: "Camera",
  station: "Station", node: "Node", result: "Result",
};
/** Charts each level offers (a picture needs a camera, node health a workflow or station). */
export const LEVEL_CHARTS: Record<Level, Chart[]> = {
  station: ["tile", "line", "bar", "donut", "passfail", "table", "nodes"],
  camera: ["tile", "line", "bar", "donut", "passfail", "table", "picture"],
  workflow: ["tile", "line", "bar", "donut", "passfail", "table", "nodes"],
  node: ["tile", "line", "bar", "donut", "table", "nodes"],
};

/** Why this chart cannot show this data (mirrors backend chart_problem), or null. */
export function chartProblem(w: Widget): string | null {
  if ((w.chart === "table" || w.chart === "passfail") && w.source === "nodes") return `${CHART_LABEL[w.chart]} shows stored results, not node behaviour`;
  if (w.chart === "donut" && w.group_by === "none") return "A donut needs Split by";
  if (w.chart === "donut" && w.source === "nodes" && w.group_by !== "node") return "Node behaviour splits by node only";
  if (["tile", "line", "bar", "donut", "passfail"].includes(w.chart) && w.source !== "nodes" && w.measure === "rate" && !w.rate_of) return "Rate needs Of which";
  return null;
}

export function newWidget(chart: Chart, widgets: Widget[]): Widget {
  let i = 1;
  while (widgets.some((w) => w.id === `w${i}`)) i++;
  const size: Record<Chart, [number, number]> = { tile: [3, 1], line: [6, 3], bar: [6, 3], donut: [4, 3], passfail: [4, 2], table: [12, 3], nodes: [12, 3], picture: [4, 3] };
  const [w, h] = size[chart];
  const bottom = widgets.reduce((m, x) => Math.max(m, x.y + x.h), 0);
  return {
    id: `w${i}`, title: CHART_LABEL[chart], chart, source: chart === "nodes" ? "nodes" : "events", where: {},
    measure: "count", field_name: "seconds", group_by: chart === "donut" ? "action" : "none", rate_of: null,
    node_measure: "runs", window: chart === "nodes" ? "1h" : "24h", x: 0, y: bottom, w, h,
  };
}

// --- grid moves -------------------------------------------------------------------------------

export type Rect = { x: number; y: number; w: number; h: number };
export const overlaps = (a: Rect, b: Rect) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

export function clampRect(r: Rect): Rect {
  const w = Math.min(COLUMNS, Math.max(1, Math.round(r.w)));
  const h = Math.min(MAX_H, Math.max(1, Math.round(r.h)));
  return { w, h, x: Math.min(COLUMNS - w, Math.max(0, Math.round(r.x))), y: Math.max(0, Math.round(r.y)) };
}

/** Put widget `id` at `rect`; widgets it covers move down below it, then every widget rises
 * as far as it can (no gaps), keeping their order. The moved one keeps its place. */
export function place(widgets: Widget[], id: string, rect: Rect): Widget[] {
  const target = clampRect(rect);
  const moved = widgets.map((w) => (w.id === id ? { ...w, ...target } : { ...w }));
  const fixed = moved.find((w) => w.id === id);
  const others = moved.filter((w) => w.id !== id).sort((a, b) => a.y - b.y || a.x - b.x);
  const placed: Widget[] = fixed ? [fixed] : [];
  for (const w of others) {
    while (placed.some((p) => overlaps(p, w))) w.y += 1;
    placed.push(w);
  }
  return compact(placed, id).sort((a, b) => order(widgets, a.id) - order(widgets, b.id));
}

const order = (list: Widget[], id: string) => { const i = list.findIndex((w) => w.id === id); return i < 0 ? list.length : i; };

/** Every widget rises while nothing is in the way, top rows first (`keep` stays put). */
export function compact(widgets: Widget[], keep?: string): Widget[] {
  const sorted = [...widgets].sort((a, b) => a.y - b.y || a.x - b.x);
  const done: Widget[] = [];
  for (const w of sorted) {
    const c = { ...w };
    if (c.id !== keep) while (c.y > 0 && !done.some((d) => overlaps(d, { ...c, y: c.y - 1 }))) c.y -= 1;
    done.push(c);
  }
  return done;
}

export const gridHeight = (widgets: Widget[]) => widgets.reduce((m, w) => Math.max(m, w.y + w.h), 0);

/** The dashboard a choice of station / camera / workflow / node opens: its level, the key its
 * layout is saved under, and the results it reads. */
export function levelOf(station: string, camera: string, workflow: string, node: string): { level: Level; key: string; scope: Scope } {
  const scope: Scope = { station, ...(camera ? { camera } : {}), ...(workflow ? { workflow } : {}), ...(workflow && node ? { node } : {}) };
  if (workflow && node) return { level: "node", key: `${workflow}/${node}`, scope };
  if (workflow) return { level: "workflow", key: workflow, scope };
  if (camera) return { level: "camera", key: `${station}/${camera}`, scope };
  return { level: "station", key: station, scope };
}
