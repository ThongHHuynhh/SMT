// Live → Workflow: which nodes give the workflow's end results, node names, cameras.
import type { Graph, NodeTick, NodeType } from "../api";

/** Nodes whose outputs go nowhere or only into result nodes (store, alerts, probe): what the
 * workflow concludes. Inputs and result nodes themselves are not end results. */
export function endNodes(graph: Graph, byType: Map<string, NodeType>): string[] {
  const stageOf = new Map(graph.nodes.map((n) => [n.id, byType.get(n.type)?.stage]));
  return graph.nodes
    .filter((n) => stageOf.get(n.id) !== "input" && stageOf.get(n.id) !== "result")
    .filter((n) => graph.edges.every((e) => e.source !== n.id || stageOf.get(e.target) === "result"))
    .map((n) => n.id);
}

/** Each node's name as people see it: its type's title, numbered when the title repeats
 * ("Ask a vision model 2"). Ids stay internal. */
export function nodeNames(graph: Graph, byType: Map<string, NodeType>): Map<string, string> {
  const title = (type: string) => byType.get(type)?.title ?? type;
  const total = new Map<string, number>();
  for (const n of graph.nodes) total.set(title(n.type), (total.get(title(n.type)) ?? 0) + 1);
  const seen = new Map<string, number>();
  const out = new Map<string, string>();
  for (const n of graph.nodes) {
    const t = title(n.type);
    const k = (seen.get(t) ?? 0) + 1;
    seen.set(t, k);
    out.set(n.id, (total.get(t) ?? 0) > 1 ? `${t} ${k}` : t);
  }
  return out;
}

const cameraParam = (params: Record<string, unknown>) => (typeof params.camera_id === "string" ? params.camera_id : "cam0");

/** Every camera upstream of each node (its Camera windows), as the backend default cam0. */
function camerasUpstream(graph: Graph): Map<string, Set<string>> {
  const out = new Map<string, Set<string>>();
  const visit = (id: string, trail: Set<string>): Set<string> => {
    const known = out.get(id);
    if (known) return known;
    const node = graph.nodes.find((n) => n.id === id);
    const cams = new Set<string>(node?.type === "input.window" ? [cameraParam(node.params)] : []);
    if (!trail.has(id)) {
      trail.add(id);
      for (const e of graph.edges) if (e.target === id) for (const c of visit(e.source, trail)) cams.add(c);
      trail.delete(id);
    }
    out.set(id, cams);
    return cams;
  };
  for (const n of graph.nodes) visit(n.id, new Set());
  return out;
}

/** Cameras the workflow reads, in graph order. */
export function camerasOf(graph: Graph): string[] {
  return [...new Set(graph.nodes.filter((n) => n.type === "input.window").map((n) => cameraParam(n.params)))];
}

/** Nodes that only see other cameras than ``camera`` (shown faded). Nodes that see no camera or
 * this one stay; with no camera picked, none fade. */
export function otherCameraNodes(graph: Graph, camera: string): Set<string> {
  if (!camera) return new Set();
  const upstream = camerasUpstream(graph);
  return new Set(graph.nodes.filter((n) => {
    const cams = upstream.get(n.id)!;
    return cams.size > 0 && !cams.has(camera);
  }).map((n) => n.id));
}

export const KEEP_S = 120; // as the server's NodeTrace

/** New ticks (newest first) put before the kept ones; ticks over KEEP_S older than the newest
 * or past ``max`` drop off. */
export function mergeTicks(kept: NodeTick[], fresh: NodeTick[], max = 600): NodeTick[] {
  const oldest = fresh.at(-1)?.seq ?? Infinity;
  const all = [...fresh, ...kept.filter((t) => t.seq < oldest)];
  const newest = all[0]?.at ?? 0;
  return all.filter((t) => t.at >= newest - KEEP_S).slice(0, max);
}

/** An input's key ("predictions ← act.predictions") with the node's name for its id. */
export function inputKey(key: string, names: Map<string, string>): string {
  const m = /^(.*) ← ([^.]+)\.(.+)$/.exec(key);
  return m ? `${m[1]} ← ${names.get(m[2]!) ?? m[2]} · ${m[3]}` : key;
}
