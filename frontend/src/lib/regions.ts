// Which camera a node looks through, and the rectangles nodes inspect, from a graph.
import type { NodeType } from "../api";

type GraphLike = { nodes: { id: string; type: string; params: Record<string, unknown> }[]; edges: { source: string; target: string }[] };
export type InspectedRegion = { key: string; nodeId: string; label: string; x: number; y: number; width: number; height: number };

const KEYS = ["x", "y", "width", "height"] as const;

/** The camera a node's pictures come from: the Camera window found upstream of it. */
export function cameraOf(graph: GraphLike, id: string): string | undefined {
  const seen = new Set<string>();
  const queue = [id];
  while (queue.length && seen.size < 256) {
    const at = queue.shift()!;
    if (seen.has(at)) continue;
    seen.add(at);
    const node = graph.nodes.find((n) => n.id === at);
    if (node?.type === "input.window") return typeof node.params.camera_id === "string" ? node.params.camera_id : "cam0";
    queue.push(...graph.edges.filter((e) => e.target === at).map((e) => e.source));
  }
  return undefined;
}

/** Rectangles that nodes with a region (x, y, width, height) inspect on ``camera``; settings
 * left at their default take the node type's default. */
export function regionsFromGraph(graph: GraphLike, byType: Map<string, NodeType>, camera: string): InspectedRegion[] {
  const out: InspectedRegion[] = [];
  for (const n of graph.nodes) {
    const spec = byType.get(n.type);
    const props = spec?.params_schema.properties ?? {};
    if (!KEYS.every((k) => k in props)) continue;
    if ((cameraOf(graph, n.id) ?? "cam0") !== camera) continue;
    const value = (k: (typeof KEYS)[number]) => {
      const raw = k in n.params ? n.params[k] : props[k]?.default;
      return typeof raw === "number" ? raw : k === "x" || k === "y" ? 0 : 1;
    };
    out.push({ key: n.id, nodeId: n.id, label: `${spec?.title ?? n.type} · ${n.id}`,
      x: value("x"), y: value("y"), width: value("width"), height: value("height") });
  }
  return out;
}
