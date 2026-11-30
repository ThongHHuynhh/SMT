// Graph JSON ↔ React Flow nodes/edges, and wiring checks.
import type { Edge, Node } from "@xyflow/react";
import type { Graph, GraphNode, Issue, NodeType } from "../api";
import { portsCompatible } from "./ports";

export type VNodeData = {
  type: string;
  params: Record<string, unknown>;
  ui?: Record<string, unknown>;
  issues: Issue[];
  readOnly?: boolean;
};
export type VNode = Node<VNodeData, "vnode">;

export function edgeId(e: { source: string; sourceHandle?: string | null; target: string; targetHandle?: string | null }): string {
  return `${e.source}.${e.sourceHandle ?? ""}->${e.target}.${e.targetHandle ?? ""}`;
}

export function graphToFlow(graph: Graph): { nodes: VNode[]; edges: Edge[] } {
  const nodes: VNode[] = graph.nodes.map((n, i) => ({
    id: n.id,
    type: "vnode",
    position: n.position ?? { x: i * 240, y: 0 },
    data: { type: n.type, params: n.params ?? {}, ui: n.ui, issues: [] },
  }));
  const edges: Edge[] = graph.edges.map((e) => {
    const edge = { source: e.source, sourceHandle: e.source_port, target: e.target, targetHandle: e.target_port };
    return { ...edge, id: edgeId(edge) };
  });
  return { nodes, edges };
}

export function flowToGraph(name: string, nodes: VNode[], edges: Edge[], ui?: Record<string, unknown>): Graph {
  const graph: Graph = {
    schema_version: 1,
    name,
    nodes: nodes.map((n): GraphNode => {
      const out: GraphNode = {
        id: n.id,
        type: n.data.type,
        params: n.data.params,
        position: { x: Math.round(n.position.x), y: Math.round(n.position.y) },
      };
      if (n.data.ui && Object.keys(n.data.ui).length) out.ui = n.data.ui;
      return out;
    }),
    edges: edges.map((e) => ({ source: e.source, source_port: e.sourceHandle ?? "", target: e.target, target_port: e.targetHandle ?? "" })),
  };
  if (ui && Object.keys(ui).length) graph.ui = ui;
  return graph;
}

/** A node id from the type's last segment, unique among `taken`, matching ^[A-Za-z0-9_-]{1,64}$. */
export function uniqueNodeId(type: string, taken: Iterable<string>): string {
  const used = new Set(taken);
  const base = (type.split(".").at(-1) ?? "node").replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 56) || "node";
  if (!used.has(base)) return base;
  for (let i = 2; ; i++) {
    const id = `${base}_${i}`;
    if (!used.has(id)) return id;
  }
}

export type Wire = { source: string; sourceHandle: string | null; target: string; targetHandle: string | null };

/** Why a wire is refused, or null when allowed. Same rules as backend compile_graph for a single edge. */
export function wireProblem(
  wire: Wire,
  nodeTypeOf: (id: string) => NodeType | undefined,
  edges: { target: string; targetHandle?: string | null }[],
): string | null {
  if (wire.source === wire.target) return "A node cannot feed itself";
  const src = nodeTypeOf(wire.source)?.outputs.find((p) => p.name === wire.sourceHandle);
  const dst = nodeTypeOf(wire.target)?.inputs.find((p) => p.name === wire.targetHandle);
  if (!src || !dst) return "Unknown port";
  if (!portsCompatible(src.type, dst.type)) return `${src.type} cannot feed ${dst.type}`;
  if (edges.some((e) => e.target === wire.target && e.targetHandle === wire.targetHandle)) return "Input already wired";
  return null;
}

/** Attach issues to nodes by node_id; returns graph-level issues (null or unknown node). */
export function applyIssues(nodes: VNode[], issues: Issue[]): { nodes: VNode[]; graphIssues: Issue[] } {
  const ids = new Set(nodes.map((n) => n.id));
  const byNode = new Map<string, Issue[]>();
  const graphIssues: Issue[] = [];
  for (const issue of issues) {
    if (issue.node_id && ids.has(issue.node_id)) byNode.set(issue.node_id, [...(byNode.get(issue.node_id) ?? []), issue]);
    else graphIssues.push(issue);
  }
  return { nodes: nodes.map((n) => ({ ...n, data: { ...n.data, issues: byNode.get(n.id) ?? [] } })), graphIssues };
}
