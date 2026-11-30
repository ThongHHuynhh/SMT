import type { Edge } from "@xyflow/react";
import { useMemo } from "react";
import type { NodeType } from "../api";
import type { VNode } from "../lib/graphFlow";
import { portColor } from "../lib/ports";

/** Colour each wire by its source port type. */
export function useEdgeColors(edges: Edge[], nodes: VNode[], byType: Map<string, NodeType>): Edge[] {
  return useMemo(() => {
    const typeOf = new Map(nodes.map((n) => [n.id, n.data.type]));
    return edges.map((e) => {
      const port = byType.get(typeOf.get(e.source) ?? "")?.outputs.find((p) => p.name === e.sourceHandle);
      const color = port ? portColor(port.type) : "var(--muted)";
      return { ...e, style: { stroke: color, strokeWidth: e.selected ? 3 : 2 } };
    });
  }, [edges, nodes, byType]);
}
