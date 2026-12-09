// A graph drawn on the canvas without editing (deployments page, Live → Workflow). With
// onSelect, clicking a node picks it (the pane clears it); dim fades nodes (another camera).
import { Background, BackgroundVariant, Controls, ReactFlow, ReactFlowProvider } from "@xyflow/react";
import { useMemo } from "react";
import type { Graph } from "../api";
import { useCatalog } from "../catalog";
import { graphToFlow } from "../lib/graphFlow";
import { nodeTypes } from "./NodeCard";
import { useEdgeColors } from "./edgeColors";

export function ReadOnlyGraph({ graph, selected = null, onSelect, dim }: {
  graph: Graph; selected?: string | null; onSelect?: (id: string | null) => void; dim?: Set<string>;
}) {
  const base = useMemo(() => graphToFlow(graph), [graph]);
  const flow = useMemo(() => ({
    nodes: base.nodes.map((n) => ({
      ...n, data: { ...n.data, readOnly: true }, selected: n.id === selected,
      style: dim?.has(n.id) ? { opacity: 0.35 } : undefined,
    })),
    edges: base.edges,
  }), [base, selected, dim]);
  const { byType } = useCatalog();
  const edges = useEdgeColors(flow.edges, flow.nodes, byType);
  return (
    <ReactFlowProvider>
      <ReactFlow
        key={JSON.stringify(graph)}
        nodes={flow.nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        nodesDraggable={false}
        nodesConnectable={false}
        elementsSelectable={false}
        onNodeClick={onSelect ? (_, n) => onSelect(n.id) : undefined}
        onPaneClick={onSelect ? () => onSelect(null) : undefined}
        deleteKeyCode={null}
        fitView
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={16} color="var(--canvas-dot)" />
        <Controls showInteractive={false} />
      </ReactFlow>
    </ReactFlowProvider>
  );
}
