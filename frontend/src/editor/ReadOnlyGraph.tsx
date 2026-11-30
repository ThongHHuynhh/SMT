// A graph drawn on the canvas without editing (deployments page).
import { Background, BackgroundVariant, Controls, ReactFlow, ReactFlowProvider } from "@xyflow/react";
import { useMemo } from "react";
import type { Graph } from "../api";
import { useCatalog } from "../catalog";
import { graphToFlow } from "../lib/graphFlow";
import { nodeTypes } from "./NodeCard";
import { useEdgeColors } from "./edgeColors";

export function ReadOnlyGraph({ graph }: { graph: Graph }) {
  const flow = useMemo(() => {
    const f = graphToFlow(graph);
    return { nodes: f.nodes.map((n) => ({ ...n, data: { ...n.data, readOnly: true } })), edges: f.edges };
  }, [graph]);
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
