// Canvas node: title, monitor group, typed port handles, issue outline. The id is internal
// (fixed when the node is added) and shows only in the inspector's Details.
import { Handle, Position, useEdges, type NodeProps } from "@xyflow/react";
import { memo } from "react";
import type { Port } from "../api";
import { useCatalog } from "../catalog";
import type { VNode } from "../lib/graphFlow";
import { portColor } from "../lib/ports";
import { NodeIcon } from "./nodeIcons";
import { isModel, ModelBadge } from "./Palette";
import { NodePeek, ProbePanel, StatusLight, useRunView } from "./runView";

function PortRow({ port, side, connectable }: { port: Port; side: "in" | "out"; connectable: boolean }) {
  const color = portColor(port.type);
  const tip = `${port.name}: ${port.type}${port.required ? "" : " (optional)"}${port.description ? `\n${port.description}` : ""}`;
  return (
    <div className={`relative flex h-6 items-center px-3 text-xs ${side === "out" ? "justify-end" : ""}`} title={tip}>
      <span className="truncate text-muted">{port.name}</span>
      <Handle
        type={side === "in" ? "target" : "source"}
        position={side === "in" ? Position.Left : Position.Right}
        id={port.name}
        isConnectable={connectable}
        style={{ background: color, width: 10, height: 10 }}
      />
    </div>
  );
}

const GROUP_COLORS = ["#7c3aed", "#0891b2", "#c2410c", "#15803d", "#be185d", "#4d7c0f", "#1d4ed8", "#a16207"];

/** A steady colour per monitor name, so its nodes read as one group. */
function groupColor(name: string): string {
  let h = 0;
  for (const c of name) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return GROUP_COLORS[h % GROUP_COLORS.length]!;
}

export const NodeCard = memo(function NodeCard({ id, data, selected }: NodeProps<VNode>) {
  const { byType } = useCatalog();
  const edges = useEdges();
  const { run, expanded, toggle } = useRunView();
  const ran = run?.nodes[id];
  const probe = data.type === "result.probe";
  const open = expanded.has(id);
  const spec = byType.get(data.type);
  const connectable = !data.readOnly;
  // Unknown type: show the ports its wires use so they still render.
  const inputs: Port[] =
    spec?.inputs ??
    [...new Set(edges.filter((e) => e.target === id).map((e) => e.targetHandle ?? ""))].map((name) => ({ name, type: "any", required: false, description: "" }));
  const outputs: Port[] =
    spec?.outputs ??
    [...new Set(edges.filter((e) => e.source === id).map((e) => e.sourceHandle ?? ""))].map((name) => ({ name, type: "any", required: false, description: "" }));
  const errors = data.issues.filter((i) => i.severity === "error");
  const warnings = data.issues.filter((i) => i.severity === "warning");
  const outline = errors.length ? "border-danger ring-2 ring-danger/40" : warnings.length ? "border-warn" : selected ? "border-accent ring-2 ring-accent/30" : "border-line";
  const rows = Math.max(inputs.length, outputs.length);

  return (
    <div className={`w-[224px] rounded-lg border bg-panel text-fg shadow-sm ${outline}`} data-testid={`node-${id}`}>
      <div className="flex h-10 items-center gap-2 border-b border-line px-3" title={spec?.description ?? "Unknown node type"}>
        <NodeIcon type={data.type} stage={spec?.stage} size={20} className="text-accent" />
        <span className="min-w-0 truncate text-[15px] font-medium">{spec?.title ?? data.type}</span>
        {isModel(data.type) && <ModelBadge />}
        {spec?.side_effect === "external" && (
          <span className="text-[10px] text-warn" title="Writes outside the run; skipped in preview">
            ext
          </span>
        )}
        {spec?.deprecated && (
          <span className="text-[10px] text-warn" title="Deprecated">
            old
          </span>
        )}
        {!spec && <span className="text-[10px] text-danger">unknown</span>}
        <span className="ml-auto" />
        <StatusLight node={ran} />
        {!probe && (
          <button type="button" className="nodrag -mr-1 flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-muted hover:bg-raised hover:text-fg"
            onClick={() => toggle(id)} aria-expanded={open} title={open ? "Hide what passes here" : "Show what passes here"} data-testid={`expand-${id}`}>
            {open ? "▾" : "▸"}
          </button>
        )}
        {data.issues.length > 0 && (
          // Fixed-size badge so validation never changes the node's size; messages in the tooltip.
          <span
            data-testid="node-issue"
            role="img"
            aria-label={`${data.issues.length} issue${data.issues.length > 1 ? "s" : ""}`}
            title={data.issues.map((i) => `${i.severity}: ${i.message}`).join("\n")}
            className={`flex h-4 min-w-4 shrink-0 items-center justify-center rounded-full px-1 text-[10px] font-bold text-white ${errors.length ? "bg-danger" : "bg-warn"}`}
          >
            {data.issues.length}
          </span>
        )}
      </div>
      {typeof data.ui?.group === "string" && (
        <div className="flex h-5 items-center px-3 pt-1 text-[11px]">
          <span className="max-w-full truncate rounded px-1 text-white" style={{ background: groupColor(data.ui.group) }}
            title={`Monitor ${data.ui.group}`} data-testid="node-group">{data.ui.group}</span>
        </div>
      )}
      <div className="grid grid-cols-2 py-1">
        {Array.from({ length: rows }, (_, i) => (
          <div key={i} className="contents">
            {inputs[i] ? <PortRow port={inputs[i]} side="in" connectable={connectable} /> : <div />}
            {outputs[i] ? <PortRow port={outputs[i]} side="out" connectable={connectable} /> : <div />}
          </div>
        ))}
      </div>
      {probe && <ProbePanel id={id} node={ran} seq={run?.seq ?? 0} />}
      {!probe && open && <NodePeek id={id} node={ran} seq={run?.seq ?? 0} />}
    </div>
  );
});

export const nodeTypes = { vnode: NodeCard };
