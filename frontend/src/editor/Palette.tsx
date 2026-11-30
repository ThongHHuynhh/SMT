// Node palette from GET /nodes, grouped by stage. Drag onto the canvas or click to add.
import type { Catalog, NodeType } from "../api";
import { SectionTitle } from "../components/ui";
import { portColor } from "../lib/ports";

export const DRAG_MIME = "application/x-vi-node";

/** Model nodes (type "model.*") wrap a swappable ML model. */
export const isModel = (type: string) => type.startsWith("model.");

export function ModelBadge() {
  return (
    <span className="shrink-0 rounded-md border border-accent px-1 text-[10px] leading-4 text-accent" title="Model node: swap the model by replacing this node">
      model
    </span>
  );
}

function tip(n: NodeType): string {
  const ports = [...n.inputs.map((p) => `in ${p.name}: ${p.type}`), ...n.outputs.map((p) => `out ${p.name}: ${p.type}`)];
  return [n.title, n.description, ...ports, n.deprecated ? "Deprecated" : ""].filter(Boolean).join("\n");
}

export function Palette({ catalog, onAdd }: { catalog: Catalog; onAdd: (type: string) => void }) {
  return (
    <div className="min-h-0 flex-1 overflow-y-auto pb-2" data-testid="palette">
      {catalog.stages.map((stage) => {
        const nodes = catalog.nodes.filter((n) => n.stage === stage && !n.deprecated);
        if (!nodes.length) return null;
        return (
          <div key={stage}>
            <SectionTitle>{stage}</SectionTitle>
            {nodes.map((n) => (
              <button
                key={n.type}
                type="button"
                draggable
                onDragStart={(e) => {
                  e.dataTransfer.setData(DRAG_MIME, n.type);
                  e.dataTransfer.effectAllowed = "move";
                }}
                onClick={() => onAdd(n.type)}
                title={tip(n)}
                className="mx-2 mb-1 flex w-[calc(100%-16px)] cursor-grab flex-col rounded-lg border border-line bg-panel px-2 py-1 text-left hover:border-accent"
              >
                <span className="flex w-full items-center gap-1">
                  <span className="truncate font-medium">{n.title}</span>
                  {isModel(n.type) && <ModelBadge />}
                  <span className="ml-auto flex gap-0.5">
                    {[...n.inputs, ...n.outputs].map((p, i) => (
                      <span key={i} className="inline-block h-2 w-2 rounded-full" style={{ background: portColor(p.type) }} />
                    ))}
                  </span>
                </span>
                <span className="w-full truncate text-[11px] text-muted">{n.description}</span>
              </button>
            ))}
          </div>
        );
      })}
    </div>
  );
}
