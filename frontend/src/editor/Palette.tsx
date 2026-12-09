// Node palette from GET /nodes: a search box and collapsible categories. Drag a node onto the
// canvas or click it to add.
import { useMemo, useState } from "react";
import type { Catalog, NodeType } from "../api";
import { NodeIcon } from "./nodeIcons";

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

/** Palette categories, in the order a workflow is usually built; first match wins. */
export const CATEGORIES: { name: string; types: string[] }[] = [
  { name: "Camera & pictures", types: ["input.window", "input.media", "input.observations", "preprocess.roi_crop", "select.continuous_window", "select.evidence_window", "select.event_crops", "inference.motion"] },
  { name: "Vision", types: ["inference.vision_task", "inference.raw_prompt", "logic.map_observation", "inference.check_condition", "inference.observe_state", "inference.observe_actions", "inference.measure_scene", "inference.observe", "inference.ask_image", "logic.validate_observations", "logic.answers_to_observations", "logic.answer_events"] },
  { name: "Objects & people", types: ["inference.detect", "select.detection_points", "inference.image_embed", "logic.match_examples", "inference.pose", "select.pose_points", "logic.zones", "logic.contact"] },
  { name: "States & actions", types: ["logic.stabilize_state", "logic.state_events", "logic.track_occurrences", "logic.finalize_occurrences"] },
  { name: "Several cameras", types: ["logic.associate_entity", "logic.merge_observations", "logic.fuse_evidence"] },
  { name: "Rules & timing", types: ["logic.counter", "logic.timer", "logic.idle", "logic.threshold", "logic.gate", "logic.rule", "logic.schedule", "logic.event_on_change", "logic.merge_events", "logic.correlate_events"] },
  { name: "Procedures", types: ["logic.process", "logic.step_events", "inference.video_embed", "inference.match_action", "logic.action_events"] },
  { name: "Results", types: ["result.probe", "result.event_manager", "result.event_store", "result.store_records"] },
];
const OTHER = "Other";
const STORE_KEY = "vi-palette-closed";

/** Nodes grouped by category (unknown types fall into "Other"), in category order. */
export function groupNodes(nodes: NodeType[]): { name: string; nodes: NodeType[] }[] {
  const byType = new Map(nodes.map((n) => [n.type, n]));
  const placed = new Set<string>();
  const groups = CATEGORIES.map((c) => ({
    name: c.name,
    nodes: c.types.flatMap((t) => {
      const n = byType.get(t);
      if (!n || placed.has(t)) return [];
      placed.add(t);
      return [n];
    }),
  }));
  groups.push({ name: OTHER, nodes: nodes.filter((n) => !placed.has(n.type)) });
  return groups.filter((g) => g.nodes.length > 0);
}

export function matches(n: NodeType, query: string): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  return [n.title, n.description, n.type].some((s) => s.toLowerCase().includes(q));
}

function tip(n: NodeType): string {
  const ports = [...n.inputs.map((p) => `in ${p.name}: ${p.type}`), ...n.outputs.map((p) => `out ${p.name}: ${p.type}`)];
  return [n.title, n.description, ...ports].filter(Boolean).join("\n");
}

function readClosed(): Set<string> {
  try {
    return new Set(JSON.parse(localStorage.getItem(STORE_KEY) ?? "[]") as string[]);
  } catch {
    return new Set();
  }
}

export function Palette({ catalog, onAdd }: { catalog: Catalog; onAdd: (type: string) => void }) {
  const [query, setQuery] = useState("");
  const [closed, setClosed] = useState<Set<string>>(readClosed);
  const groups = useMemo(() => groupNodes(catalog.nodes.filter((n) => !n.deprecated)), [catalog]);
  const searching = query.trim() !== "";
  const toggle = (name: string) => setClosed((cur) => {
    const next = new Set(cur);
    if (next.has(name)) next.delete(name);
    else next.add(name);
    localStorage.setItem(STORE_KEY, JSON.stringify([...next]));
    return next;
  });
  const shown = groups.map((g) => ({ ...g, nodes: g.nodes.filter((n) => matches(n, query)) })).filter((g) => g.nodes.length > 0);

  return (
    <div className="flex min-h-0 flex-1 flex-col" data-testid="palette">
      <div className="shrink-0 px-2 py-2">
        <input className="field w-full" type="search" placeholder="Search nodes" value={query} aria-label="Search nodes"
          title="Name, description or type" onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Escape") setQuery(""); }} />
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto pb-2">
        {shown.length === 0 && <div className="px-3 text-xs text-muted">No node matches</div>}
        {shown.map((g) => {
          const open = searching || !closed.has(g.name);
          return (
            <div key={g.name} data-testid="palette-group">
              <button type="button" onClick={() => toggle(g.name)} aria-expanded={open} disabled={searching}
                className="flex h-8 w-full items-center gap-1 px-3 text-left text-[11px] font-semibold uppercase tracking-wide text-muted hover:text-fg disabled:cursor-default">
                <span className="w-3 text-[10px]">{open ? "▾" : "▸"}</span>
                <span className="truncate">{g.name}</span>
                <span className="ml-auto font-normal tabular-nums">{g.nodes.length}</span>
              </button>
              {open && g.nodes.map((n) => (
                <button key={n.type} type="button" draggable data-testid="palette-node"
                  onDragStart={(e) => {
                    e.dataTransfer.setData(DRAG_MIME, n.type);
                    e.dataTransfer.effectAllowed = "move";
                  }}
                  onClick={() => onAdd(n.type)} title={tip(n)}
                  className="mx-2 mb-1 flex w-[calc(100%-16px)] cursor-grab items-center gap-2 rounded-lg border border-line bg-panel px-2 py-1 text-left hover:border-accent">
                  <NodeIcon type={n.type} stage={n.stage} className="text-accent" />
                  <span className="flex min-w-0 flex-1 flex-col">
                    <span className="flex w-full items-center gap-1">
                      <span className="truncate font-medium">{n.title}</span>
                      {isModel(n.type) && <ModelBadge />}
                    </span>
                    <span className="w-full truncate text-[11px] text-muted">{n.description}</span>
                  </span>
                </button>
              ))}
            </div>
          );
        })}
      </div>
    </div>
  );
}
