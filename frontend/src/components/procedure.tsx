// Where each Process recipe of the deployed graph stands: steps of the open cycle, the next
// step, the last deviation and products done. Same size whatever the state.
import type { Graph, ProcedureView } from "../api";
import { SectionTitle } from "./ui";

type Recipe = { node: string; name: string; steps: { id: string; optional: boolean }[] };

/** Process recipe nodes of a graph, with their steps from the params. */
export function recipesOf(graph: Graph | undefined): Recipe[] {
  return (graph?.nodes ?? []).filter((n) => n.type === "logic.process").map((n) => {
    const steps = Array.isArray(n.params.steps) ? n.params.steps : [];
    return {
      node: n.id,
      name: typeof n.params.name === "string" ? n.params.name : "process",
      steps: steps.filter((s): s is { id: string; optional?: boolean } => typeof s === "object" && s !== null && typeof (s as { id?: unknown }).id === "string")
        .map((s) => ({ id: s.id, optional: Boolean(s.optional) })),
    };
  });
}

export function deviationText(d: NonNullable<ProcedureView["last_deviation"]>): string {
  switch (d.category) {
    case "possible_missing_step": return `missed ${d.expected ?? "?"}`;
    case "unexpected_action": return `unexpected ${d.observed ?? "?"}${d.expected ? `, expected ${d.expected}` : ""}`;
    case "rework_detected": return `repeated ${d.observed ?? "?"}`;
    case "process_interrupted": return `stopped before ${d.expected ?? "?"}`;
    default: return d.category;
  }
}

function ago(seconds: number): string {
  if (seconds < 60) return `${Math.max(0, Math.round(seconds))} s ago`;
  if (seconds < 3600) return `${Math.round(seconds / 60)} min ago`;
  return `${Math.round(seconds / 3600)} h ago`;
}

type StepState = "done" | "current" | "missing" | "todo";
const CHIP: Record<StepState, string> = {
  done: "border-transparent bg-raised text-ok",
  current: "border-accent bg-accent text-accent-fg",
  missing: "border-danger text-danger",
  todo: "border-line text-muted",
};
const MARK: Record<StepState, string> = { done: "✓", current: "●", missing: "✗", todo: "○" };

export function ProcedurePanel({ recipe, view, now }: { recipe: Recipe; view: ProcedureView | undefined; now: number }) {
  const cycle = view?.cycles[0];
  const steps = view?.steps ?? recipe.steps;
  const state = (id: string): StepState =>
    !cycle ? "todo" : id === cycle.current ? "current" : cycle.missing.includes(id) ? "missing" : cycle.done.includes(id) ? "done" : "todo";
  const next = view ? (cycle ? cycle.next : view.next) : null;
  const last = view?.last_deviation ?? null;
  return (
    <div data-testid="procedure-panel">
      <SectionTitle right={
        <span className="font-normal tracking-normal normal-case" title="Products completed since start · of them without a deviation">
          {view ? `${view.completed} done · ${view.verified} OK` : "–"}
        </span>}>
        <span title={`Process recipe node ${recipe.node}`}>{view?.recipe ?? recipe.name}</span>
      </SectionTitle>
      <div className="flex flex-col gap-1 px-3 pb-3 text-xs">
        <div className="flex h-7 items-center gap-1 overflow-x-auto" data-testid="procedure-steps"
          title={cycle ? `Cycle ${cycle.cycle_id}` : "No cycle open"}>
          {steps.map((s) => {
            const st = state(s.id);
            return (
              <span key={s.id} className={`inline-flex h-6 shrink-0 items-center gap-1 rounded-md border px-1.5 ${CHIP[st]}`}
                title={`${s.id}: ${st}${s.optional ? " (optional)" : ""}`}>
                <span aria-hidden>{MARK[st]}</span>{s.id}
              </span>
            );
          })}
        </div>
        <div className="grid h-6 grid-cols-[48px_minmax(0,1fr)] items-center">
          <span className="text-muted" title="Next required step">Next</span>
          <span className="truncate font-medium" data-testid="procedure-next">{next ?? "–"}</span>
        </div>
        <div className="grid h-6 grid-cols-[48px_minmax(0,1fr)] items-center">
          <span className="text-muted" title="Last deviation of this recipe">Last</span>
          <span className={`truncate ${last ? "text-danger" : ""}`} data-testid="procedure-last"
            title={last ? `${last.category} · camera ${last.camera_id} · source time ${last.ts.toFixed(1)} s` : undefined}>
            {last ? `${deviationText(last)} · ${ago(now - last.ts)}` : "–"}
          </span>
        </div>
      </div>
    </div>
  );
}
