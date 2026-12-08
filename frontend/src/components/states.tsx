// Confirmed states (Confirm state nodes) and open inspections (Correlate events) on the Live
// page: one fixed-height row per item, why in the tooltip.
import type { AsyncNodeStats } from "../api";
import { SectionTitle } from "./ui";

type StateRow = {
  monitor_id: string; entity_id: string; predicate: string; state: unknown; known: boolean;
  candidate: unknown; progress: number; needed: number; decisions: string[]; synthetic?: boolean;
  expires_ts?: number | null;
};
type StatesView = { kind: "states"; states: StateRow[] };
type InspectionsView = { kind: "inspections"; open: { inspection_id: string; entity_id: string; deadline_ts: number }[]; late: number };
type WindowsView = { kind: "windows"; made: number; sent: number; waiting: number; dropped: number; skipped_s: number };
type ActionsView = { kind: "occurrences"; live: { occurrence_id: string; action: string; status: string; completed_windows: number; ambiguous: boolean }[]; fenced: number };

const ofKind = <T,>(kind: string) => (v: unknown): v is T =>
  typeof v === "object" && v !== null && (v as { kind?: unknown }).kind === kind;

function word(v: unknown): string {
  if (v === true) return "yes";
  if (v === false) return "no";
  return v === null || v === undefined ? "?" : String(v);
}

function isStates(v: unknown): v is StatesView {
  return typeof v === "object" && v !== null && (v as { kind?: unknown }).kind === "states";
}

function isInspections(v: unknown): v is InspectionsView {
  return typeof v === "object" && v !== null && (v as { kind?: unknown }).kind === "inspections";
}

/** Rows of every state and inspection view; nothing (no space) when the graph has none. */
export function StatesPanel({ views }: { views: Record<string, unknown> }) {
  const states = Object.values(views).filter(isStates).flatMap((v) => v.states);
  const inspections = Object.values(views).filter(isInspections);
  const windows = Object.values(views).filter(ofKind<WindowsView>("windows"));
  const actions = Object.values(views).filter(ofKind<ActionsView>("occurrences")).flatMap((v) => v.live);
  if (states.length === 0 && inspections.length === 0 && windows.length === 0 && actions.length === 0) return null;
  return (
    <>
      <SectionTitle>States</SectionTitle>
      <div className="flex flex-col gap-1 px-3 pb-3" data-testid="live-states">
        {states.map((s) => {
          const tip = [`${s.monitor_id} · ${s.entity_id} · ${s.predicate}`, ...s.decisions.slice(-6)].join("\n");
          return (
            <div key={`${s.monitor_id}|${s.entity_id}|${s.predicate}`} className="flex h-8 items-center gap-2 rounded-md bg-raised px-2 text-xs" title={tip} data-testid="state-row">
              <span className="min-w-0 flex-1 truncate text-muted">{s.entity_id} · {s.predicate}</span>
              <span className={`w-10 text-right font-semibold ${s.known ? "" : "text-warn"}`}>{s.known ? word(s.state) : "?"}</span>
              <span className="w-16 truncate text-right tabular-nums text-muted" title="Candidate value and agreeing answers so far">
                {s.needed ? `${word(s.candidate)} ${s.progress}/${s.needed}` : ""}
              </span>
            </div>
          );
        })}
        {windows.map((w, i) => (
          <div key={`w${i}`} className="flex h-8 items-center justify-between rounded-md bg-raised px-2 text-xs" data-testid="windows-row"
            title={`windows made ${w.made} · sent to the model ${w.sent} · waiting ${w.waiting} · not analysed ${w.dropped} (${w.skipped_s} s)`}>
            <span className="text-muted">Windows</span>
            <span className={`tabular-nums ${w.dropped ? "text-warn" : ""}`}>{w.sent} sent · {w.dropped} skipped</span>
          </div>
        ))}
        {actions.slice(-4).map((a) => (
          <div key={a.occurrence_id} className="flex h-8 items-center gap-2 rounded-md bg-raised px-2 text-xs" data-testid="action-row"
            title={`${a.occurrence_id}${a.ambiguous ? " · ambiguous" : ""}`}>
            <span className="min-w-0 flex-1 truncate text-muted">{a.action}</span>
            <span className={a.ambiguous ? "text-warn" : ""}>{a.status}</span>
            <span className="w-8 text-right tabular-nums text-muted" title="Distinct confirmations">{a.completed_windows}</span>
          </div>
        ))}
        {inspections.map((v, i) => (
          <div key={i} className="flex h-8 items-center justify-between rounded-md bg-raised px-2 text-xs"
            title={[...v.open.map((o) => `${o.entity_id} · due ${o.deadline_ts.toFixed(1)}`), v.late ? `${v.late} late answers ignored` : ""].filter(Boolean).join("\n")}>
            <span className="text-muted">Inspections open</span>
            <span className="font-semibold tabular-nums">{v.open.length}</span>
          </div>
        ))}
      </div>
    </>
  );
}

/** One line for the vision-model queues: waiting jobs, oldest wait, run time, refused. */
export function queueText(stats: Record<string, AsyncNodeStats> | undefined): string {
  const all = Object.values(stats ?? {});
  if (all.length === 0) return "–";
  const pending = all.reduce((n, s) => n + s.pending, 0);
  const oldest = Math.max(0, ...all.map((s) => s.oldest_age_s ?? 0));
  const run = Math.max(0, ...all.map((s) => s.run_s_p50 ?? 0));
  const refused = all.reduce((n, s) => n + s.rejected + s.timeouts, 0);
  return `${pending} waiting${pending ? ` · ${oldest.toFixed(1)} s` : ""} · ${run.toFixed(1)} s/answer${refused ? ` · ${refused} refused` : ""}`;
}

export function modelsText(models: Record<string, string> | undefined): string {
  const all = Object.values(models ?? {});
  if (all.length === 0) return "–";
  const errors = all.filter((m) => m.startsWith("error")).length;
  const loading = all.filter((m) => m === "loading").length;
  if (errors) return `${errors} failed`;
  return loading ? `loading ${loading} of ${all.length}` : "ready";
}
