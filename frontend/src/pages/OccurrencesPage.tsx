// Actions followed across windows: counted (confirmed) and uncertain ones, the exact evidence
// sent to the model, its raw and read answers, why it was decided so, and corrections kept as
// numbered revisions.
import { useCallback, useEffect, useRef, useState } from "react";
import { api, errorText, type Occurrence, type OccurrenceDetail, type OccurrenceStatus } from "../api";
import { PageBar } from "../components/subtabs";
import { Button, fmtDate, StatusLine, Toggle, type Tone } from "../components/ui";
import { Latest } from "../lib/async";

const FILTERS: { key: OccurrenceStatus | ""; label: string; tip: string }[] = [
  { key: "confirmed", label: "Counted", tip: "Confirmed: counted once" },
  { key: "uncertain", label: "Uncertain", tip: "Seen, not confirmed or ambiguous: not counted" },
  { key: "expired", label: "Incomplete", tip: "Started, never completed" },
  { key: "interrupted", label: "Interrupted", tip: "The camera restarted while it was open" },
  { key: "rejected", label: "Rejected", tip: "A person said it was not this action" },
  { key: "", label: "All", tip: "Every decided action" },
];
const TEXT: Record<OccurrenceStatus, string> = {
  confirmed: "text-ok", uncertain: "text-warn", expired: "text-muted", interrupted: "text-warn", rejected: "text-danger",
};
const CORRECTIONS = ["confirmed", "rejected", "uncertain"] as const;

/** A camera time: wall-clock time of day for live cameras, seconds into a recording otherwise. */
export function camTime(v: number | null | undefined): string {
  if (v === null || v === undefined) return "–";
  if (v > 1e9) return new Date(v * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", fractionalSecondDigits: 1, hour12: false } as Intl.DateTimeFormatOptions);
  return `${v.toFixed(1)} s`;
}
const secs = camTime;

function tip(o: Occurrence): string {
  const p = o.record.provenance ?? {};
  return [`occurrence ${o.occurrence_id}`, o.reason, `task ${p.task_version ?? "–"} · model ${p.model_id ?? "–"}`,
    `graph ${p.graph_hash?.slice(0, 12) ?? "–"}`, o.synthetic ? "synthetic (test fixture)" : ""].filter(Boolean).join("\n");
}

export function OccurrencesPage() {
  const [rows, setRows] = useState<Occurrence[] | null>(null);
  const [filter, setFilter] = useState<OccurrenceStatus | "">("confirmed");
  const [auto, setAuto] = useState(true);
  const [open, setOpen] = useState<string | null>(null);
  const [line, setLine] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const requests = useRef(new Latest());

  const load = useCallback(async () => {
    const token = requests.current.next();
    try {
      const r = await api.occurrences(filter);
      if (!requests.current.isCurrent(token)) return;
      setRows(r);
      setLine({ text: `${r.length} actions · ${new Date().toLocaleTimeString()}`, tone: "muted" });
    } catch (e) {
      if (!requests.current.isCurrent(token)) return;
      setRows([]);
      setLine({ text: `Actions: ${errorText(e)}`, tone: "danger" });
    }
  }, [filter]);
  useEffect(() => { void load(); }, [load]);
  useEffect(() => {
    if (!auto) return;
    const t = setInterval(() => void load(), 5000);
    return () => clearInterval(t);
  }, [auto, load]);

  return (
    <>
      <PageBar>
        <div className="inline-flex shrink-0 overflow-hidden rounded-lg border border-line" role="group" aria-label="Status" data-testid="occurrence-filter">
          {FILTERS.map((f, i) => (
            <button key={f.label} type="button" title={f.tip} aria-pressed={filter === f.key} onClick={() => setFilter(f.key)}
              className={`h-7 w-20 text-xs ${i ? "border-l border-line" : ""} ${filter === f.key ? "bg-accent text-accent-fg" : "bg-panel hover:bg-raised"}`}>{f.label}</button>
          ))}
        </div>
        <div className="flex-1" />
        <Toggle checked={auto} onChange={setAuto} label="Auto" title="Refresh every 5 s" />
        <Button onClick={() => void load()}>Refresh</Button>
      </PageBar>
      <div className="min-h-0 flex-1 overflow-auto bg-panel" data-testid="occurrences-table">
        <table className="w-full table-fixed text-xs">
          <thead className="sticky top-0 bg-panel text-left text-muted">
            <tr className="h-8 border-b border-line">
              <th className="w-44 px-2" title="When it was decided">Decided</th>
              <th className="px-2" title="Action · where">Action</th>
              <th className="w-24 px-2" title="Current status (after corrections)">Status</th>
              <th className="w-24 px-2" title="Distinct confirmations · cameras">Seen</th>
              <th className="w-20 px-2" title="Time of completion on the camera clock">At</th>
              <th className="w-12 px-2 text-right" title="Corrections">Rev</th>
              <th className="w-20 px-2" />
            </tr>
          </thead>
          <tbody>
            {rows === null && <tr className="h-8"><td colSpan={7} className="px-2 text-muted">Loading…</td></tr>}
            {rows?.length === 0 && <tr className="h-8"><td colSpan={7} className="px-2 text-muted">No actions</td></tr>}
            {rows?.map((o) => (
              <tr key={o.occurrence_id} className="h-8 border-b border-line" title={tip(o)} data-testid="occurrence-row">
                <td className="truncate px-2">{fmtDate(o.recorded_at)}</td>
                <td className="truncate px-2">{o.action} · {o.entity_id}</td>
                <td className={`truncate px-2 ${TEXT[o.status]}`}>{o.status}{o.status !== o.machine_status ? " *" : ""}</td>
                <td className="truncate px-2 tabular-nums">{o.record.completed_windows ?? 0} · {(o.record.cameras ?? []).length}</td>
                <td className="truncate px-2 tabular-nums">{secs(o.completed_ts ?? o.first_ts)}</td>
                <td className="px-2 text-right tabular-nums">{o.revision}</td>
                <td className="px-2"><div className="flex justify-end"><Button small className="w-16" onClick={() => setOpen(o.occurrence_id)} title="Evidence and correction">Review</Button></div></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <StatusLine text={line.text} tone={line.tone} />
      {open && <ReviewDialog id={open} onClose={() => setOpen(null)} onSaved={() => void load()} />}
    </>
  );
}

function ReviewDialog({ id, onClose, onSaved }: { id: string; onClose: () => void; onSaved: () => void }) {
  const [detail, setDetail] = useState<OccurrenceDetail | null>(null);
  const [status, setStatus] = useState<(typeof CORRECTIONS)[number]>("confirmed");
  const [reason, setReason] = useState("");
  const [reviewer, setReviewer] = useState(() => localStorage.getItem("vi-reviewer") ?? "");
  const [line, setLine] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      const d = await api.occurrence(id);
      setDetail(d);
      setStatus(d.status === "rejected" ? "rejected" : d.status === "confirmed" ? "confirmed" : "uncertain");
    } catch (e) {
      setLine({ text: errorText(e), tone: "danger" });
    }
  }, [id]);
  useEffect(() => { void load(); }, [load]);

  const save = async () => {
    if (!detail) return;
    setBusy(true);
    try {
      localStorage.setItem("vi-reviewer", reviewer);
      const d = await api.correctOccurrence(id, { status, reason, reviewer, base_revision: detail.revision });
      setDetail(d);
      setReason("");
      setLine({ text: `Saved as revision ${d.revision}`, tone: "ok" });
      onSaved();
    } catch (e) {
      setLine({ text: errorText(e), tone: "danger" });
      void load();
    } finally {
      setBusy(false);
    }
  };

  const prov = detail?.record.provenance ?? {};
  const prompt = detail?.observations.find((o) => o.prompt)?.prompt ?? "";
  const ready = Boolean(detail && reason.trim() && reviewer.trim() && !busy);
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60" onClick={onClose} data-testid="occurrence-dialog">
      <div className="flex h-[520px] w-[860px] max-w-[94vw] flex-col rounded-lg border border-line bg-panel" onClick={(e) => e.stopPropagation()}>
        <div className="flex h-10 shrink-0 items-center gap-2 border-b border-line px-3 text-xs">
          <span className="min-w-0 flex-1 truncate font-medium" title={detail?.occurrence_id}>
            {detail ? `${detail.action} · ${detail.entity_id} · ${secs(detail.first_ts)}–${secs(detail.last_ts)}` : "Loading…"}
          </span>
          {detail && <span className={TEXT[detail.status]} title={`Monitor said: ${detail.machine_status}`}>{detail.status}</span>}
          <Button small onClick={onClose}>Close</Button>
        </div>
        <div className="grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)_260px]">
          <div className="flex min-h-0 flex-col border-r border-line">
            <div className="shrink-0 truncate px-3 py-2 text-xs text-muted" title={detail?.reason}>{detail ? `Why: ${detail.reason || "–"}` : ""}</div>
            <div className="shrink-0 truncate px-3 pb-2 text-[11px] text-muted" data-testid="occurrence-versions"
              title={`task ${prov.task_version ?? "–"}\nmodel ${prov.model_id ?? "–"}\nprompt ${prov.prompt_version ?? "–"}\ngraph ${prov.graph_hash ?? "–"}`}>
              {`task ${prov.task_version ?? "–"} · model ${prov.model_id ?? "–"}`}
            </div>
            <details className="shrink-0 border-t border-line px-3 py-1 text-xs" data-testid="occurrence-prompt">
              <summary className="cursor-pointer text-muted">Prompt sent</summary>
              <pre className="max-h-24 overflow-y-auto whitespace-pre-wrap font-mono text-[11px]">{prompt || "–"}</pre>
            </details>
            <div className="min-h-0 flex-1 overflow-y-auto" data-testid="occurrence-evidence">
              <table className="w-full table-fixed text-xs">
                <thead className="sticky top-0 bg-panel text-left text-muted">
                  <tr className="h-7 border-y border-line">
                    <th className="w-16 px-3">Camera</th><th className="w-28 px-2" title="Frames the model cited (capture times)">Frames</th>
                    <th className="w-20 px-2">Phase</th><th className="w-40 px-2" title="Answer as it came">Raw</th><th className="px-2">Read as</th>
                  </tr>
                </thead>
                <tbody>
                  {detail?.observations.length === 0 && <tr className="h-7"><td colSpan={5} className="px-3 text-muted">No observations stored</td></tr>}
                  {detail?.observations.map((o) => (
                    <tr key={o.observation_id} className="h-7 border-b border-line"
                      title={[`window ${o.window_id ?? "–"}`, ...o.frames.map((f) => `${f.camera_id} ${f.ts.toFixed(2)} s region ${f.region.map((v) => v.toFixed(2)).join(",")}`)].join("\n")}>
                      <td className="truncate px-3">{o.camera_id}</td>
                      <td className="truncate px-2 tabular-nums">{o.frames.map((f) => camTime(f.ts)).join(", ") || `${camTime(o.t_start)}–${camTime(o.t_end)}`}</td>
                      <td className="truncate px-2">{o.phase ?? "–"}</td>
                      <td className="truncate px-2 font-mono" title={o.raw}>{o.raw || "–"}</td>
                      <td className="truncate px-2" title={o.reason}>{o.validity === "valid" ? String(o.value) : `${o.validity}: ${o.reason}`}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          <div className="flex min-h-0 flex-col gap-2 p-3 text-xs">
            <label className="text-muted" htmlFor="oc-status">Status</label>
            <select id="oc-status" className="field" value={status} onChange={(e) => setStatus(e.target.value as (typeof CORRECTIONS)[number])}>
              {CORRECTIONS.map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
            <label className="text-muted" htmlFor="oc-reason">Reason</label>
            <input id="oc-reason" className="field" value={reason} maxLength={500} onChange={(e) => setReason(e.target.value)} />
            <label className="text-muted" htmlFor="oc-reviewer">Reviewer</label>
            <input id="oc-reviewer" className="field" value={reviewer} maxLength={128} onChange={(e) => setReviewer(e.target.value)} />
            <Button variant="primary" disabled={!ready} onClick={() => void save()} title="Store as the next revision; counts follow it">Save</Button>
            <div className="mt-1 min-h-0 flex-1 overflow-y-auto" data-testid="occurrence-revisions">
              {detail?.revisions.map((r) => (
                <div key={r.revision} className="flex h-6 items-center gap-1 truncate" title={`${fmtDate(r.created_at)} · ${r.reason}`}>
                  <span className="tabular-nums text-muted">r{r.revision}</span>
                  <span className="truncate">{r.previous_status} → <span className={TEXT[r.status]}>{r.status}</span> · {r.reviewer}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
        <StatusLine text={line.text} tone={line.tone} />
      </div>
    </div>
  );
}
