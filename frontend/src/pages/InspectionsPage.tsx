// Inspections: each trigger's accountable outcome (passed, failed, unknown, missed), the
// evidence behind it, and corrections kept as numbered revisions.
import { useCallback, useEffect, useRef, useState } from "react";
import { api, errorText, type Inspection, type InspectionDetail, type InspectionStatus, type ObservationRecord } from "../api";
import { PageBar } from "../components/subtabs";
import { Button, fmtDate, StatusLine, Toggle, type Tone } from "../components/ui";
import { Latest } from "../lib/async";

const FILTERS: { key: InspectionStatus | ""; label: string; tip: string }[] = [
  { key: "failed", label: "Failed", tip: "The check said no" },
  { key: "unknown", label: "Unknown", tip: "Evidence came but decided nothing" },
  { key: "missed", label: "Missed", tip: "No evidence before the deadline" },
  { key: "passed", label: "Passed", tip: "The check said yes" },
  { key: "open", label: "Open", tip: "Waiting for evidence" },
  { key: "", label: "All", tip: "Every inspection" },
];

export const STATUS_TEXT: Record<InspectionStatus, string> = {
  passed: "text-ok", failed: "text-danger", unknown: "text-warn", missed: "text-warn", open: "text-muted",
};
const CORRECTIONS: InspectionStatus[] = ["passed", "failed", "unknown", "missed"];

function show(v: unknown): string {
  if (v === null || v === undefined) return "–";
  if (typeof v === "boolean") return v ? "yes" : "no";
  return String(v);
}

function rowTip(i: Inspection): string {
  return [`inspection ${i.inspection_id}`, `trigger ${i.trigger_event_id} at ${i.trigger_ts.toFixed(1)} s`,
    `station ${i.station_id} · camera ${i.camera_id}${i.cycle_id ? ` · cycle ${i.cycle_id}` : ""}`,
    i.reason, i.synthetic ? "synthetic (test fixture)" : ""].filter(Boolean).join("\n");
}

function answer(o: ObservationRecord): string {
  return o.validity === "valid" ? show(o.value) : o.validity;
}

export function InspectionsPage() {
  const [rows, setRows] = useState<Inspection[] | null>(null);
  const [filter, setFilter] = useState<InspectionStatus | "">("failed");
  const [auto, setAuto] = useState(true);
  const [open, setOpen] = useState<string | null>(null);
  const [line, setLine] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const requests = useRef(new Latest());

  const load = useCallback(async () => {
    const token = requests.current.next();
    try {
      const r = await api.inspections(filter);
      if (!requests.current.isCurrent(token)) return;
      setRows(r);
      setLine({ text: `${r.length} inspections · ${new Date().toLocaleTimeString()}`, tone: "muted" });
    } catch (e) {
      if (!requests.current.isCurrent(token)) return;
      setRows([]);
      setLine({ text: `Inspections: ${errorText(e)}`, tone: "danger" });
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
        <div className="inline-flex shrink-0 overflow-hidden rounded-lg border border-line" role="group" aria-label="Result" data-testid="inspection-filter">
          {FILTERS.map((f, i) => (
            <button key={f.label} type="button" title={f.tip} aria-pressed={filter === f.key} onClick={() => setFilter(f.key)}
              className={`h-7 w-16 text-xs ${i ? "border-l border-line" : ""} ${filter === f.key ? "bg-accent text-accent-fg" : "bg-panel hover:bg-raised"}`}>{f.label}</button>
          ))}
        </div>
        <div className="flex-1" />
        <Toggle checked={auto} onChange={setAuto} label="Auto" title="Refresh every 5 s" />
        <Button onClick={() => void load()}>Refresh</Button>
      </PageBar>
      <div className="min-h-0 flex-1 overflow-auto bg-panel" data-testid="inspections-table">
        <table className="w-full table-fixed text-xs">
          <thead className="sticky top-0 bg-panel text-left text-muted">
            <tr className="h-8 border-b border-line">
              <th className="w-44 px-2" title="When the trigger opened it">Opened</th>
              <th className="px-2" title="Monitor · item">Item</th>
              <th className="w-24 px-2" title="Current result (after corrections)">Result</th>
              <th className="w-24 px-2" title="Expected · seen">Check</th>
              <th className="w-12 px-2 text-right" title="Corrections">Rev</th>
              <th className="w-20 px-2" />
            </tr>
          </thead>
          <tbody>
            {rows === null && <tr className="h-8"><td colSpan={6} className="px-2 text-muted">Loading…</td></tr>}
            {rows?.length === 0 && <tr className="h-8"><td colSpan={6} className="px-2 text-muted">No inspections</td></tr>}
            {rows?.map((i) => (
              <tr key={i.inspection_id} className="h-8 border-b border-line" title={rowTip(i)} data-testid="inspection-row">
                <td className="truncate px-2">{fmtDate(i.opened_at)}</td>
                <td className="truncate px-2">{i.monitor_id} · {i.entity_id}</td>
                <td className={`truncate px-2 ${STATUS_TEXT[i.status]}`}>{i.status}{i.status !== i.machine_status ? " *" : ""}</td>
                <td className="truncate px-2">{show(i.expected)} · {show(i.observed)}</td>
                <td className="px-2 text-right tabular-nums">{i.revision}</td>
                <td className="px-2"><div className="flex justify-end"><Button small className="w-16" onClick={() => setOpen(i.inspection_id)} title="Evidence and correction">Review</Button></div></td>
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
  const [detail, setDetail] = useState<InspectionDetail | null>(null);
  const [status, setStatus] = useState<InspectionStatus>("passed");
  const [reason, setReason] = useState("");
  const [reviewer, setReviewer] = useState(() => localStorage.getItem("vi-reviewer") ?? "");
  const [line, setLine] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      const d = await api.inspection(id);
      setDetail(d);
      setStatus(d.status === "open" ? "passed" : d.status);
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
      const d = await api.correctInspection(id, { status, reason, reviewer, base_revision: detail.revision });
      setDetail(d);
      setReason("");
      setLine({ text: `Saved as revision ${d.revision}`, tone: "ok" });
      onSaved();
    } catch (e) {
      setLine({ text: errorText(e), tone: "danger" });
      void load(); // someone else may have corrected it: show theirs
    } finally {
      setBusy(false);
    }
  };

  const ready = Boolean(detail && reason.trim() && reviewer.trim() && !busy);
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60" onClick={onClose} data-testid="review-dialog">
      <div className="flex h-[480px] w-[760px] max-w-[94vw] flex-col rounded-lg border border-line bg-panel" onClick={(e) => e.stopPropagation()}>
        <div className="flex h-10 shrink-0 items-center gap-2 border-b border-line px-3 text-xs">
          <span className="min-w-0 flex-1 truncate font-medium" title={detail?.inspection_id}>
            {detail ? `${detail.monitor_id} · ${detail.entity_id} · ${detail.predicate}` : "Loading…"}
          </span>
          {detail && <span className={STATUS_TEXT[detail.status]} title={`Monitor said: ${detail.machine_status}`}>{detail.status}</span>}
          <Button small onClick={onClose}>Close</Button>
        </div>
        <div className="grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)_260px]">
          <div className="min-h-0 overflow-y-auto border-r border-line" data-testid="review-evidence">
            <div className="px-3 py-2 text-xs text-muted" title={detail?.reason}>{detail ? `Monitor: ${detail.machine_status} · ${detail.reason || "–"}` : ""}</div>
            <table className="w-full table-fixed text-xs">
              <thead className="text-left text-muted">
                <tr className="h-7 border-y border-line">
                  <th className="w-20 px-3">Camera</th><th className="w-28 px-2" title="Frame times (source clock)">Frames</th>
                  <th className="w-24 px-2">Answer</th><th className="px-2">Why</th>
                </tr>
              </thead>
              <tbody>
                {detail?.observations.length === 0 && <tr className="h-7"><td colSpan={4} className="px-3 text-muted">No observations stored</td></tr>}
                {detail?.observations.map((o) => (
                  <tr key={o.observation_id} className="h-7 border-b border-line" title={[o.observation_id, o.provenance.model_id, ...(o.sources ?? []).map((s) => `${s.camera_id}: ${s.role} ${show(s.value)}`)].filter(Boolean).join("\n")}>
                    <td className="truncate px-3">{o.camera_id}</td>
                    <td className="truncate px-2 tabular-nums">{o.frames.map((f) => f.ts.toFixed(1)).join(", ") || `${o.t_start.toFixed(1)}`}</td>
                    <td className="truncate px-2">{answer(o)}</td>
                    <td className="truncate px-2" title={o.reason}>{o.reason || (o.outcome ?? "–")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="flex min-h-0 flex-col gap-2 p-3 text-xs">
            <label className="text-muted" htmlFor="rv-status">Result</label>
            <select id="rv-status" className="field" value={status} onChange={(e) => setStatus(e.target.value as InspectionStatus)}>
              {CORRECTIONS.map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
            <label className="text-muted" htmlFor="rv-reason">Reason</label>
            <input id="rv-reason" className="field" value={reason} maxLength={500} onChange={(e) => setReason(e.target.value)} />
            <label className="text-muted" htmlFor="rv-reviewer">Reviewer</label>
            <input id="rv-reviewer" className="field" value={reviewer} maxLength={128} onChange={(e) => setReviewer(e.target.value)} />
            <Button variant="primary" disabled={!ready} onClick={() => void save()} title="Store as the next revision; the monitor's result is kept">Save</Button>
            <div className="mt-1 min-h-0 flex-1 overflow-y-auto" data-testid="review-revisions">
              {detail?.revisions.map((r) => (
                <div key={r.revision} className="flex h-6 items-center gap-1 truncate" title={`${fmtDate(r.created_at)} · ${r.reason}`}>
                  <span className="tabular-nums text-muted">r{r.revision}</span>
                  <span className="truncate">{r.previous_status} → <span className={STATUS_TEXT[r.status]}>{r.status}</span> · {r.reviewer}</span>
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
