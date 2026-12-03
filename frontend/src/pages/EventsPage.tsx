// Stored events, newest first, with category / subject / zone filters, limit and auto-refresh.
import { useCallback, useEffect, useRef, useState } from "react";
import { api, errorText, type EventRow } from "../api";
import { Latest } from "../lib/async";
import { Button, fmtDate, StatusLine, Toggle, Toolbar, type Tone } from "../components/ui";

export function EventsPage() {
  const [rows, setRows] = useState<EventRow[] | null>(null);
  const [category, setCategory] = useState("");
  const [subject, setSubject] = useState("");
  const [zone, setZone] = useState("");
  // Text filters apply on Enter or leaving the field, not on every key.
  const [applied, setApplied] = useState({ subject: "", zone: "" });
  const [limit, setLimit] = useState(100);
  const [auto, setAuto] = useState(false);
  const [status, setStatus] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const seen = useRef(new Set<string>());
  const requests = useRef(new Latest()); // only the newest request may change the table
  const [categories, setCategories] = useState<string[]>([]);

  const load = useCallback(async () => {
    const token = requests.current.next();
    try {
      const r = await api.events({ limit, categories: category ? [category] : [], subject: applied.subject, zone_id: applied.zone });
      if (!requests.current.isCurrent(token)) return;
      setRows(r);
      let grew = false;
      for (const e of r) if (!seen.current.has(e.category)) { seen.current.add(e.category); grew = true; }
      if (grew) setCategories([...seen.current].sort());
      setStatus({ text: `${r.length} events · ${new Date().toLocaleTimeString()}`, tone: "muted" });
    } catch (e) {
      if (!requests.current.isCurrent(token)) return;
      setRows([]); // never show rows from another query under this one
      setStatus({ text: `Events: ${errorText(e)}`, tone: "danger" });
    }
  }, [limit, category, applied]);
  const apply = () => setApplied((cur) => (cur.subject === subject && cur.zone === zone ? cur : { subject, zone }));

  useEffect(() => { void load(); }, [load]);
  useEffect(() => {
    if (!auto) return;
    const t = setInterval(() => void load(), 5000);
    return () => clearInterval(t);
  }, [auto, load]);

  return (
    <>
      <Toolbar>
        <span className="font-medium">Events</span>
        <select className="field w-56" value={category} onChange={(e) => setCategory(e.target.value)} aria-label="Category" title="Category (seen so far)">
          <option value="">All categories</option>
          {categories.map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
        <input className="field w-36" value={subject} placeholder="Subject" aria-label="Subject" title="What, e.g. person, hand:* (* any, ? one character)"
          onChange={(e) => setSubject(e.target.value)} onBlur={apply} onKeyDown={(e) => e.key === "Enter" && apply()} />
        <input className="field w-36" value={zone} placeholder="Zone" aria-label="Zone" title="Where, e.g. tray, entrance* (* any, ? one character)"
          onChange={(e) => setZone(e.target.value)} onBlur={apply} onKeyDown={(e) => e.key === "Enter" && apply()} />
        <select className="field w-20" value={limit} onChange={(e) => setLimit(Number(e.target.value))} aria-label="Limit" title="Max rows">
          {[50, 100, 200, 500, 1000].map((n) => <option key={n} value={n}>{n}</option>)}
        </select>
        <div className="flex-1" />
        <Toggle checked={auto} onChange={setAuto} label="Auto" title="Refresh every 5 s" />
        <Button onClick={() => void load()}>Refresh</Button>
      </Toolbar>
      <div className="min-h-0 flex-1 overflow-auto bg-panel" data-testid="events-table">
        <table className="w-full table-fixed text-xs">
          <thead className="sticky top-0 bg-panel text-left text-muted">
            <tr className="h-8 border-b border-line">
              <th className="w-44 px-2">Recorded</th>
              <th className="w-44 px-2">Category</th>
              <th className="w-20 px-2" title="Seconds on the source clock">ts</th>
              <th className="w-16 px-2">Score</th>
              <th className="w-24 px-2">Camera</th>
              <th className="w-32 px-2" title="Subject and track id">Who</th>
              <th className="w-24 px-2">Zone</th>
              <th className="w-24 px-2">Station</th>
              <th className="w-12 px-2" title="Deployment revision">Rev</th>
              <th className="px-2">Action</th>
              <th className="w-28 px-2">Verification</th>
            </tr>
          </thead>
          <tbody>
            {rows === null && <tr className="h-8"><td colSpan={11} className="px-2 text-muted">Loading…</td></tr>}
            {rows?.length === 0 && <tr className="h-8"><td colSpan={11} className="px-2 text-muted">No events</td></tr>}
            {rows?.map((e) => (
              <tr key={e.event_id} className="h-8 border-b border-line" title={e.event_id}>
                <td className="truncate px-2">{fmtDate(e.recorded_at)}</td>
                <td className="truncate px-2">{e.category}</td>
                <td className="px-2 tabular-nums">{e.ts.toFixed(2)}</td>
                <td className="px-2 tabular-nums">{e.score === null ? "–" : e.score.toFixed(3)}</td>
                <td className="truncate px-2">{e.camera_id}</td>
                <td className="truncate px-2">{e.subject ? `${e.subject}${e.track_id ? ` #${e.track_id}` : ""}` : "–"}</td>
                <td className="truncate px-2">{e.zone_id ?? "–"}</td>
                <td className="truncate px-2">{e.station_id}</td>
                <td className="px-2">{e.deployment_revision ?? "–"}</td>
                <td className="truncate px-2" title={[e.observed_action && `observed ${e.observed_action}`, e.expected_action && `expected ${e.expected_action}`].filter(Boolean).join(" · ")}>
                  {e.observed_action || e.expected_action ? `${e.observed_action ?? "–"} / ${e.expected_action ?? "–"}` : "–"}
                </td>
                <td className="truncate px-2" title={answerTip(e.evidence)}>{verificationText(e.verification, e.evidence)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <StatusLine text={status.text} tone={status.tone} />
    </>
  );
}

/** A state check shows what the answer was read as; its question and answer are the tooltip. */
function verificationText(verification: string, evidence: Record<string, unknown>): string {
  const readAs = evidence.read_as;
  if (readAs === undefined || readAs === null || typeof readAs === "object") return verification;
  return verification === "not_applicable" ? String(readAs) : `${String(readAs)} · ${verification}`;
}

function answerTip(evidence: Record<string, unknown>): string | undefined {
  if (typeof evidence.question !== "string") return undefined;
  const reply = typeof evidence.error === "string" ? `failed: ${evidence.error}` : String(evidence.answer ?? "");
  return `${evidence.question}
→ ${reply}`;
}
