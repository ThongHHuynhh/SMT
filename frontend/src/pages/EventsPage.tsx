// Stored events, newest first, with category filter, limit and auto-refresh.
import { useCallback, useEffect, useRef, useState } from "react";
import { api, errorText, type EventRow } from "../api";
import { Button, fmtDate, StatusLine, Toggle, Toolbar, type Tone } from "../components/ui";

export function EventsPage() {
  const [rows, setRows] = useState<EventRow[] | null>(null);
  const [category, setCategory] = useState("");
  const [limit, setLimit] = useState(100);
  const [auto, setAuto] = useState(false);
  const [status, setStatus] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const seen = useRef(new Set<string>());
  const [categories, setCategories] = useState<string[]>([]);

  const load = useCallback(async () => {
    try {
      const r = await api.events({ limit, category: category || undefined });
      setRows(r);
      let grew = false;
      for (const e of r) if (!seen.current.has(e.category)) { seen.current.add(e.category); grew = true; }
      if (grew) setCategories([...seen.current].sort());
      setStatus({ text: `${r.length} events · ${new Date().toLocaleTimeString()}`, tone: "muted" });
    } catch (e) {
      setStatus({ text: `Events: ${errorText(e)}`, tone: "danger" });
    }
  }, [limit, category]);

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
              <th className="w-24 px-2">Station</th>
              <th className="w-12 px-2" title="Deployment revision">Rev</th>
              <th className="px-2">Action</th>
              <th className="w-28 px-2">Verification</th>
            </tr>
          </thead>
          <tbody>
            {rows === null && <tr className="h-8"><td colSpan={9} className="px-2 text-muted">Loading…</td></tr>}
            {rows?.length === 0 && <tr className="h-8"><td colSpan={9} className="px-2 text-muted">No events</td></tr>}
            {rows?.map((e) => (
              <tr key={e.event_id} className="h-8 border-b border-line" title={e.event_id}>
                <td className="truncate px-2">{fmtDate(e.recorded_at)}</td>
                <td className="truncate px-2">{e.category}</td>
                <td className="px-2 tabular-nums">{e.ts.toFixed(2)}</td>
                <td className="px-2 tabular-nums">{e.score === null ? "–" : e.score.toFixed(3)}</td>
                <td className="truncate px-2">{e.camera_id}</td>
                <td className="truncate px-2">{e.station_id}</td>
                <td className="px-2">{e.deployment_revision ?? "–"}</td>
                <td className="truncate px-2" title={[e.observed_action && `observed ${e.observed_action}`, e.expected_action && `expected ${e.expected_action}`].filter(Boolean).join(" · ")}>
                  {e.observed_action || e.expected_action ? `${e.observed_action ?? "–"} / ${e.expected_action ?? "–"}` : "–"}
                </td>
                <td className="truncate px-2">{e.verification}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <StatusLine text={status.text} tone={status.tone} />
    </>
  );
}
