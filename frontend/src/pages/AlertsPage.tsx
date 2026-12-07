// Alerts raised by the Event manager: filter by status and level, acknowledge, close, and
// play the clip of the seconds before an alert.
import { useCallback, useEffect, useRef, useState } from "react";
import { api, errorText, type Alert, type AlertLevel, type AlertStatus } from "../api";
import { LEVEL_DOT, LEVEL_TEXT } from "../components/alerts";
import { PageBar } from "../components/subtabs";
import { Button, fmtDate, StatusLine, Toggle, type Tone } from "../components/ui";
import { Latest } from "../lib/async";

const STATUSES: { key: AlertStatus | "all"; label: string; tip: string }[] = [
  { key: "open", label: "Open", tip: "Not acknowledged yet" },
  { key: "acknowledged", label: "Acked", tip: "Seen, not closed" },
  { key: "closed", label: "Closed", tip: "Done; a repeat opens a new alert" },
  { key: "all", label: "All", tip: "Every alert" },
];

function who(a: Alert): string {
  return [a.subject && `${a.subject}${a.track_id ? ` #${a.track_id}` : ""}`, a.zone_id].filter(Boolean).join(" · ") || "–";
}

function tip(a: Alert): string {
  return [`rule ${a.rule} · ${a.category}`, `station ${a.station_id} · camera ${a.camera_id}${a.deployment_revision != null ? ` · r${a.deployment_revision}` : ""}`,
    `source time ${a.first_ts.toFixed(1)}–${a.last_ts.toFixed(1)} s`, `events ${a.first_event_id} … ${a.last_event_id}`,
    a.acknowledged_at ? `acknowledged ${fmtDate(a.acknowledged_at)}` : "", a.closed_at ? `closed ${fmtDate(a.closed_at)}` : ""].filter(Boolean).join("\n");
}

export function AlertsPage() {
  const [rows, setRows] = useState<Alert[] | null>(null);
  const [status, setStatus] = useState<AlertStatus | "all">("open");
  const [level, setLevel] = useState<AlertLevel | "">("");
  const [auto, setAuto] = useState(true);
  const [busy, setBusy] = useState<string | null>(null);
  const [clip, setClip] = useState<Alert | null>(null);
  const [line, setLine] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const requests = useRef(new Latest());

  const load = useCallback(async () => {
    const token = requests.current.next();
    try {
      const r = await api.alerts({ status: status === "all" ? [] : [status], level: level ? [level] : [], limit: 500 });
      if (!requests.current.isCurrent(token)) return;
      setRows(r);
      setLine({ text: `${r.length} alerts · ${new Date().toLocaleTimeString()}`, tone: "muted" });
    } catch (e) {
      if (!requests.current.isCurrent(token)) return;
      setRows([]);
      setLine({ text: `Alerts: ${errorText(e)}`, tone: "danger" });
    }
  }, [status, level]);
  useEffect(() => { void load(); }, [load]);
  useEffect(() => {
    if (!auto) return;
    const t = setInterval(() => void load(), 5000);
    return () => clearInterval(t);
  }, [auto, load]);

  const act = async (a: Alert, action: "acknowledge" | "close") => {
    setBusy(a.alert_id);
    try {
      await api.setAlert(a.alert_id, action);
      await load();
    } catch (e) {
      setLine({ text: `${action}: ${errorText(e)}`, tone: "danger" });
    } finally {
      setBusy(null);
    }
  };

  return (
    <>
      <PageBar>
        <div className="inline-flex shrink-0 overflow-hidden rounded-lg border border-line" role="group" aria-label="Status" data-testid="alert-status">
          {STATUSES.map((s, i) => (
            <button key={s.key} type="button" title={s.tip} aria-pressed={status === s.key} onClick={() => setStatus(s.key)}
              className={`h-7 w-16 text-xs ${i ? "border-l border-line" : ""} ${status === s.key ? "bg-accent text-accent-fg" : "bg-panel hover:bg-raised"}`}>{s.label}</button>
          ))}
        </div>
        <select className="field w-24" value={level} onChange={(e) => setLevel(e.target.value as AlertLevel | "")} aria-label="Level" title="Level">
          <option value="">All levels</option>
          <option value="alert">alert</option>
          <option value="warn">warn</option>
        </select>
        <div className="flex-1" />
        <Toggle checked={auto} onChange={setAuto} label="Auto" title="Refresh every 5 s" />
        <Button onClick={() => void load()}>Refresh</Button>
      </PageBar>
      <div className="min-h-0 flex-1 overflow-auto bg-panel" data-testid="alerts-table">
        <table className="w-full table-fixed text-xs">
          <thead className="sticky top-0 bg-panel text-left text-muted">
            <tr className="h-8 border-b border-line">
              <th className="w-44 px-2" title="When the alert was raised">Raised</th>
              <th className="w-16 px-2">Level</th>
              <th className="px-2">Message</th>
              <th className="w-40 px-2" title="Subject, track and zone">Who · where</th>
              <th className="w-14 px-2 text-right" title="Events added to this alert">Count</th>
              <th className="w-24 px-2">Status</th>
              <th className="w-44 px-2" />
            </tr>
          </thead>
          <tbody>
            {rows === null && <tr className="h-8"><td colSpan={7} className="px-2 text-muted">Loading…</td></tr>}
            {rows?.length === 0 && <tr className="h-8"><td colSpan={7} className="px-2 text-muted">No alerts</td></tr>}
            {rows?.map((a) => (
              <tr key={a.alert_id} className="h-8 border-b border-line" title={tip(a)} data-testid="alert-row">
                <td className="truncate px-2">{fmtDate(a.created_at)}</td>
                <td className="px-2"><span className={`inline-flex items-center gap-1 ${LEVEL_TEXT[a.level] ?? ""}`}><span className={`h-2 w-2 rounded-full ${LEVEL_DOT[a.level] ?? ""}`} />{a.level}</span></td>
                <td className="truncate px-2" title={a.message}>{a.message}</td>
                <td className="truncate px-2">{who(a)}</td>
                <td className="px-2 text-right tabular-nums">{a.count}</td>
                <td className="truncate px-2">{a.status}</td>
                <td className="px-2">
                  <div className="flex justify-end gap-1">
                    <Button small className={`w-12 ${a.clip ? "" : "invisible"}`} onClick={() => setClip(a)} title="Play the seconds before the alert">Clip</Button>
                    <Button small className={`w-12 ${a.status === "open" ? "" : "invisible"}`} disabled={busy === a.alert_id} onClick={() => void act(a, "acknowledge")} title="Seen">Ack</Button>
                    <Button small className={`w-14 ${a.status === "closed" ? "invisible" : ""}`} disabled={busy === a.alert_id} onClick={() => void act(a, "close")} title="Done; a repeat opens a new alert">Close</Button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <StatusLine text={line.text} tone={line.tone} />
      {clip && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60" onClick={() => setClip(null)} data-testid="clip-dialog">
          <div className="flex w-[720px] max-w-[90vw] flex-col gap-2 rounded-lg border border-line bg-panel p-3" onClick={(e) => e.stopPropagation()}>
            <div className="flex h-7 items-center gap-2 text-xs">
              <span className="min-w-0 flex-1 truncate" title={clip.message}>{clip.message}</span>
              <Button small onClick={() => setClip(null)}>Close</Button>
            </div>
            <video src={api.alertClipUrl(clip.alert_id)} controls autoPlay loop className="aspect-video w-full rounded-md bg-black" />
          </div>
        </div>
      )}
    </>
  );
}
