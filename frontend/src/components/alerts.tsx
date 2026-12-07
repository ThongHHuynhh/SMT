// Open alerts for the Live page: a one-line banner in a fixed slot, and a beep on each new
// alert-level alert.
import { useCallback, useEffect, useRef, useState } from "react";
import { api, errorText, type Alert } from "../api";
import { Button } from "./ui";

const LIMIT = 100;

export const LEVEL_TEXT: Record<string, string> = { alert: "text-danger", warn: "text-warn" };
export const LEVEL_DOT: Record<string, string> = { alert: "bg-danger", warn: "bg-warn" };

/** Open warn and alert records, alert level first, then newest; polled every ``pollMs``. */
export function useOpenAlerts(onNew: (alerts: Alert[]) => void, pollMs: number): { alerts: Alert[]; error: string; refresh: () => void } {
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [error, setError] = useState("");
  const seen = useRef<Set<string> | null>(null); // null until the first answer: no beep for old alerts
  const notify = useRef(onNew);
  notify.current = onNew;
  const [tick, setTick] = useState(0);
  const every = useRef(pollMs);
  every.current = pollMs;
  useEffect(() => {
    const ctrl = new AbortController();
    let timer = 0;
    const run = async () => {
      try {
        const rows = await api.alerts({ status: ["open"], level: ["warn", "alert"], limit: LIMIT }, ctrl.signal);
        if (ctrl.signal.aborted) return;
        const fresh = seen.current ? rows.filter((a) => !seen.current!.has(a.alert_id)) : [];
        seen.current = new Set(rows.map((a) => a.alert_id));
        rows.sort((a, b) => Number(b.level === "alert") - Number(a.level === "alert") || b.created_at.localeCompare(a.created_at));
        setAlerts(rows);
        setError("");
        if (fresh.length) notify.current(fresh);
      } catch (e) {
        if (!ctrl.signal.aborted) setError(errorText(e));
      }
      if (!ctrl.signal.aborted) timer = window.setTimeout(run, every.current);
    };
    void run();
    return () => { ctrl.abort(); window.clearTimeout(timer); };
  }, [tick]);
  return { alerts, error, refresh: useCallback(() => setTick((t) => t + 1), []) };
}

let audio: AudioContext | null = null;

/** Two short tones; silent when the browser has not allowed sound yet. */
export function beep(): void {
  try {
    audio ??= new AudioContext();
    const ctx = audio;
    for (const [at, freq] of [[0, 880], [0.25, 660]] as const) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.15, ctx.currentTime + at);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + at + 0.2);
      osc.connect(gain).connect(ctx.destination);
      osc.start(ctx.currentTime + at);
      osc.stop(ctx.currentTime + at + 0.2);
    }
  } catch {
    /* no audio */
  }
}

/** The top open alert in one line, with how many are open and Acknowledge. Takes its slot's
 * full size whether or not an alert is open, so nothing moves. */
export function AlertBanner({ alerts, onAcknowledged }: { alerts: Alert[]; onAcknowledged: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const top = alerts[0];
  useEffect(() => setError(""), [top?.alert_id]);
  const ack = async () => {
    if (!top) return;
    setBusy(true);
    try {
      await api.setAlert(top.alert_id, "acknowledge");
      onAcknowledged();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  const more = alerts.length >= LIMIT ? `${LIMIT}+` : String(alerts.length);
  return (
    <div className={`flex h-7 min-w-0 flex-1 items-center gap-2 rounded-lg border px-2 text-xs ${top ? (top.level === "alert" ? "border-danger" : "border-warn") : "invisible border-transparent"}`}
      data-testid="alert-banner" role={top ? "alert" : undefined}>
      {top && (
        <>
          <span className={`h-2 w-2 shrink-0 rounded-full ${LEVEL_DOT[top.level] ?? ""}`} />
          <span className={`shrink-0 font-semibold uppercase ${LEVEL_TEXT[top.level] ?? ""}`}>{top.level}</span>
          <a href="#/results/alerts" className="min-w-0 flex-1 truncate text-fg no-underline hover:underline"
            title={[top.message, `rule ${top.rule}`, `${top.count}× · since ${new Date(top.created_at).toLocaleTimeString()}`, error].filter(Boolean).join("\n")}>
            {top.message}{top.count > 1 ? ` (${top.count}×)` : ""}
          </a>
          <span className={`shrink-0 ${error ? "text-danger" : "text-muted"}`} title={error || "Open alerts (Results → Alerts)"}>{error ? "failed" : `${more} open`}</span>
          <Button small className="w-12" disabled={busy} onClick={() => void ack()} title="Acknowledge this alert">Ack</Button>
        </>
      )}
    </div>
  );
}
