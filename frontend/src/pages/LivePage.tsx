// Live monitoring: the deployed graph on the station camera, with counts and recent events.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, errorText, type Deployment, type EventRow, type LiveConfig, type LiveStatus, type LiveStay, type LiveTick, type ProcedureView } from "../api";
import { useCatalog } from "../catalog";
import { AlertBanner, beep, useOpenAlerts } from "../components/alerts";
import { PoseOverlay, RegionsOverlay, ZonesOverlay } from "../components/media";
import { modelsText, queueText, StatesPanel } from "../components/states";
import { ProcedurePanel, recipesOf } from "../components/procedure";
import { Button, Empty, fmtDate, SectionTitle, StatusLine, Toggle, type Tone } from "../components/ui";
import { backoffMs, Latest } from "../lib/async";
import { boxTracks, fpsGaps, lastBoxTracks } from "../lib/boxes";
import { poseTracks } from "../lib/pose";
import { cameraOf, regionsFromGraph } from "../lib/regions";
import { staysOccupancy, zonesFromGraph } from "../lib/zones";

const STATUS_MS = 2000;
const TICKS_MS = 500;
const FRAME_MS = 200; // about 5 frames a second
const ALERTS_MS = 500; // while monitoring: safety event to banner within about 1 s
const KEEP = 240; // ticks kept in the page, about 2 minutes

/** Latest value of every count output, by node id. */
function latestCounts(ticks: LiveTick[], isCount: (node: string, port: string) => boolean): { key: string; value: number }[] {
  const out = new Map<string, number>();
  for (const t of ticks) {
    for (const [node, ports] of Object.entries(t.outputs)) {
      for (const [port, v] of Object.entries(ports)) {
        if (isCount(node, port) && v && typeof v === "object" && typeof (v as { value?: unknown }).value === "number") {
          out.set(node, (v as { value: number }).value);
        }
      }
    }
  }
  return [...out].map(([key, value]) => ({ key, value }));
}

function readSound(): boolean {
  try { return localStorage.getItem("vi-alert-sound") !== "off"; } catch { return true; }
}

function saveSound(on: boolean): void {
  try { localStorage.setItem("vi-alert-sound", on ? "on" : "off"); } catch { /* storage blocked */ }
}

function uptime(since: number | null): string {
  if (!since) return "–";
  const s = Math.max(0, Math.floor(Date.now() / 1000 - since));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? `${h} h ${m} min` : `${m} min ${s % 60} s`;
}

/** Runs `step` again `delay(ok)` ms after it finishes: never two at once. Stops on unmount. */
function useLoop(active: boolean, step: (signal: AbortSignal) => Promise<boolean>, delay: (ok: boolean, failures: number) => number) {
  useEffect(() => {
    if (!active) return;
    const ctrl = new AbortController();
    let timer = 0;
    let failures = 0;
    const run = async () => {
      let ok = false;
      try { ok = await step(ctrl.signal); } catch { ok = false; }
      if (ctrl.signal.aborted) return;
      failures = ok ? 0 : failures + 1;
      timer = window.setTimeout(run, delay(ok, failures));
    };
    void run();
    return () => { ctrl.abort(); window.clearTimeout(timer); };
  }, [active, step, delay]);
}

export function LivePage() {
  const { byType } = useCatalog();
  const [status, setStatus] = useState<LiveStatus | null>(null);
  const [draft, setDraft] = useState<LiveConfig | null>(null);
  const [deployment, setDeployment] = useState<Deployment | null>(null);
  const [ticks, setTicks] = useState<LiveTick[]>([]);
  const [stays, setStays] = useState<LiveStay[]>([]);
  const [views, setViews] = useState<Record<string, unknown>>({});
  const [events, setEvents] = useState<EventRow[]>([]);
  const [frameUrl, setFrameUrl] = useState<string | null>(null);
  const [cameraId, setCameraId] = useState<string>(""); // "" = the first camera
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const [showOverlay, setShowOverlay] = useState(true);
  const [sound, setSound] = useState(() => readSound());
  const soundRef = useRef(sound);
  soundRef.current = sound;
  const open = useOpenAlerts(useCallback((fresh) => {
    if (soundRef.current && fresh.some((a) => a.level === "alert")) beep();
  }, []), status?.running ? ALERTS_MS : STATUS_MS);
  const imgRef = useRef<HTMLImageElement>(null);
  const cursor = useRef<{ runId: string | null; seq: number }>({ runId: null, seq: 0 });
  const actions = useRef(new Latest()); // a status answer older than the last Start/Stop is dropped

  const statusStep = useCallback(async (signal: AbortSignal) => {
    const token = actions.current.latest;
    try {
      const s = await api.live(signal);
      if (actions.current.latest !== token) return true;
      setStatus(s);
      setDraft((d) => d ?? s.config);
      return true;
    } catch (e) {
      if (!signal.aborted) setMessage({ text: `Live: ${errorText(e)}`, tone: "danger" });
      return false;
    }
  }, []);
  useLoop(true, statusStep, useCallback(() => STATUS_MS, []));

  // The deployed graph, for zones, counts and the procedure panel; reloaded on a new revision
  // (also while stopped, so the panel shows the recipe that will run).
  const revision = status?.revision ?? null;
  const loaded = status !== null;
  useEffect(() => {
    if (!loaded) return;
    api.activeDeployment().then(setDeployment, () => setDeployment(null));
  }, [revision, loaded]);

  const running = Boolean(status?.running);
  // A message about an earlier attempt is stale once a run starts.
  const runId = status?.run_id ?? "";
  useEffect(() => { if (running) setMessage({ text: "", tone: "muted" }); }, [running, runId]);
  // Ticks in pages, oldest first, until caught up; who is in which zone comes from the
  // server, so missed ticks never leave a zone wrongly filled.
  const tickStep = useCallback(async (signal: AbortSignal) => {
    for (let page = 0; page < 10; page++) {
      const fresh = cursor.current.runId === null;
      const r = await api.liveTicks(fresh ? 0 : cursor.current.seq, signal);
      if (signal.aborted) return true;
      if (r.run_id !== cursor.current.runId) { // a new run: start the page over
        cursor.current = { runId: r.run_id, seq: 0 };
        setTicks([]);
        setViews({});
      }
      const newer = r.ticks.filter((t) => t.seq > cursor.current.seq); // never twice
      if (newer.length) {
        cursor.current.seq = newer.at(-1)!.seq;
        setTicks((cur) => [...cur, ...newer].slice(-KEEP));
      }
      setStays(r.open_stays);
      setViews(r.views ?? {});
      if (!r.more) break;
    }
    return true;
  }, []);
  useLoop(running, tickStep, useCallback((ok: boolean, f: number) => (ok ? TICKS_MS : backoffMs(f)), []));

  // Camera frames, one request at a time; a failure waits longer each time (1 s … 10 s).
  // A new run clears the picture and restarts the loop, dropping requests of the old run.
  const frameStep = useCallback(async (signal: AbortSignal) => {
    const blob = await api.liveFrame(signal, cameraId || undefined);
    if (signal.aborted) return true;
    const url = URL.createObjectURL(blob);
    setFrameUrl((old) => { if (old) URL.revokeObjectURL(old); return url; });
    return true;
  }, [runId, cameraId]); // eslint-disable-line react-hooks/exhaustive-deps
  useLoop(running, frameStep, useCallback((ok: boolean, f: number) => (ok ? FRAME_MS : backoffMs(f)), []));
  useEffect(() => setFrameUrl((old) => { if (old) URL.revokeObjectURL(old); return null; }), [running, runId]);

  const eventsStep = useCallback(async (signal: AbortSignal) => {
    const r = await api.events({ limit: 15 });
    if (!signal.aborted) setEvents(r);
    return true;
  }, []);
  useLoop(true, eventsStep, useCallback((ok: boolean, f: number) => (ok ? STATUS_MS : backoffMs(f)), []));

  const act = async (what: "start" | "stop" | "save") => {
    actions.current.next();
    setBusy(true);
    try {
      if (what === "save" && draft) setStatus(await api.setLiveConfig(draft));
      if (what === "start") {
        if (draft && JSON.stringify(draft) !== JSON.stringify(status?.config)) await api.setLiveConfig(draft);
        setStatus(await api.liveStart());
      }
      if (what === "stop") setStatus(await api.liveStop());
      setMessage({ text: "", tone: "muted" });
    } catch (e) {
      setMessage({ text: errorText(e), tone: "danger" }); // the status poll shows retrying
    } finally {
      actions.current.next();
      setBusy(false);
    }
  };

  const typeOfNode = useMemo(() => new Map(deployment?.graph.nodes.map((n) => [n.id, n.type]) ?? []), [deployment]);
  const portType = useCallback((node: string, port: string) => byType.get(typeOfNode.get(node) ?? "")?.outputs.find((p) => p.name === port)?.type ?? null, [byType, typeOfNode]);
  const tracks = useMemo(() => poseTracks(ticks.slice(-4), portType), [ticks, portType]);
  // Boxes come at the detector's own rate (down to one per 5 s): use the last 12 s of ticks.
  const boxes = useMemo(() => {
    const since = (ticks.at(-1)?.ts ?? 0) - 12;
    return lastBoxTracks(boxTracks(ticks.filter((t) => t.ts >= since), portType, fpsGaps(deployment?.graph, byType)), deployment?.graph);
  }, [ticks, portType, deployment, byType]);
  const zones = useMemo(() => (deployment ? zonesFromGraph(deployment.graph) : []), [deployment]);
  const recipes = useMemo(() => recipesOf(deployment?.graph), [deployment]);
  const occupancy = useMemo(() => staysOccupancy(stays), [stays]);
  const counts = useMemo(() => latestCounts(ticks, (n, p) => portType(n, p) === "count"), [ticks, portType]);
  // Overlay clock: the newest frame of any pose or box track (each track holds its own frames).
  const poseTime = Math.max(0, ...[...tracks, ...boxes].map((t) => t.frames.at(-1)?.ts ?? 0));
  const lastTs = ticks.at(-1)?.ts ?? 0; // open stays started at or before the newest tick
  const cameras = status?.cameras ?? [];
  const shownCamera = cameraId || cameras[0]?.id || "";
  const camera = cameras.length > 1 ? cameras.find((c) => c.id === shownCamera) ?? status?.camera : status?.camera;
  const viewCamera = shownCamera || status?.camera?.id || "cam0";
  const regions = useMemo(() => (deployment ? regionsFromGraph(deployment.graph, byType, viewCamera) : []), [deployment, byType, viewCamera]);
  const shownZones = useMemo(() => (deployment && cameras.length > 1
    ? zones.filter((z) => (cameraOf(deployment.graph, z.nodeId) ?? "cam0") === viewCamera) : zones), [deployment, zones, cameras.length, viewCamera]);
  const failing = Object.entries(status?.failing_nodes ?? {});
  const dirty = Boolean(draft && status && JSON.stringify(draft) !== JSON.stringify(status.config));
  const wanted = Boolean(status?.want_running);
  const cameraText = running
    ? !camera ? "Starting…" : camera.connected ? `Connected · ${camera.fps} fps` : `Reconnecting · ${camera.error ?? ""}`
    : wanted ? `Retrying · ${status?.error ?? ""}` : "Stopped";
  const warning = failing.length ? `Failing: ${failing.map(([n, m]) => `${n} (${m})`).join(" · ")}` : status?.error && wanted ? status.error : "";

  return (
    <>
      <div className="grid min-h-0 flex-1 grid-cols-[280px_minmax(0,1fr)]">
        <aside className="flex min-h-0 flex-col overflow-y-auto border-r border-line bg-panel" data-testid="live-left">
          <SectionTitle>Camera</SectionTitle>
          <div className="flex flex-col gap-2 px-3 pb-3">
            {draft?.cameras?.length ? (
              <input className="field" readOnly aria-label="Source" value={draft.cameras.map((c) => c.id).join(", ")}
                title={`Several cameras, set in the live settings (cameras): ${draft.cameras.map((c) => `${c.id} = ${c.source}`).join(", ")}`} />
            ) : (
              <input className="field" value={draft?.source ?? ""} aria-label="Source" placeholder="0"
                title="USB camera index (0, 1 …), rtsp:// or http(s):// stream, or video:<id> to play a library video"
                onChange={(e) => draft && setDraft({ ...draft, source: e.target.value })} disabled={!draft} />
            )}
            <div className="flex items-center gap-2">
              <label htmlFor="live-stride" className="text-xs text-muted" title="Seconds between ticks (0.1–10)">Stride</label>
              <input id="live-stride" className="field w-16" inputMode="decimal" value={draft?.stride_s ?? ""} disabled={!draft}
                onChange={(e) => draft && setDraft({ ...draft, stride_s: Number(e.target.value) || 0 })} />
              <Toggle checked={Boolean(draft?.autostart)} onChange={(v) => draft && setDraft({ ...draft, autostart: v })} label="Auto" title="Start when the server starts" />
            </div>
            <div className="flex gap-2">
              <Button className={`w-16 ${dirty && !wanted ? "" : "invisible"}`} disabled={busy} onClick={() => void act("save")} title="Save settings">Save</Button>
              <div className="flex-1" />
              <Button variant={wanted ? "danger" : "primary"} className="w-20" disabled={busy || !draft} onClick={() => void act(wanted ? "stop" : "start")}
                title={wanted ? "Stop monitoring" : "Run the deployed graph on this camera"}>{wanted ? "Stop" : "Start"}</Button>
            </div>
          </div>
          <SectionTitle>Status</SectionTitle>
          <dl className="grid grid-cols-[88px_minmax(0,1fr)] gap-y-1 px-3 pb-3 text-xs" data-testid="live-status">
            <dt className="text-muted">Camera</dt><dd className={`truncate ${wanted && !(running && camera?.connected) ? "text-warn" : ""}`} title={cameraText}>{cameraText}</dd>
            <dt className="text-muted">Revision</dt><dd>{status?.revision ?? "–"}</dd>
            <dt className="text-muted">Running</dt><dd>{running ? uptime(status?.started_at ?? null) : "–"}</dd>
            <dt className="text-muted">Ticks</dt><dd title="Ticks run · dropped (too slow)">{running && status?.stats ? `${status.stats.ticks} · ${status.stats.ticks_dropped} dropped` : "–"}</dd>
            <dt className="text-muted">Tick time</dt><dd>{running && status?.stats?.tick_ms_p50 != null ? `${status.stats.tick_ms_p50} ms` : "–"}</dd>
            <dt className="text-muted" title="Vision models loaded at start (Live settings: warmup)">Models</dt><dd className="truncate" title={Object.entries(status?.models ?? {}).map(([n, m]) => `${n}: ${m}`).join(" · ")}>{running ? modelsText(status?.models) : "–"}</dd>
            <dt className="text-muted" title="Vision-model work: waiting, oldest wait, time per answer, refused or timed out">Model queue</dt><dd className="truncate" title={queueText(status?.async)}>{running ? queueText(status?.async) : "–"}</dd>
            <dt className="text-muted">Nodes</dt><dd className={`truncate ${failing.length ? "text-danger" : ""}`} title={failing.map(([n, m]) => `${n}: ${m}`).join("\n")}>{running ? (failing.length ? `${failing.length} failing` : "OK") : "–"}</dd>
          </dl>
          {running && <StatesPanel views={views} />}
          {recipes.map((r) => <ProcedurePanel key={r.node} recipe={r} view={running ? views[r.node] as ProcedureView | undefined : undefined} now={lastTs} />)}
          <SectionTitle>Counts</SectionTitle>
          <div className="flex flex-col gap-1 px-3 pb-3" data-testid="live-counts">
            {counts.length === 0 && <div className="text-xs text-muted">None</div>}
            {counts.map((c) => (
              <div key={c.key} className="flex h-8 items-center justify-between rounded-md bg-raised px-2">
                <span className="truncate text-xs text-muted">{c.key}</span>
                <span className="text-lg font-semibold tabular-nums">{c.value}</span>
              </div>
            ))}
          </div>
        </aside>
        <section className="flex min-h-0 flex-col gap-3 p-3" data-testid="live-main">
          <div className="relative aspect-video max-h-[60vh] w-full shrink-0 overflow-hidden rounded-lg border border-line bg-black" data-testid="live-view">
            {running && frameUrl ? (
              <img ref={imgRef} src={frameUrl} alt="Live camera" className="absolute inset-0 h-full w-full object-contain" />
            ) : (
              <div className="absolute inset-0 text-white/70"><Empty>{status === null ? "Loading…" : running ? "Waiting for the camera…" : "Stopped"}</Empty></div>
            )}
            {running && frameUrl && showOverlay && (
              <>
                {regions.length > 0 && <RegionsOverlay videoRef={imgRef} regions={regions} />}
                {shownZones.length > 0 && <ZonesOverlay videoRef={imgRef} zones={shownZones} occupancy={occupancy} time={lastTs} />}
                {(tracks.length > 0 || boxes.length > 0) && <PoseOverlay videoRef={imgRef} tracks={tracks} boxes={boxes} time={poseTime} />}
              </>
            )}
          </div>
          <div className="flex h-7 shrink-0 items-center gap-3">
            {cameras.length > 1 && (
              <div className="inline-flex shrink-0 overflow-hidden rounded-lg border border-line" role="group" aria-label="Camera" data-testid="camera-switch">
                {cameras.map((c, i) => (
                  <button key={c.id} type="button" aria-pressed={shownCamera === c.id} onClick={() => setCameraId(i === 0 ? "" : c.id)}
                    title={`${c.connected ? "connected" : `not connected${c.error ? `: ${c.error}` : ""}`} · ${c.fps} fps · ${c.frames} frames`}
                    className={`h-7 w-16 text-xs ${i ? "border-l border-line" : ""} ${shownCamera === c.id ? "bg-accent text-accent-fg" : "bg-panel hover:bg-raised"} ${c.connected ? "" : "text-warn"}`}>{c.id}</button>
                ))}
              </div>
            )}
            <span className={zones.length || regions.length || tracks.length || boxes.length ? "" : "invisible"}><Toggle checked={showOverlay} onChange={setShowOverlay} label="Overlay" title="Draw inspected regions (dashed), zones, hands, body and objects over the camera" /></span>
            <AlertBanner alerts={open.alerts} onAcknowledged={open.refresh} />
            <Toggle checked={sound} onChange={(v) => { setSound(v); saveSound(v); if (v) beep(); }} label="Sound" title="Beep on each new alert-level alert" />
          </div>
          <div className="flex min-h-0 flex-1 flex-col rounded-lg border border-line bg-panel" data-testid="live-events">
            <div className="flex h-8 shrink-0 items-center border-b border-line px-3 text-xs font-medium">Recent events</div>
            <div className="min-h-0 flex-1 overflow-y-auto">
              <table className="w-full table-fixed text-xs">
                <tbody>
                  {events.length === 0 && <tr className="h-8"><td className="px-3 text-muted">No events</td></tr>}
                  {events.map((e) => (
                    <tr key={e.event_id} className="h-8 border-b border-line last:border-0" title={e.event_id}>
                      <td className="w-44 truncate px-3">{fmtDate(e.recorded_at)}</td>
                      <td className="w-40 truncate px-2">{e.category}</td>
                      <td className="truncate px-2">{[e.subject && `${e.subject}${e.track_id ? ` #${e.track_id}` : ""}`, e.zone_id, typeof e.evidence?.seconds === "number" ? `${e.evidence.seconds} s` : null].filter(Boolean).join(" · ") || "–"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </div>
      <StatusLine text={message.text || warning || (open.error ? `Alerts: ${open.error}` : "")} tone={message.text ? message.tone : failing.length ? "danger" : "warn"} />
    </>
  );
}
