// Run a saved graph on a video and inspect per-node outputs on a timeline aligned to the video.
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, errorText, type GraphListItem, type Labels, type Procedure, type Run, type Video } from "../api";
import { useCatalog } from "../catalog";
import { PoseOverlay, Timeline, useVideoTime, VideoSlot, ZonesOverlay, type LaneSpec } from "../components/media";
import { Button, fmtDate, SectionTitle, StatusLine, Toggle, type Tone } from "../components/ui";
import { backoffMs, Latest } from "../lib/async";
import { boxTracks, fpsGaps, lastBoxTracks } from "../lib/boxes";
import { COLORS, handRuns, poseTracks, type PoseTrack } from "../lib/pose";
import { labelColor, lanesFromTicks, timeToX, type Lane } from "../lib/timeline";
import { zoneOccupancy, zonesFromGraph } from "../lib/zones";

const POLL_MS = 1000;

function laneSpec(lane: Lane, duration: number): LaneSpec {
  if (lane.kind === "signal") {
    const max = lane.max > 0 ? lane.max : 1;
    return {
      key: lane.key, label: lane.key, title: `${lane.key} · signal score (max ${lane.max.toFixed(3)}); shaded where true`,
      render: (w, h) => {
        const pts = lane.points.map((p) => `${timeToX(p.ts, duration, w).toFixed(1)},${(h - 3 - (p.score / max) * (h - 6)).toFixed(1)}`).join(" ");
        return (
          <svg width={w} height={h} className="absolute inset-0">
            {lane.points.map((p, i) => {
              if (!p.value) return null;
              const next = lane.points[i + 1];
              const x0 = timeToX(p.ts, duration, w);
              const x1 = next ? timeToX(next.ts, duration, w) : x0 + 2;
              return <rect key={i} x={x0} width={Math.max(1, x1 - x0)} y={0} height={h} fill="var(--accent)" opacity={0.15} />;
            })}
            <polyline points={pts} fill="none" stroke="var(--accent)" strokeWidth={1.5} />
          </svg>
        );
      },
    };
  }
  if (lane.kind === "count") {
    const max = lane.max > 0 ? lane.max : 1;
    const last = lane.points.at(-1);
    return {
      key: lane.key, label: `${lane.key} ${last ? last.value : ""}`.trim(), title: `${lane.key} · count, ${last?.value ?? 0} at the end`,
      render: (w, h) => {
        const y = (v: number) => (h - 3 - (v / max) * (h - 6)).toFixed(1);
        let d = "";
        lane.points.forEach((p, i) => {
          const x = timeToX(p.ts, duration, w).toFixed(1);
          d += i === 0 ? `M${x} ${y(p.value)}` : ` H${x} V${y(p.value)}`;
        });
        return (
          <svg width={w} height={h} className="absolute inset-0">
            <path d={d} fill="none" stroke="var(--accent)" strokeWidth={1.5} />
          </svg>
        );
      },
    };
  }
  if (lane.kind === "events") {
    return {
      key: lane.key, label: lane.key, title: `${lane.key} · ${lane.events.length} events`,
      render: (w, h) => (
        <svg width={w} height={h} className="absolute inset-0">
          {lane.events.map((e, i) => {
            const x = timeToX(e.ts, duration, w);
            return (
              <g key={i}>
                <title>{`${e.category} @ ${e.ts.toFixed(2)}s${e.score !== null ? ` · score ${e.score.toFixed(3)}` : ""}${e.detail ? `
${e.detail}` : ""}`}</title>
                <path d={`M${x} ${h / 2 - 6} L${x + 6} ${h / 2} L${x} ${h / 2 + 6} L${x - 6} ${h / 2} Z`} fill={labelColor(e.category)} stroke="var(--panel)" />
              </g>
            );
          })}
        </svg>
      ),
    };
  }
  return {
    key: lane.key, label: lane.key, title: `${lane.key} · action labels`,
    render: (w, h) => (
      <svg width={w} height={h} className="absolute inset-0">
        {lane.segments.map((s, i) => {
          const x0 = timeToX(s.start, duration, w);
          const x1 = timeToX(s.end, duration, w);
          return (
            <g key={i}>
              <title>{`${s.label} ${s.start.toFixed(2)}–${s.end.toFixed(2)}s`}</title>
              <rect x={x0} y={4} width={Math.max(1, x1 - x0)} height={h - 8} rx={3} fill={labelColor(s.label, s.unknown)} />
            </g>
          );
        })}
      </svg>
    ),
  };
}

function poseLane(track: PoseTrack, duration: number): LaneSpec {
  const runs = handRuns(track).filter((r) => r.hands > 0);
  // The timeline calls render on every playhead move; the bars only change with the size.
  let drawn: { w: number; h: number; svg: ReactNode } | null = null;
  return {
    key: track.key, label: track.key, title: `${track.key} · hands seen (bar height: 0, 1, 2+) · ${track.model}`,
    render: (w, h) => {
      if (drawn?.w !== w || drawn.h !== h) {
        drawn = { w, h, svg: (
          <svg width={w} height={h} className="absolute inset-0">
            {runs.map((r, i) => {
              const x0 = timeToX(r.start, duration, w);
              const bar = (r.hands / 2) * (h - 6);
              return <rect key={i} x={x0} y={h - 3 - bar} width={Math.max(1, timeToX(r.end, duration, w) - x0)} height={bar} fill={COLORS.left_hand} opacity={0.7} />;
            })}
          </svg>
        ) };
      }
      return drawn.svg;
    },
  };
}

export function labelLane(labels: Labels, procedure: Procedure | undefined, duration: number): LaneSpec {
  const name = (id: string) => procedure?.steps.find((s) => s.id === id)?.name ?? id;
  return {
    key: "labels", label: `labels (${labels.role})`, title: `Reference labels · ${procedure?.name ?? labels.procedure_id}`,
    render: (w, h) => (
      <svg width={w} height={h} className="absolute inset-0">
        {labels.segments.map((s, i) => {
          const x0 = timeToX(s.start_s, duration, w);
          const x1 = timeToX(s.end_s, duration, w);
          return (
            <g key={i}>
              <title>{`${name(s.step_id)} ${s.start_s.toFixed(2)}–${s.end_s.toFixed(2)}s`}</title>
              <rect x={x0} y={4} width={Math.max(1, x1 - x0)} height={h - 8} rx={3} fill={labelColor(s.step_id)} opacity={0.85} />
              {x1 - x0 > 40 && <text x={x0 + 4} y={h / 2 + 4} fontSize={10} fill="#fff">{name(s.step_id)}</text>}
            </g>
          );
        })}
      </svg>
    ),
  };
}

export function RunPage() {
  const { byType } = useCatalog();
  const [videos, setVideos] = useState<Video[] | null>(null);
  const [graphs, setGraphs] = useState<GraphListItem[] | null>(null);
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [videoId, setVideoId] = useState("");
  const [graphName, setGraphName] = useState("");
  const [stride, setStride] = useState("0.5");
  const [storeEvents, setStoreEvents] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [run, setRun] = useState<Run | null>(null);
  const [labels, setLabels] = useState<Labels | null>(null);
  const [procedures, setProcedures] = useState<Procedure[]>([]);
  const [status, setStatus] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const [uploading, setUploading] = useState(false);
  const [starting, setStarting] = useState(false);
  const startingRef = useRef(false);
  const opens = useRef(new Latest());
  const fileInput = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  const loadRuns = useCallback(() => api.runs().then(setRuns, (e) => { setRuns([]); setStatus({ text: `Runs: ${errorText(e)}`, tone: "danger" }); }), []);
  const loadVideos = useCallback(async () => {
    try {
      const v = await api.videos();
      setVideos(v);
      return v;
    } catch (e) {
      setVideos([]);
      setStatus({ text: `Videos: ${errorText(e)}`, tone: "danger" });
      return [];
    }
  }, []);

  useEffect(() => {
    void loadVideos().then((v) => v[0] && setVideoId((cur) => cur || v[0]!.id));
    api.graphs().then((g) => { setGraphs(g); if (g[0]) setGraphName((cur) => cur || g[0]!.name); }, (e) => { setGraphs([]); setStatus({ text: `Graphs: ${errorText(e)}`, tone: "danger" }); });
    api.procedures().then(setProcedures, () => setProcedures([]));
    void loadRuns();
  }, [loadVideos, loadRuns]);

  const shownVideoId = run?.video_id ?? videoId;
  const video = videos?.find((v) => v.id === shownVideoId);

  useEffect(() => {
    setLabels(null);
    if (!shownVideoId) return;
    const ctrl = new AbortController();
    api.labels(shownVideoId, ctrl.signal).then((l) => !ctrl.signal.aborted && setLabels(l), () => {});
    return () => ctrl.abort();
  }, [shownVideoId]);

  // Poll while the run is queued or running.
  const runId = run?.id;
  const runActive = run?.status === "queued" || run?.status === "running";
  // A failed poll retries with backoff; leaving the page or the run aborts the loop and any fetch in flight.
  useEffect(() => {
    if (!runId || !runActive) return;
    const ctrl = new AbortController();
    let timer = 0;
    let failures = 0;
    const poll = async () => {
      try {
        const r = await api.run(runId, ctrl.signal);
        if (ctrl.signal.aborted) return;
        failures = 0;
        setRun((cur) => (cur?.id === r.id ? r : cur));
        if (r.status === "done" || r.status === "failed") {
          void loadRuns();
          setStatus({ text: "", tone: "muted" });
          return; // runActive turns false and this effect ends
        }
        timer = window.setTimeout(poll, POLL_MS);
      } catch (e) {
        if (ctrl.signal.aborted) return;
        failures++;
        const wait = backoffMs(failures);
        setStatus({ text: `Run: ${errorText(e)} · retrying in ${wait / 1000} s`, tone: "warn" });
        timer = window.setTimeout(poll, wait);
      }
    };
    timer = window.setTimeout(poll, POLL_MS);
    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [runId, runActive, loadRuns]);

  const start = async () => {
    if (startingRef.current) return; // a second click before the POST returns must not queue a duplicate
    const s = Number(stride);
    if (!(s > 0 && s <= 10)) return setStatus({ text: "Stride: 0 < s ≤ 10", tone: "danger" });
    startingRef.current = true;
    setStarting(true);
    try {
      const r = await api.startRun({ video_id: videoId, graph_name: graphName, stride_s: s, store_events: storeEvents });
      setRun(r);
      setStatus({ text: `Started run ${r.id}`, tone: "muted" });
      void loadRuns();
    } catch (e) {
      setStatus({ text: `Start: ${errorText(e)}`, tone: "danger" });
    } finally {
      startingRef.current = false;
      setStarting(false);
    }
  };

  const openRun = async (id: string) => {
    const token = opens.current.next();
    try {
      const r = await api.run(id);
      if (!opens.current.isCurrent(token)) return; // a later click won
      setRun(r);
      setVideoId(r.video_id);
      setStatus({ text: "", tone: "muted" });
    } catch (e) {
      if (opens.current.isCurrent(token)) setStatus({ text: `Run: ${errorText(e)}`, tone: "danger" });
    }
  };

  const upload = async (file: File) => {
    setUploading(true);
    setStatus({ text: `Uploading ${file.name}…`, tone: "muted" });
    try {
      const v = await api.uploadVideo(file);
      await loadVideos();
      setRun(null);
      setVideoId(v.id);
      setStatus({ text: `Uploaded ${v.name}`, tone: "ok" });
    } catch (e) {
      setStatus({ text: `Upload: ${errorText(e)}`, tone: "danger" });
    } finally {
      setUploading(false);
    }
  };

  const { time, duration: metaDuration } = useVideoTime(videoRef, shownVideoId || null);
  const duration = metaDuration || video?.duration_s || 0;

  const portType = useMemo(() => {
    const typeOfNode = new Map(run?.graph.nodes.map((n) => [n.id, n.type]) ?? []);
    return (node: string, port: string) => byType.get(typeOfNode.get(node) ?? "")?.outputs.find((p) => p.name === port)?.type ?? null;
  }, [run, byType]);
  const tracks = useMemo(() => (run?.ticks ? poseTracks(run.ticks, portType) : []), [run, portType]);
  const zones = useMemo(() => (run ? zonesFromGraph(run.graph) : []), [run]);
  // A zone still occupied at the last processed tick is shown up to that tick, not beyond.
  const occupancy = useMemo(() => zoneOccupancy(run?.ticks ?? [], run?.ticks?.at(-1)?.ts ?? 0), [run]);
  const boxes = useMemo(() => (run?.ticks ? lastBoxTracks(boxTracks(run.ticks, portType, fpsGaps(run.graph, byType)), run.graph) : []), [run, portType, byType]);
  const hasOverlay = tracks.length > 0 || zones.length > 0 || boxes.length > 0;

  const lanes = useMemo<LaneSpec[]>(() => {
    const out: LaneSpec[] = [];
    if (labels) out.push(labelLane(labels, procedures.find((p) => p.id === labels.procedure_id), duration));
    if (run?.ticks) {
      // Step lanes sit next to the reference labels so they can be compared.
      const runLanes = lanesFromTicks(run.ticks, run.stride_s, portType);
      for (const lane of [...runLanes.filter((l) => l.kind === "actions"), ...runLanes.filter((l) => l.kind !== "actions")]) out.push(laneSpec(lane, duration));
    }
    for (const track of tracks) out.push(poseLane(track, duration));
    return out;
  }, [labels, procedures, run, portType, tracks, duration]);

  const seek = (t: number) => { if (videoRef.current) videoRef.current.currentTime = t; };
  const progress = run ? (run.status === "done" ? 1 : run.progress) : 0;
  const runText = !run ? "" : run.status === "failed" ? `Failed: ${run.error ?? "unknown error"}` : run.status === "done" ? `Done · ${run.ticks?.length ?? 0} ticks${run.store_events ? "" : " · preview"}` : `${run.status === "queued" ? "Queued" : "Running"} ${Math.round(run.progress * 100)}%`;
  const graphTitle = (r: Run) => r.graph.name || "graph";

  return (
    <>
      <div className="grid min-h-0 flex-1 grid-cols-[280px_minmax(0,1fr)]">
        <aside className="flex min-h-0 flex-col border-r border-line bg-panel" data-testid="run-left">
          <SectionTitle>Run</SectionTitle>
          <div className="flex flex-col gap-2 px-3 pb-3">
            <div className="flex gap-2">
              <select className="field flex-1" value={videoId} aria-label="Video" title="Video" onChange={(e) => { opens.current.invalidate(); setVideoId(e.target.value); setRun(null); }} disabled={!videos?.length}>
                {!videos?.length && <option value="">{videos === null ? "Loading…" : "No videos"}</option>}
                {videos?.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}
              </select>
              <Button className="w-20" disabled={uploading} onClick={() => fileInput.current?.click()} title="Upload a video file">{uploading ? "…" : "Upload"}</Button>
              <input ref={fileInput} type="file" accept="video/*" hidden onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) void upload(f); }} />
            </div>
            <select className="field" value={graphName} aria-label="Graph" title="Saved graph" onChange={(e) => setGraphName(e.target.value)} disabled={!graphs?.length}>
              {!graphs?.length && <option value="">{graphs === null ? "Loading…" : "No graphs"}</option>}
              {graphs?.map((g) => <option key={g.name} value={g.name}>{g.name}</option>)}
            </select>
            <div className="flex items-center gap-2">
              <label htmlFor="stride" className="text-xs text-muted" title="Seconds between ticks (0 < s ≤ 10)">Stride</label>
              <input id="stride" className="field w-16" value={stride} onChange={(e) => setStride(e.target.value)} inputMode="decimal" />
              <Toggle checked={storeEvents} onChange={setStoreEvents} label="Store" title="Write events to the event database (off = preview)" />
              <Button variant="primary" className="ml-auto w-16" disabled={!videoId || !graphName || runActive || starting} onClick={() => void start()}>Start</Button>
            </div>
          </div>
          <SectionTitle right={<Button small variant="ghost" onClick={() => void loadRuns()} title="Refresh">↻</Button>}>Runs</SectionTitle>
          <div className="min-h-0 flex-1 overflow-y-auto pb-2" data-testid="run-list">
            {runs === null && <div className="px-3 text-muted">Loading…</div>}
            {runs?.length === 0 && <div className="px-3 text-muted">No runs</div>}
            {runs?.map((r) => {
              const v = videos?.find((x) => x.id === r.video_id);
              return (
                <button key={r.id} type="button" onClick={() => void openRun(r.id)} title={`${r.id}\n${fmtDate(r.created_at)}${r.error ? `\n${r.error}` : ""}`}
                  className={`mx-2 flex h-10 w-[calc(100%-16px)] flex-col justify-center rounded-md px-2 text-left ${r.id === run?.id ? "bg-accent text-accent-fg" : "hover:bg-raised"}`}>
                  <span className="flex w-full gap-2"><span className="truncate">{graphTitle(r)}</span><span className={`ml-auto shrink-0 text-[11px] ${r.status === "failed" ? "text-danger" : ""}`}>{r.status}</span></span>
                  <span className="w-full truncate text-[11px] opacity-75">{v?.name ?? r.video_id} · {fmtDate(r.created_at)}</span>
                </button>
              );
            })}
          </div>
        </aside>
        <section className="flex min-h-0 flex-col gap-3 overflow-y-auto p-3" data-testid="run-main">
          <VideoSlot videoRef={videoRef} src={shownVideoId ? api.videoFileUrl(shownVideoId) : null} empty={videos === null ? "Loading…" : "No videos"}
            overlay={showOverlay && hasOverlay ? (
              <>
                {zones.length > 0 && <ZonesOverlay videoRef={videoRef} zones={zones} occupancy={occupancy} time={time} />}
                {(tracks.length > 0 || boxes.length > 0) && <PoseOverlay videoRef={videoRef} tracks={tracks} boxes={boxes} time={time} />}
              </>
            ) : null} />
          <div className="flex h-7 shrink-0 items-center gap-3" data-testid="run-progress">
            <div className="h-2 flex-1 overflow-hidden rounded-full bg-line" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress * 100)}>
              <div className={`h-full transition-[width] ${run?.status === "failed" ? "bg-danger" : "bg-accent"}`} style={{ width: `${progress * 100}%` }} />
            </div>
            <span className={hasOverlay ? "" : "invisible"}><Toggle checked={showOverlay} onChange={setShowOverlay} label="Overlay" title="Draw zones, hands, body and objects over the video" /></span>
            <span className={`w-64 truncate text-xs ${run?.status === "failed" ? "text-danger" : "text-muted"}`} title={run?.summary ? JSON.stringify(run.summary, null, 1) : runText}>{runText || "No run"}</span>
          </div>
          <Timeline duration={duration} time={time} onSeek={seek} lanes={lanes} empty={run ? "No drawable outputs" : "Start or pick a run"} />
        </section>
      </div>
      <StatusLine text={status.text} tone={status.tone} />
    </>
  );
}
