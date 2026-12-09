// Live → Workflow: the running workflow on a read-only canvas with each node's light and peek;
// the end results (verdict, value, why) per camera, or one node's results, inputs and outputs
// over about 2 minutes, down to the model calls behind a result. Server memory only.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, errorText, type EditorRun, type Graph, type LiveNodes, type ModelCall, type NodeTick, type ResultRow } from "../api";
import { useCatalog } from "../catalog";
import { PageBar } from "../components/subtabs";
import { Button, Empty, StatusLine, Toggle } from "../components/ui";
import { ReadOnlyGraph } from "../editor/ReadOnlyGraph";
import { RunContext, STATUS_LOOK, type RunView } from "../editor/runView";
import { Latest } from "../lib/async";
import { clock, mainVerdict, valueText } from "../lib/modelCalls";
import { camerasOf, endNodes, inputKey, mergeTicks, nodeNames, otherCameraNodes } from "../lib/workflow";
import { CallDetail, Verdict } from "./ModelCallsPage";

type Tab = "results" | "in" | "out";
const TABS: { key: Tab; label: string; tip: string }[] = [
  { key: "results", label: "Results", tip: "Verdict, value and why, newest first" },
  { key: "in", label: "In", tip: "What the node got, per tick (a vision model: the pictures it sent on that tick)" },
  { key: "out", label: "Out", tip: "What the node gave, per tick (a vision model: the answers that came back on that tick)" },
];
const RESULTS = 300;
const notFound = (e: unknown) => e instanceof ApiError && e.status === 404;

type History = { runId: string; node: string; asynchronous: boolean; ticks: NodeTick[] };

export function WorkflowPage() {
  const { byType } = useCatalog();
  const [live, setLive] = useState<LiveNodes | null>(null);
  const [graph, setGraph] = useState<{ revision: number; graph: Graph } | null>(null);
  const [camera, setCamera] = useState("");
  const [selected, setSelected] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("results");
  const [auto, setAuto] = useState(true);
  const [rows, setRows] = useState<ResultRow[] | null>(null);
  const [history, setHistory] = useState<History | null>(null);
  const [pickedSeq, setPickedSeq] = useState<number | null>(null);
  const [calls, setCalls] = useState<string[] | null>(null);
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [error, setError] = useState("");
  const requests = useRef(new Latest());
  const historyRef = useRef<History | null>(null);
  historyRef.current = history;

  const shown = graph?.graph ?? null;
  const ends = useMemo(() => (shown ? endNodes(shown, byType) : []), [shown, byType]);
  const names = useMemo(() => (shown ? nodeNames(shown, byType) : new Map<string, string>()), [shown, byType]);
  const cameras = useMemo(() => (shown ? camerasOf(shown) : []), [shown]);
  const dim = useMemo(() => (shown ? otherCameraNodes(shown, camera) : new Set<string>()), [shown, camera]);
  const nameOf = useCallback((id: string) => names.get(id) ?? id, [names]);

  const load = useCallback(async () => {
    const token = requests.current.next();
    const current = () => requests.current.isCurrent(token);
    try {
      const nodes = await api.liveNodes();
      if (!current()) return;
      setLive(nodes);
      setError("");
      if (nodes.revision === null) return;
      if (tab === "results") {
        const wanted = selected ? [selected] : ends;
        if (!wanted.length) return;
        const r = await api.liveResults(wanted, RESULTS).catch((e) => (notFound(e) ? [] : Promise.reject(e)));
        if (current()) setRows(r);
      } else if (selected) {
        const kept = historyRef.current;
        const same = kept && kept.node === selected && kept.runId === nodes.run_id;
        const h = await api.liveNodeHistory(selected, same ? kept.ticks[0]?.seq ?? 0 : 0);
        if (!current()) return;
        setHistory({ runId: h.run_id, node: selected, asynchronous: h.asynchronous,
          ticks: mergeTicks(same && h.run_id === kept.runId ? kept.ticks : [], h.ticks) });
      }
    } catch (e) {
      if (current()) setError(notFound(e) ? "" : errorText(e));
    }
  }, [tab, selected, ends]);
  useEffect(() => { void load(); }, [load]);
  useEffect(() => {
    if (!auto) return;
    const t = setInterval(() => void load(), 1000);
    return () => clearInterval(t);
  }, [auto, load]);

  // The deployed graph of the revision Live runs.
  const revision = live?.revision ?? null;
  useEffect(() => {
    if (revision === null || graph?.revision === revision) return;
    let stale = false;
    api.deployment(revision).then((d) => { if (!stale) setGraph({ revision, graph: d.graph }); },
      (e) => { if (!stale) setError(`Revision ${revision}: ${errorText(e)}`); });
    return () => { stale = true; };
  }, [revision, graph?.revision]);

  useEffect(() => {
    setRows(null);
    setPickedSeq(null);
  }, [selected]);
  useEffect(() => {
    if (camera && cameras.length && !cameras.includes(camera)) setCamera("");
  }, [camera, cameras]);

  const pick = (id: string | null) => {
    setSelected(id);
    if (!id) setTab("results");
  };
  const view: RunView = useMemo(() => {
    const run: EditorRun | null = live
      ? { running: live.running, run_id: live.run_id, mode: "continuous", seq: live.seq, error: null, sources: {}, nodes: live.nodes }
      : null;
    return {
      run, pictureUrl: api.liveNodePictureUrl, expanded,
      toggle: (id) => setExpanded((old) => { const s = new Set(old); if (s.has(id)) s.delete(id); else s.add(id); return s; }),
      pinned: null, pin: (id) => { if (id) { setSelected(id); setTab("out"); } },
    };
  }, [live, expanded]);

  const visible = (rows ?? []).filter((r) => !camera || !r.camera || r.camera === camera);
  const ticks = history && history.node === selected ? history.ticks : null;
  const tick = ticks?.find((t) => t.seq === pickedSeq) ?? ticks?.[0] ?? null;
  const line = error || (!live ? "" : live.revision === null ? "Live has not run since the server started" : [
    `r${live.revision}${shown ? ` · ${shown.name}` : ""}`,
    live.running ? "running" : "stopped",
    `tick ${live.seq}`,
    tab === "results" && rows ? `${visible.length}${rows.length >= RESULTS ? "+" : ""} results` : "",
  ].filter(Boolean).join(" · "));

  return (
    <>
      <PageBar>
        <select className="field w-40" value={camera} onChange={(e) => setCamera(e.target.value)} aria-label="Camera"
          title="Show this camera's results; other cameras' nodes fade">
          <option value="">All cameras</option>
          {cameras.map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
        <div className="flex-1" />
        <Toggle checked={auto} onChange={setAuto} label="Auto" title="Refresh every second; off holds what is shown" />
        <Button className="w-20" onClick={() => void load()}>Refresh</Button>
      </PageBar>
      <div className="grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)_600px] bg-panel">
        <div className="relative min-h-0 min-w-0 border-r border-line" data-testid="workflow-graph">
          {shown ? (
            <RunContext.Provider value={view}>
              <ReadOnlyGraph graph={shown} selected={selected} onSelect={pick} dim={dim} />
            </RunContext.Provider>
          ) : <Empty>{live?.revision === null ? "Live has not run since the server started" : "Loading…"}</Empty>}
        </div>
        <div className="flex min-h-0 flex-col text-xs" data-testid="workflow-panel">
          <div className="flex h-10 shrink-0 items-center gap-2 border-b border-line px-2">
            <button type="button" className={`h-7 w-7 shrink-0 rounded-full hover:bg-raised ${selected ? "" : "invisible"}`}
              onClick={() => pick(null)} title="Back to the end results" aria-label="Back" data-testid="workflow-back">‹</button>
            <span className="min-w-0 flex-1 truncate text-sm font-medium" data-testid="workflow-title"
              title={selected ? `${nameOf(selected)}: click another node, or the canvas for the end results` : `Results of the last nodes: ${ends.map(nameOf).join(", ")}`}>
              {selected ? nameOf(selected) : "End results"}
            </span>
            <div className="inline-flex shrink-0 overflow-hidden rounded-lg border border-line" role="group" aria-label="View" data-testid="workflow-tabs">
              {TABS.map((t, i) => (
                <button key={t.key} type="button" title={selected || t.key === "results" ? t.tip : "Pick a node on the canvas"} aria-pressed={tab === t.key}
                  disabled={!selected && t.key !== "results"} onClick={() => setTab(t.key)}
                  className={`h-7 w-16 text-xs disabled:opacity-40 ${i ? "border-l border-line" : ""} ${tab === t.key ? "bg-accent text-accent-fg" : "bg-panel enabled:hover:bg-raised"}`}>{t.label}</button>
              ))}
            </div>
          </div>
          {tab === "results"
            ? <ResultsTable rows={rows === null ? null : visible} nameOf={nameOf} onCalls={setCalls} />
            : <TickView ticks={ticks} tick={tick} side={tab} asynchronous={history?.asynchronous ?? false} names={names}
              picture={tab === "out" && selected && live?.nodes[selected]?.picture ? api.liveNodePictureUrl(selected, 560, live.nodes[selected]!.seq) : null}
              onPick={setPickedSeq} />}
        </div>
      </div>
      <StatusLine text={line} tone={error ? "danger" : "muted"} />
      {calls && <CallsDialog ids={calls} onClose={() => setCalls(null)} />}
    </>
  );
}

function ResultsTable({ rows, nameOf, onCalls }: { rows: ResultRow[] | null; nameOf: (id: string) => string; onCalls: (ids: string[]) => void }) {
  return (
    <div className="min-h-0 flex-1 overflow-auto" data-testid="workflow-results">
      <table className="w-full table-fixed text-xs">
        <thead className="sticky top-0 bg-panel text-left text-muted">
          <tr className="h-8 border-b border-line">
            <th className="w-16 px-2" title="When the node gave it (this PC's clock)">Time</th>
            <th className="w-28 px-2">Node</th>
            <th className="w-32 px-2" title="What was decided or seen">Result</th>
            <th className="w-32 px-2" title="Verdict and the value read">Verdict</th>
            <th className="px-2" title="Why">Why</th>
            <th className="w-12 px-2 text-right" title="Model calls behind the result">Calls</th>
          </tr>
        </thead>
        <tbody>
          {rows === null && <tr className="h-8"><td colSpan={6} className="px-2 text-muted">Loading…</td></tr>}
          {rows?.length === 0 && <tr className="h-8"><td colSpan={6} className="px-2 text-muted">No results in the last 2 minutes</td></tr>}
          {rows?.map((r, i) => {
            const value = valueText(r.value);
            const who = [r.camera, r.who].filter(Boolean).join(" · ");
            return (
              <tr key={`${r.seq}-${r.node_id}-${i}`} className={`h-8 border-b border-line ${r.call_ids.length ? "cursor-pointer hover:bg-raised" : ""}`}
                onClick={r.call_ids.length ? () => onCalls(r.call_ids) : undefined} data-testid="result-row">
                <td className="truncate px-2 tabular-nums" title={r.ts ? `camera time ${r.ts > 1e9 ? clock(r.ts) : `${r.ts.toFixed(2)} s`}` : undefined}>{clock(r.at)}</td>
                <td className="truncate px-2" title={nameOf(r.node_id)}>{nameOf(r.node_id)}</td>
                <td className="truncate px-2" title={[r.label, who].filter(Boolean).join("\n")}>{r.label}</td>
                <td className="truncate px-2" title={`${r.verdict || "–"} ${value}`}>
                  <Verdict verdict={r.verdict || "–"} />{value !== "–" && <span className="font-mono"> {value}</span>}
                </td>
                <td className="truncate px-2 text-muted" title={r.reason}>{r.reason || "–"}</td>
                <td className="px-2 text-right tabular-nums">
                  {r.call_ids.length ? <button type="button" className="rounded-md px-1.5 text-accent hover:bg-raised" title="Show the model calls"
                    onClick={(e) => { e.stopPropagation(); onCalls(r.call_ids); }}>{r.call_ids.length}</button> : <span className="text-muted">–</span>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function tickSummary(t: NodeTick, side: "in" | "out", names: Map<string, string>): string {
  if (t.status !== "ok") return t.message || t.status;
  if (side === "in") return Object.keys(t.inputs).map((k) => inputKey(k, names)).join(", ") || "–";
  if (t.rows.length) return `${t.rows.length} result${t.rows.length > 1 ? "s" : ""}: ${[...new Set(t.rows.map((r) => r.verdict || r.label))].join(", ")}`;
  return Object.keys(t.outputs).join(", ") || "–";
}

function TickView({ ticks, tick, side, asynchronous, names, picture, onPick }: {
  ticks: NodeTick[] | null; tick: NodeTick | null; side: "in" | "out"; asynchronous: boolean; names: Map<string, string>;
  picture: string | null; onPick: (seq: number | null) => void;
}) {
  const data = !tick ? "" : side === "in"
    ? JSON.stringify(Object.fromEntries(Object.entries(tick.inputs).map(([k, v]) => [inputKey(k, names), v])), null, 2)
    : JSON.stringify(tick.outputs, null, 2);
  return (
    <div className="flex min-h-0 flex-1 flex-col" data-testid="workflow-ticks">
      <div className="h-[200px] shrink-0 overflow-y-auto border-b border-line">
        {ticks === null && <div className="flex h-8 items-center px-2 text-muted">Loading…</div>}
        {ticks?.length === 0 && <div className="flex h-8 items-center px-2 text-muted" title={asynchronous ? "A vision model runs only when it has pictures, or an answer comes back" : undefined}>Did not run in the last 2 minutes</div>}
        {ticks?.map((t, i) => {
          const look = STATUS_LOOK[t.status] ?? { color: "var(--muted)", text: t.status };
          const on = t.seq === tick?.seq;
          const summary = tickSummary(t, side, names);
          return (
            <div key={t.seq} className={`grid h-7 cursor-pointer grid-cols-[64px_12px_52px_minmax(0,1fr)] items-center gap-2 border-b border-line px-2 ${on ? "bg-raised" : "hover:bg-raised"}`}
              onClick={() => onPick(i === 0 ? null : t.seq)} aria-selected={on} data-testid="tick-row" title={`tick ${t.seq}${i === 0 ? " (newest; follows new ticks)" : ""}`}>
              <span className="tabular-nums">{clock(t.at)}</span>
              <span className="h-2 w-2 rounded-full" style={{ background: look.color }} title={look.text} />
              <span className="text-right tabular-nums text-muted">{t.ms} ms</span>
              <span className="truncate" title={summary}>{summary}</span>
            </div>
          );
        })}
      </div>
      {picture && (
        <div className="relative h-[180px] shrink-0 border-b border-line bg-black" data-testid="workflow-picture">
          <img src={picture} alt="" className="h-full w-full object-contain" title="Newest picture (older ticks keep none)" />
        </div>
      )}
      <pre className="min-h-0 flex-1 overflow-auto p-2 font-mono text-[11px] whitespace-pre-wrap select-text" data-testid="workflow-data">{data}</pre>
    </div>
  );
}

function CallsDialog({ ids, onClose }: { ids: string[]; onClose: () => void }) {
  const [calls, setCalls] = useState<(ModelCall | null)[] | null>(null);
  const [at, setAt] = useState(0);
  useEffect(() => {
    let stale = false;
    void Promise.all(ids.map((id) => api.modelCall(id).catch(() => null))).then((c) => { if (!stale) setCalls(c); });
    return () => { stale = true; };
  }, [ids]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [onClose]);
  const call = calls?.[at] ?? null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60" onClick={onClose} data-testid="calls-dialog">
      <div className="flex h-[700px] max-h-[94vh] w-[680px] max-w-[94vw] flex-col rounded-lg border border-line bg-panel" onClick={(e) => e.stopPropagation()}>
        <div className="flex h-10 shrink-0 items-center gap-2 border-b border-line px-3 text-xs">
          <span className="min-w-0 flex-1 truncate font-medium">{`Model calls (${ids.length})`}</span>
          <Button small onClick={onClose}>Close</Button>
        </div>
        <div className="grid min-h-0 flex-1 grid-cols-[180px_minmax(0,1fr)]">
          <div className="min-h-0 overflow-y-auto border-r border-line text-xs">
            {ids.map((id, i) => {
              const c = calls?.[i];
              return (
                <div key={id} className={`grid h-8 cursor-pointer grid-cols-[64px_minmax(0,1fr)] items-center gap-2 border-b border-line px-2 ${i === at ? "bg-raised" : "hover:bg-raised"}`}
                  onClick={() => setAt(i)} aria-selected={i === at} data-testid="dialog-call">
                  <span className="tabular-nums">{c ? clock(c.at) : "–"}</span>
                  <span className="truncate">{calls === null ? "…" : c ? <Verdict verdict={mainVerdict(c)} /> : <span className="text-muted">gone</span>}</span>
                </div>
              );
            })}
          </div>
          {calls === null ? <Empty>Loading…</Empty> : <CallDetail call={call} gone={!call} goneText="Gone: dropped from memory as too old" />}
        </div>
      </div>
    </div>
  );
}
