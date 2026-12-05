// Teach a prototype set from labelled demo videos and score it on test videos.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, errorText, type BenchmarkOverall, type GraphListItem, type LabelSummary, type LearningJob, type Procedure, type PrototypeSet } from "../api";
import { PageBar } from "../components/subtabs";
import { Button, fmtDate, SectionTitle, StatusLine, useConfirm, type Tone } from "../components/ui";
import { isSafeName } from "../lib/names";

const ACTIVE = new Set(["queued", "running"]);
const TONE: Record<Tone, string> = { muted: "text-muted", ok: "text-ok", warn: "text-warn", danger: "text-danger" };

function pct(v: number | undefined): string {
  return typeof v === "number" && Number.isFinite(v) ? v.toFixed(1) : "–";
}

/** The prototype set names a graph's step-matching nodes use. */
function setsInGraph(nodes: { params: Record<string, unknown> }[]): string[] {
  return nodes.map((n) => n.params.prototypes).filter((p): p is string => typeof p === "string" && p !== "");
}

function jobWhat(j: LearningJob): string {
  const r = j.request;
  if ("video_id" in r) return `labels for ${r.video_id}`;
  return j.kind === "teach" && "name" in r ? `${r.name} ← ${r.graph_name}` : r.graph_name;
}

function jobResult(j: LearningJob): { text: string; tone: Tone; tip: string } {
  if (j.status === "failed") return { text: j.error ?? "Failed", tone: "danger", tip: j.error ?? "" };
  if (j.status === "cancelled") return { text: "Cancelled", tone: "muted", tip: "" };
  if (j.status !== "done" || !j.result) return { text: "", tone: "muted", tip: "" };
  if (j.kind === "draft") {
    return { text: `${j.result.segments?.length ?? 0} segments`, tone: "ok", tip: "Loaded on the Label page" };
  }
  if (j.kind === "benchmark" && j.result.overall) {
    const o = j.result.overall;
    return { text: `F1 ${pct(o.macro_f1)} · edit ${pct(o.edit)}`, tone: "ok", tip: `${o.videos} test videos` };
  }
  const refs = Object.values(j.result.references ?? {}).reduce((a, b) => a + b, 0);
  return { text: `${refs} references`, tone: "ok", tip: Object.entries(j.result.references ?? {}).map(([k, v]) => `${k}: ${v}`).join("\n") };
}

const METRICS: [keyof BenchmarkOverall, string, string][] = [
  ["macro_f1", "Macro F1", "Per-step F1 averaged, cells of stride length"],
  ["edit", "Edit", "Step order right (100 = same sequence)"],
  ["f1@10", "F1@10", "Segments matched at 10% overlap"],
  ["f1@25", "F1@25", "Segments matched at 25% overlap"],
  ["f1@50", "F1@50", "Segments matched at 50% overlap"],
  ["accuracy", "Accuracy", "Share of cells right"],
  ["live_macro_f1", "Live F1", "Macro F1 at the tick time, as seen live"],
  ["unknown_rate", "Unknown %", "Cells the matcher was unsure about"],
  ["missing_rate", "Missing %", "Cells with no prediction (window not full yet)"],
];

/** Fixed slot under the jobs table: scores of the selected finished job, or a hint. */
function JobDetails({ job }: { job: LearningJob | null }) {
  if (!job || job.status !== "done" || job.kind === "draft") {
    return <div className="flex h-[290px] shrink-0 items-center justify-center rounded-lg border border-line bg-panel text-muted" data-testid="job-details">{!job ? "Select a finished job" : job.kind === "draft" && job.status === "done" ? "Draft segments are reviewed on the Label page" : job.status}</div>;
  }
  const o = job.result?.overall;
  return (
    <div className="grid h-[290px] shrink-0 grid-cols-2 gap-3" data-testid="job-details">
      <div className="min-h-0 overflow-y-auto rounded-lg border border-line bg-panel">
        <SectionTitle>{job.kind === "benchmark" ? "Scores" : "References per step"}</SectionTitle>
        <table className="w-full table-fixed text-xs">
          <tbody>
            {o
              ? METRICS.map(([k, label, tip]) => (
                  <tr key={k} className="h-7 border-t border-line" title={tip}>
                    <td className="px-3 text-muted">{label}</td>
                    <td className="px-3 text-right tabular-nums">{pct(o[k] as number)}</td>
                  </tr>
                ))
              : Object.entries(job.result?.references ?? {}).map(([k, v]) => (
                  <tr key={k} className="h-7 border-t border-line">
                    <td className="truncate px-3 text-muted">{k}</td>
                    <td className="px-3 text-right tabular-nums">{v}</td>
                  </tr>
                ))}
          </tbody>
        </table>
      </div>
      <div className="min-h-0 overflow-y-auto rounded-lg border border-line bg-panel">
        <SectionTitle>{o ? "F1 per step" : "Videos"}</SectionTitle>
        <table className="w-full table-fixed text-xs">
          <tbody>
            {o
              ? Object.entries(o.per_class_f1).map(([k, v]) => (
                  <tr key={k} className="h-7 border-t border-line">
                    <td className="truncate px-3 text-muted">{k}</td>
                    <td className="px-3 text-right tabular-nums">{pct(v)}</td>
                  </tr>
                ))
              : ((job.result?.sources as { video_id: string; windows: number }[] | undefined) ?? []).map((s) => (
                  <tr key={s.video_id} className="h-7 border-t border-line" title="Windows kept for teaching">
                    <td className="truncate px-3 font-mono text-muted">{s.video_id}</td>
                    <td className="px-3 text-right tabular-nums">{s.windows}</td>
                  </tr>
                ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function TeachPage() {
  const [procedures, setProcedures] = useState<Procedure[] | null>(null);
  const [procedureId, setProcedureId] = useState("");
  const [graphs, setGraphs] = useState<GraphListItem[] | null>(null);
  const [graphName, setGraphName] = useState("");
  const [graphSets, setGraphSets] = useState<string[] | null>(null);
  const [labels, setLabels] = useState<LabelSummary[]>([]);
  const [sets, setSets] = useState<PrototypeSet[] | null>(null);
  const [jobs, setJobs] = useState<LearningJob[] | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const [armed, confirm] = useConfirm();

  const loadSets = useCallback(() => api.prototypes().then(setSets, (e) => { setSets([]); setStatus({ text: `Sets: ${errorText(e)}`, tone: "danger" }); }), []);
  // Only the newest jobs request may set the list, so a slow older reply never hides a new job.
  const jobsSeq = useRef(0);
  const loadJobs = useCallback(async (signal?: AbortSignal) => {
    const seq = ++jobsSeq.current;
    try {
      const list = await api.learningJobs(signal);
      if (seq === jobsSeq.current) setJobs(list);
    } catch (e) {
      if (!signal?.aborted && seq === jobsSeq.current) setStatus({ text: `Jobs: ${errorText(e)}`, tone: "danger" });
    }
  }, []);
  const [graphTick, setGraphTick] = useState(0); // Refresh re-reads the selected graph too
  const loadAll = useCallback(() => {
    api.procedures().then((p) => { setProcedures(p); setProcedureId((c) => c || p[0]?.id || ""); }, (e) => { setProcedures([]); setStatus({ text: `Procedures: ${errorText(e)}`, tone: "danger" }); });
    api.graphs().then((g) => { setGraphs(g); setGraphName((c) => c || (g.find((x) => x.name === "steps-vjepa2") ?? g[0])?.name || ""); }, (e) => { setGraphs([]); setStatus({ text: `Graphs: ${errorText(e)}`, tone: "danger" }); });
    api.labelSummaries().then(setLabels, (e) => setStatus({ text: `Labels: ${errorText(e)}`, tone: "danger" }));
    void loadSets();
    void loadJobs();
    setGraphTick((n) => n + 1);
  }, [loadSets, loadJobs]);
  useEffect(loadAll, [loadAll]);

  // Default set name: the procedure id, until the user types one.
  const typed = useRef(false);
  useEffect(() => { if (!typed.current) setName(procedureId); }, [procedureId]);

  useEffect(() => {
    setGraphSets(null);
    if (!graphName) return;
    let live = true;
    api.graph(graphName).then((g) => live && setGraphSets(setsInGraph(g.nodes)), () => live && setGraphSets([]));
    return () => { live = false; };
  }, [graphName, graphTick]);

  // Poll while a job is queued or running; reload the sets when a teach job finishes.
  const anyActive = jobs?.some((j) => ACTIVE.has(j.status)) ?? false;
  const doneTeach = jobs?.filter((j) => j.kind === "teach" && j.status === "done").length ?? 0;
  useEffect(() => {
    if (!anyActive) return;
    const ctrl = new AbortController();
    let t: ReturnType<typeof setTimeout>;
    const tick = () => { t = setTimeout(() => void loadJobs(ctrl.signal).finally(() => !ctrl.signal.aborted && tick()), 1000); };
    tick(); // the next poll starts 1 s after the last reply, so a slow server is never flooded
    return () => { clearTimeout(t); ctrl.abort(); };
  }, [anyActive, loadJobs]);
  useEffect(() => { if (doneTeach) void loadSets(); }, [doneTeach, loadSets]);

  const counts = useMemo(() => {
    const mine = labels.filter((l) => l.procedure_id === procedureId);
    return { demo: mine.filter((l) => l.role === "demo").length, test: mine.filter((l) => l.role === "test").length };
  }, [labels, procedureId]);
  const nameOk = isSafeName(name);
  const replaces = sets?.some((s) => s.name === name) ?? false;
  const benchSet = graphSets?.[0];
  const teachKey = `teach:${procedureId}:${graphName}:${name}`; // a confirm is for these exact inputs

  const run = async (kind: "teach" | "benchmark") => {
    setBusy(true);
    try {
      const job = kind === "teach"
        ? await api.teach({ name, graph_name: graphName, procedure_id: procedureId })
        : await api.benchmark({ graph_name: graphName, procedure_id: procedureId });
      setSelected(job.id);
      setJobs((list) => [job, ...(list ?? []).filter((j) => j.id !== job.id)]);
      setStatus({ text: kind === "teach" ? `Teaching ${name}` : `Benchmarking ${graphName}`, tone: "muted" });
      await loadJobs();
    } catch (e) {
      setStatus({ text: `${kind === "teach" ? "Teach" : "Benchmark"}: ${errorText(e)}`, tone: "danger" });
    } finally {
      setBusy(false);
    }
  };
  const cancel = async (id: string) => {
    try {
      await api.cancelJob(id);
      await loadJobs();
    } catch (e) {
      setStatus({ text: `Cancel: ${errorText(e)}`, tone: "danger" });
    }
  };

  const job = jobs?.find((j) => j.id === selected) ?? null;
  const teachTip = !counts.demo ? "No demo videos labelled for this procedure" : !nameOk ? "Set name: letters, digits, - and _" : `Teach from ${counts.demo} demo videos${replaces ? `; replaces set ${name}` : ""}`;
  const benchTip = !benchSet ? "The graph uses no taught set (Editor → Match taught steps → Prototypes)" : !counts.test ? "No test videos labelled for this procedure" : `Score set ${benchSet} on ${counts.test} test videos`;

  return (
    <>
      <PageBar>
        <div className="flex-1" />
        <Button onClick={loadAll} title="Reload">Refresh</Button>
      </PageBar>
      <div className="grid min-h-0 flex-1 grid-cols-[280px_minmax(0,1fr)]">
        <aside className="flex min-h-0 flex-col border-r border-line bg-panel" data-testid="teach-left">
          <SectionTitle>Procedure</SectionTitle>
          <div className="px-3">
            <select className="field w-full" value={procedureId} aria-label="Procedure" onChange={(e) => setProcedureId(e.target.value)} disabled={!procedures?.length}>
              {!procedures?.length && <option value="">{procedures === null ? "Loading…" : "No procedures"}</option>}
              {procedures?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
            </select>
          </div>
          <div className="flex h-6 items-center px-3 text-xs text-muted" data-testid="video-counts" title="Labelled videos (Label page)">
            {counts.demo} demo · {counts.test} test
          </div>
          <SectionTitle>Graph</SectionTitle>
          <div className="px-3">
            <select className="field w-full" value={graphName} aria-label="Graph" onChange={(e) => setGraphName(e.target.value)} disabled={!graphs?.length}>
              {!graphs?.length && <option value="">{graphs === null ? "Loading…" : "No graphs"}</option>}
              {graphs?.map((g) => <option key={g.name} value={g.name} title={g.title}>{g.name}</option>)}
            </select>
          </div>
          <div className="flex h-6 items-center truncate px-3 text-xs text-muted" title="Set the graph's step matching uses">
            {graphSets === null ? "" : benchSet ? `Uses set ${benchSet}` : "Uses no set"}
          </div>
          <SectionTitle>Set name</SectionTitle>
          <div className="px-3">
            <input className="field w-full" value={name} aria-label="Set name" aria-invalid={!nameOk} title="Letters, digits, - and _"
              onChange={(e) => { typed.current = true; setName(e.target.value); }} />
          </div>
          <div className="flex flex-col gap-2 p-3">
            <Button variant="primary" className="w-full" disabled={busy || !graphName || !procedureId || !counts.demo || !nameOk} title={teachTip}
              onClick={() => (replaces ? confirm(teachKey, () => void run("teach")) : void run("teach"))}>
              {armed === teachKey ? `Replace ${name}?` : "Teach"}
            </Button>
            <Button className="w-full" disabled={busy || !graphName || !procedureId || !counts.test || !benchSet} title={benchTip} onClick={() => void run("benchmark")}>Benchmark</Button>
          </div>
        </aside>
        <section className="flex min-h-0 flex-col gap-3 p-3" data-testid="teach-main">
          <div className="flex h-[232px] shrink-0 flex-col rounded-lg border border-line bg-panel" data-testid="jobs">
            <SectionTitle>Jobs</SectionTitle>
            <div className="min-h-0 flex-1 overflow-y-auto">
            <table className="w-full table-fixed text-xs">
              <thead className="sticky top-0 bg-panel text-left text-muted">
                <tr className="h-7 border-y border-line">
                  <th className="w-24 px-2">Kind</th><th className="px-2">What</th><th className="w-28 px-2">Procedure</th>
                  <th className="w-32 px-2">Status</th><th className="w-44 px-2">Result</th><th className="w-36 px-2">Queued</th><th className="w-20" />
                </tr>
              </thead>
              <tbody>
                {jobs === null && <tr className="h-8"><td colSpan={7} className="px-2 text-muted">Loading…</td></tr>}
                {jobs?.length === 0 && <tr className="h-8"><td colSpan={7} className="px-2 text-muted">No jobs</td></tr>}
                {jobs?.map((j) => {
                  const r = jobResult(j);
                  return (
                    <tr key={j.id} className={`h-8 cursor-pointer border-b border-line last:border-0 ${selected === j.id ? "bg-raised" : "hover:bg-raised"}`} onClick={() => setSelected(j.id)} data-testid={`job-${j.id}`}>
                      <td className="px-2">{j.kind}</td>
                      <td className="truncate px-2" title={jobWhat(j)}>{jobWhat(j)}</td>
                      <td className="truncate px-2">{j.request.procedure_id}</td>
                      <td className="px-2">
                        {j.status === "running" ? (
                          <div className="flex items-center gap-2" title={`${Math.round(j.progress * 100)}%`}>
                            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-line"><div className="h-full bg-accent" style={{ width: `${Math.round(j.progress * 100)}%` }} /></div>
                            <span className="w-8 text-right tabular-nums">{Math.round(j.progress * 100)}%</span>
                          </div>
                        ) : j.status}
                      </td>
                      <td className={`truncate px-2 ${TONE[r.tone]}`} title={r.tip}>{r.text}</td>
                      <td className="truncate px-2">{fmtDate(j.created_at)}</td>
                      <td className="px-1 text-right">
                        <Button small variant="ghost" className="w-16" style={{ visibility: ACTIVE.has(j.status) ? "visible" : "hidden" }}
                          onClick={(e) => { e.stopPropagation(); void cancel(j.id); }} title="Stop this job; nothing is saved">Cancel</Button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            </div>
          </div>
          <JobDetails job={job} />
          <div className="flex min-h-0 flex-1 flex-col rounded-lg border border-line bg-panel" data-testid="sets">
            <SectionTitle>Taught sets</SectionTitle>
            <div className="min-h-0 flex-1 overflow-y-auto">
            <table className="w-full table-fixed text-xs">
              <thead className="sticky top-0 bg-panel text-left text-muted">
                <tr className="h-7 border-y border-line">
                  <th className="w-40 px-2">Name</th><th className="w-28 px-2">Procedure</th><th className="w-40 px-2">Model</th><th className="px-2">References</th><th className="w-36 px-2">Taught</th>
                </tr>
              </thead>
              <tbody>
                {sets === null && <tr className="h-8"><td colSpan={5} className="px-2 text-muted">Loading…</td></tr>}
                {sets?.length === 0 && <tr className="h-8"><td colSpan={5} className="px-2 text-muted">No sets</td></tr>}
                {sets?.map((s) => {
                  const refs = Object.entries(s.references ?? {}).map(([k, v]) => `${k} ${v}`).join(" · ");
                  return (
                    <tr key={s.name} className="h-8 border-b border-line last:border-0">
                      <td className="truncate px-2 font-medium">{s.name}</td>
                      {s.error ? <td colSpan={4} className="truncate px-2 text-danger" title={s.error}>{s.error}</td> : (
                        <>
                          <td className="truncate px-2">{s.procedure_id}</td>
                          <td className="truncate px-2" title={s.encoder_id}>{s.encoder_id}</td>
                          <td className="truncate px-2" title={refs}>{refs}</td>
                          <td className="truncate px-2">{fmtDate(s.created_at)}</td>
                        </>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
            </div>
          </div>
        </section>
      </div>
      <StatusLine text={status.text} tone={status.tone} />
    </>
  );
}
