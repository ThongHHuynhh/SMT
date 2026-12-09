// Results → Model calls: what each vision model was given (pictures, prompt), what it said and
// the verdict read from it, for Live and editor runs. Kept in server memory only.
import { useCallback, useEffect, useRef, useState } from "react";
import { api, errorText, type ModelCall, type ModelCallStats } from "../api";
import { PageBar } from "../components/subtabs";
import { Button, Empty, StatusLine, Toggle, useConfirm, type Tone } from "../components/ui";
import { Latest } from "../lib/async";
import { clock, mainVerdict, NO_VERDICT, sizeText, tally, valueText, verdictTone } from "../lib/modelCalls";

type Source = "" | "live" | "editor";
const SOURCES: { key: Source; label: string; tip: string }[] = [
  { key: "", label: "All", tip: "Live and editor runs" },
  { key: "live", label: "Live", tip: "The deployed graph on the station cameras" },
  { key: "editor", label: "Editor", tip: "Test runs of the editor canvas" },
];
const LIMIT = 200;
const TONE_TEXT: Record<Tone, string> = { ok: "text-ok", warn: "text-warn", danger: "text-danger", muted: "text-muted" };

export function Verdict({ verdict }: { verdict: string }) {
  return <span className={TONE_TEXT[verdictTone(verdict)]}>{verdict}</span>;
}

export function ModelCallsPage() {
  const [calls, setCalls] = useState<ModelCall[] | null>(null);
  const [stats, setStats] = useState<ModelCallStats | null>(null);
  const [source, setSource] = useState<Source>("");
  const [node, setNode] = useState("");
  const [nodes, setNodes] = useState<string[]>([]);
  const [auto, setAuto] = useState(true);
  const [picked, setPicked] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [armed, confirm] = useConfirm();
  const requests = useRef(new Latest());

  const load = useCallback(async () => {
    const token = requests.current.next();
    try {
      const r = await api.modelCalls({ source, node_id: node, limit: LIMIT });
      if (!requests.current.isCurrent(token)) return;
      setCalls(r.calls);
      setStats(r.stats);
      setError("");
      setNodes((old) => {
        const seen = new Set([...old, ...r.calls.map((c) => c.node_id)]);
        return seen.size === old.length ? old : [...seen].sort();
      });
    } catch (e) {
      if (requests.current.isCurrent(token)) setError(`Model calls: ${errorText(e)}`);
    }
  }, [source, node]);
  useEffect(() => { void load(); }, [load]);
  useEffect(() => {
    if (!auto) return;
    const t = setInterval(() => void load(), 2000);
    return () => clearInterval(t);
  }, [auto, load]);

  const clear = async () => {
    try {
      await api.clearModelCalls();
      setNodes([]);
      setNode("");
      setPicked(null);
      await load();
    } catch (e) {
      setError(`Clear: ${errorText(e)}`);
    }
  };

  const call = calls?.find((c) => c.call_id === picked) ?? null;
  const counts = calls ? tally(calls) : [];
  const line = error || (calls === null ? "" : [
    `${calls.length}${calls.length === LIMIT ? "+" : ""} calls`,
    ...counts.map(([v, n]) => `${n} ${v}`),
    stats ? `memory ${stats.kept}/${stats.max_calls} · ${sizeText(stats.bytes)}${stats.dropped ? ` · ${stats.dropped} dropped` : ""}` : "",
  ].filter(Boolean).join(" · "));

  return (
    <>
      <PageBar>
        <div className="inline-flex shrink-0 overflow-hidden rounded-lg border border-line" role="group" aria-label="Source" data-testid="call-source">
          {SOURCES.map((s, i) => (
            <button key={s.key} type="button" title={s.tip} aria-pressed={source === s.key} onClick={() => setSource(s.key)}
              className={`h-7 w-16 text-xs ${i ? "border-l border-line" : ""} ${source === s.key ? "bg-accent text-accent-fg" : "bg-panel hover:bg-raised"}`}>{s.label}</button>
          ))}
        </div>
        <select className="field w-40" value={node} onChange={(e) => setNode(e.target.value)} aria-label="Node" title="Model node">
          <option value="">All nodes</option>
          {nodes.map((n) => <option key={n} value={n}>{n}</option>)}
        </select>
        <div className="flex-1" />
        <Toggle checked={auto} onChange={setAuto} label="Auto" title="Refresh every 2 s" />
        <Button className="w-20" onClick={() => void load()}>Refresh</Button>
        <Button variant="danger" className="w-20" onClick={() => confirm("clear", () => void clear())}
          title="Forget every kept call (memory only; nothing is stored)">{armed === "clear" ? "Sure?" : "Clear"}</Button>
      </PageBar>
      <div className="grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)_420px] bg-panel">
        <div className="min-h-0 overflow-auto border-r border-line" data-testid="calls-table">
          <table className="w-full table-fixed text-xs">
            <thead className="sticky top-0 bg-panel text-left text-muted">
              <tr className="h-8 border-b border-line">
                <th className="w-20 px-2" title="When the answer came (this PC's clock)">Time</th>
                <th className="w-14 px-2">Source</th>
                <th className="w-28 px-2">Node</th>
                <th className="w-16 px-2">Camera</th>
                <th className="px-2" title="The model's answer as it came">Answer</th>
                <th className="w-36 px-2" title="Verdict and the value read from the answer, by the node after the model (Check answers, Validate answers, Vision task, Vision prompt)">Verdict</th>
                <th className="w-44 px-2" title="Why it was read so">Why</th>
                <th className="w-14 px-2 text-right" title="Seconds the model took">s</th>
              </tr>
            </thead>
            <tbody>
              {calls === null && <tr className="h-8"><td colSpan={8} className="px-2 text-muted">Loading…</td></tr>}
              {calls?.length === 0 && <tr className="h-8"><td colSpan={8} className="px-2 text-muted">No model calls yet</td></tr>}
              {calls?.map((c) => {
                const verdict = mainVerdict(c);
                const why = c.verdicts[0]?.reason || c.error || "";
                const value = c.verdicts[0] ? valueText(c.verdicts[0].value) : "–";
                return (
                  <tr key={c.call_id} className={`h-8 cursor-pointer border-b border-line ${c.call_id === picked ? "bg-raised" : "hover:bg-raised"}`}
                    onClick={() => setPicked(c.call_id)} title={c.prompt} data-testid="call-row" aria-selected={c.call_id === picked}>
                    <td className="truncate px-2 tabular-nums">{clock(c.at)}</td>
                    <td className="truncate px-2">{c.source}</td>
                    <td className="truncate px-2" title={c.node_id}>{c.node_id}</td>
                    <td className="truncate px-2">{c.camera_id}</td>
                    <td className={`truncate px-2 font-mono ${c.error ? "text-danger" : ""}`} title={c.error ?? c.answer}>{c.error ? "error" : c.answer || "–"}</td>
                    <td className="truncate px-2"><Verdict verdict={verdict} />{value !== "–" && <span className="font-mono"> {value}</span>}{c.verdicts.length > 1 ? <span className="text-muted"> +{c.verdicts.length - 1}</span> : null}</td>
                    <td className="truncate px-2 text-muted" title={why}>{why || "–"}</td>
                    <td className="px-2 text-right tabular-nums">{c.latency_s == null ? "–" : c.latency_s.toFixed(2)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <CallDetail call={call} gone={picked !== null && call === null && calls !== null} />
      </div>
      <StatusLine text={line} tone={error ? "danger" : "muted"} />
    </>
  );
}

export function CallDetail({ call, gone, goneText = "Gone: dropped as too old, or not in this filter" }: { call: ModelCall | null; gone: boolean; goneText?: string }) {
  const [big, setBig] = useState<number | null>(null);
  useEffect(() => setBig(null), [call?.call_id]);
  if (!call) return <div className="min-h-0" data-testid="call-detail"><Empty>{gone ? goneText : "Pick a call"}</Empty></div>;
  // Frame time on the camera's clock: wall-clock seconds for cameras, file seconds for videos.
  const frame = call.frame_ts == null ? "" : `frame ${call.frame_ts > 1e9 ? clock(call.frame_ts) : `${call.frame_ts.toFixed(2)} s`}`;
  const meta = [call.model_id, frame, `run ${call.run_id}`, call.station_id].filter(Boolean).join(" · ");
  return (
    <div className="flex min-h-0 flex-col overflow-y-auto text-xs" data-testid="call-detail">
      <div className="flex h-8 shrink-0 items-center gap-2 border-b border-line px-3">
        <span className="min-w-0 flex-1 truncate font-medium">{`${call.node_id} · ${call.camera_id} · ${clock(call.at)}`}</span>
        <span className="shrink-0 text-muted" title={call.sent > call.pictures ? `${call.pictures} of ${call.sent} pictures kept (spread evenly)` : "Pictures sent to the model"}>
          {call.sent > call.pictures ? `${call.pictures}/${call.sent}` : call.pictures} pic
        </span>
      </div>
      <div className="relative h-[220px] shrink-0 bg-black" data-testid="call-pictures">
        {call.pictures === 0 ? <Empty>No picture kept</Empty>
          : big !== null || call.pictures === 1
            ? <img src={api.modelCallPictureUrl(call.call_id, big ?? 0)} alt={`picture ${(big ?? 0) + 1}`} className={`h-full w-full object-contain ${call.pictures > 1 ? "cursor-zoom-out" : ""}`}
              onClick={() => setBig(null)} title={call.pictures > 1 ? `Picture ${(big ?? 0) + 1} of ${call.pictures}: click for all` : "Picture sent to the model"} />
            : (
              <div className="grid h-full grid-cols-4 grid-rows-2 gap-px bg-line">
                {Array.from({ length: call.pictures }, (_, n) => (
                  <img key={n} src={api.modelCallPictureUrl(call.call_id, n)} alt={`picture ${n + 1}`} className="h-full min-h-0 w-full cursor-zoom-in bg-black object-contain"
                    onClick={() => setBig(n)} title={`Picture ${n + 1} (in the order sent): click to enlarge`} />
                ))}
              </div>
            )}
      </div>
      <div className="flex h-7 shrink-0 items-center px-3 text-[11px] font-semibold tracking-wide text-muted uppercase">Prompt</div>
      <pre className="mx-3 h-28 shrink-0 overflow-auto rounded-md border border-line p-2 font-mono text-[11px] whitespace-pre-wrap select-text" data-testid="call-prompt">{call.prompt || "–"}</pre>
      <div className="flex h-7 shrink-0 items-center gap-2 px-3 text-[11px] font-semibold tracking-wide text-muted uppercase">
        Answer
        {call.truncated && <span className="font-normal normal-case text-warn" title="The answer hit the token limit">cut off</span>}
        {call.latency_s != null && <span className="font-normal normal-case">{call.latency_s.toFixed(2)} s</span>}
      </div>
      <pre className={`mx-3 h-20 shrink-0 overflow-auto rounded-md border border-line p-2 font-mono text-[11px] whitespace-pre-wrap select-text ${call.error ? "text-danger" : ""}`} data-testid="call-answer">
        {call.error ?? (call.answer || "–")}
      </pre>
      <div className="flex h-7 shrink-0 items-center px-3 text-[11px] font-semibold tracking-wide text-muted uppercase" title="What the nodes after the model read from the answer">Verdict</div>
      <div className="mx-3 h-[86px] shrink-0 overflow-y-auto rounded-md border border-line" data-testid="call-verdicts">
        {call.verdicts.length === 0 && (
          <div className="flex h-7 items-center px-2 text-muted" title="No node read this answer (yet), or the run stopped first">
            {call.error ? <Verdict verdict="failed" /> : NO_VERDICT}
          </div>
        )}
        {call.verdicts.map((v, i) => (
          <div key={i} className="grid h-7 grid-cols-[88px_72px_minmax(0,1fr)] items-center gap-2 border-line px-2 [&:not(:first-child)]:border-t" title={`${v.node_id}: ${v.reason}`}>
            <span className="truncate"><Verdict verdict={v.verdict} /></span>
            <span className="truncate font-mono">{valueText(v.value)}</span>
            <span className="truncate text-muted">{v.reason || "–"}</span>
          </div>
        ))}
      </div>
      <div className="mt-2 mb-2 shrink-0 truncate px-3 text-[11px] text-muted" title={meta}>{meta}</div>
    </div>
  );
}
