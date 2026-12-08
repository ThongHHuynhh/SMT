// Deployment revisions: table, read-only graph view, rollback.
import { useCallback, useEffect, useState } from "react";
import { api, errorText, type Deployment, type DeploymentHistory } from "../api";
import { PageBar } from "../components/subtabs";
import { Button, Empty, fmtDate, StatusLine, useConfirm, type Tone } from "../components/ui";
import { ReadOnlyGraph } from "../editor/ReadOnlyGraph";

export function DeploymentsPage() {
  const [history, setHistory] = useState<DeploymentHistory | null>(null);
  const [viewing, setViewing] = useState<Deployment | null>(null);
  const [status, setStatus] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const [armed, confirm] = useConfirm();

  const load = useCallback(async () => {
    try {
      const h = await api.deployments();
      setHistory(h);
      return h;
    } catch (e) {
      setHistory({ active_revision: null, revisions: [] });
      setStatus({ text: `Deployments: ${errorText(e)}`, tone: "danger" });
      return null;
    }
  }, []);

  const view = useCallback(async (revision: number) => {
    try {
      setViewing(await api.deployment(revision));
    } catch (e) {
      setStatus({ text: `Revision ${revision}: ${errorText(e)}`, tone: "danger" });
    }
  }, []);

  useEffect(() => {
    void load().then((h) => h?.active_revision && void view(h.active_revision));
  }, [load, view]);

  const rollback = async (revision: number) => {
    try {
      const d = await api.rollback(revision);
      setStatus({ text: `Rolled back · revision ${d.revision} = graph of ${revision}`, tone: "ok" });
      await load();
      setViewing(d);
    } catch (e) {
      setStatus({ text: `Rollback: ${errorText(e)}`, tone: "danger" });
    }
  };

  return (
    <>
      <PageBar>
        <span className="text-muted" title="Active revision">{history?.active_revision ? `active r${history.active_revision}` : history ? "Nothing deployed" : ""}</span>
        <div className="flex-1" />
        <Button onClick={() => void load()} title="Reload">Refresh</Button>
      </PageBar>
      <div className="grid min-h-0 flex-1 grid-cols-[minmax(0,560px)_minmax(0,1fr)]">
        <div className="min-h-0 overflow-y-auto border-r border-line bg-panel" data-testid="deploy-table">
          <table className="w-full table-fixed text-xs">
            <thead className="sticky top-0 bg-panel text-left text-muted">
              <tr className="h-8 border-b border-line">
                <th className="w-14 px-2">Rev</th>
                <th className="px-2">Note</th>
                <th className="w-20 px-2" title="Graph hash">Hash</th>
                <th className="w-36 px-2">Deployed</th>
                <th className="w-24 px-2" />
              </tr>
            </thead>
            <tbody>
              {history === null && <tr className="h-8"><td colSpan={5} className="px-2 text-muted">Loading…</td></tr>}
              {history?.revisions.length === 0 && <tr className="h-8"><td colSpan={5} className="px-2 text-muted">No deployments</td></tr>}
              {history?.revisions.map((r) => {
                const active = r.revision === history.active_revision;
                return (
                  <tr key={r.revision} onClick={() => !r.error && void view(r.revision)}
                    className={`h-9 cursor-pointer border-b border-line ${viewing?.revision === r.revision ? "bg-raised" : "hover:bg-raised"}`} data-testid={`rev-${r.revision}`}>
                    <td className="px-2 font-medium">
                      r{r.revision}
                      {active && <span className="ml-1 rounded-md bg-ok px-1 text-[10px] text-white" title="Active">on</span>}
                    </td>
                    <td className="truncate px-2" title={r.error ?? r.note}>
                      {r.error ? <span className="text-danger">{r.error}</span> : r.note || <span className="text-muted">–</span>}
                      {r.rollback_of ? <span className="text-muted" title={`Rollback of revision ${r.rollback_of}`}> ↩ r{r.rollback_of}</span> : null}
                    </td>
                    <td className="truncate px-2 font-mono" title={r.graph_hash}>{r.graph_hash?.slice(0, 8) ?? "–"}</td>
                    <td className="truncate px-2" title={r.station_id}>{fmtDate(r.deployed_at)}</td>
                    <td className="px-2 text-right">
                      {active && (
                        <Button small className="w-20" disabled title="This revision runs now">✓ Active</Button>
                      )}
                      {!active && !r.error && (
                        <Button small className="w-20" variant={armed === `rb${r.revision}` ? "primary" : "default"}
                          title={`Deploy revision ${r.revision}'s graph again`}
                          onClick={(e) => { e.stopPropagation(); confirm(`rb${r.revision}`, () => void rollback(r.revision)); }}>
                          {armed === `rb${r.revision}` ? "Confirm" : "Roll back"}
                        </Button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="relative min-h-0 min-w-0" data-testid="deploy-graph">
          {viewing ? (
            <>
              <ReadOnlyGraph graph={viewing.graph} />
              <div className="pointer-events-none absolute top-2 left-3 text-xs text-muted">r{viewing.revision} · {viewing.graph.name || "graph"} · read-only</div>
            </>
          ) : (
            <Empty>{history?.revisions.length ? "Select a revision" : "No deployments"}</Empty>
          )}
        </div>
      </div>
      <StatusLine text={status.text} tone={status.tone} />
    </>
  );
}
