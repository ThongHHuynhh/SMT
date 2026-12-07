// Add a monitor pack to the open graph: pick one, name it, and its nodes and alert rules are
// added (reusing the graph's camera, pose and detector nodes). Undo takes it out again.
import { useEffect, useRef, useState } from "react";
import { api, errorText, type Graph, type MonitorPack, type PackAdded } from "../api";
import { Button } from "../components/ui";

const NAME_RE = /^[A-Za-z0-9_-]{1,24}$/;
const KINDS: { key: MonitorPack["monitor"]; label: string }[] = [
  { key: "safety", label: "Safety" }, { key: "action", label: "Action" }, { key: "procedure", label: "Procedure" },
];

export function AddMonitorDialog({ graph, onAdded, onClose }: { graph: Graph; onAdded: (name: string, r: PackAdded) => void; onClose: () => void }) {
  const [packs, setPacks] = useState<MonitorPack[] | null>(null);
  const [pick, setPick] = useState<MonitorPack | null>(null);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const dialogRef = useRef<HTMLDialogElement>(null);
  const groups = new Set(graph.nodes.map((n) => n.ui?.group).filter(Boolean));

  useEffect(() => {
    api.packs().then((p) => { setPacks(p); setPick(p[0] ?? null); setName(p[0]?.default_name ?? ""); }, (e) => setError(errorText(e)));
    const dialog = dialogRef.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);

  const choose = (p: MonitorPack) => { setPick(p); setName(p.default_name); setError(""); };
  const nameProblem = !NAME_RE.test(name) ? "Letters, digits, - _ (at most 24)" : groups.has(name) ? "Used by another monitor" : "";
  const add = async () => {
    if (!pick || nameProblem) return;
    setBusy(true);
    try {
      onAdded(name, await api.addPack(pick.id, graph, name));
    } catch (e) {
      setError(errorText(e));
      setBusy(false);
    }
  };

  return (
    <dialog ref={dialogRef} onCancel={(e) => { e.preventDefault(); onClose(); }} data-testid="add-monitor"
      className="m-auto w-[560px] rounded-lg border border-line bg-panel p-0 text-fg backdrop:bg-black/40">
      <div className="flex h-11 items-center border-b border-line px-3 font-medium">Add monitor</div>
      <div className="flex h-[340px] flex-col gap-1 overflow-y-auto p-3" role="radiogroup" aria-label="Monitor">
        {packs === null && !error && <div className="text-xs text-muted">Loading…</div>}
        {KINDS.map((k) => {
          const items = packs?.filter((p) => p.monitor === k.key) ?? [];
          if (!items.length) return null;
          return (
            <div key={k.key} className="flex flex-col gap-1">
              <div className="pt-1 text-[11px] font-semibold tracking-wide text-muted uppercase">{k.label}</div>
              {items.map((p) => (
                <label key={p.id} className={`flex cursor-pointer items-start gap-2 rounded-md border px-2 py-1.5 ${pick?.id === p.id ? "border-accent bg-raised" : "border-line hover:bg-raised"}`}
                  data-testid={`pack-${p.id}`}>
                  <input type="radio" name="pack" className="mt-1 accent-[var(--accent)]" checked={pick?.id === p.id} onChange={() => choose(p)} />
                  <span className="flex min-w-0 flex-1 flex-col">
                    <span className="text-sm font-medium">{p.title}</span>
                    <span className="truncate text-xs text-muted" title={p.description}>{p.description}</span>
                    {p.details && (
                      <details className="text-xs">
                        <summary className="cursor-pointer text-muted">Details</summary>
                        <div className="pt-1">{p.details}</div>
                      </details>
                    )}
                  </span>
                </label>
              ))}
            </div>
          );
        })}
      </div>
      <div className="flex h-12 items-center gap-2 border-t border-line px-3">
        <label htmlFor="monitor-name" className="text-xs text-muted" title="Names its zones, rules and node group">Name</label>
        <input id="monitor-name" className="field w-40" value={name} aria-invalid={Boolean(nameProblem)} title={nameProblem || "Names its zones, rules and node group"}
          onChange={(e) => { setName(e.target.value); setError(""); }} onKeyDown={(e) => e.key === "Enter" && void add()} />
        <span className="min-w-0 flex-1 truncate text-xs text-danger" title={error || nameProblem}>{error || (name ? nameProblem : "")}</span>
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="primary" className="w-16" disabled={!pick || Boolean(nameProblem) || busy} onClick={() => void add()}>Add</Button>
      </div>
    </dialog>
  );
}
