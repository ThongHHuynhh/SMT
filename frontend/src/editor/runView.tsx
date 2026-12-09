// What the editor's run shows on the canvas: each node's status light, an expandable picture
// or value, Probe values, and the Viewer below the canvas (empty until a node is pinned).
import { createContext, useContext, useEffect, useState } from "react";
import { api, type EditorNode, type EditorRun } from "../api";

export type RunView = {
  run: EditorRun | null;
  /** Where a node's picture comes from (the editor's run by default; Live → Workflow: Live's). */
  pictureUrl?: (id: string, side: number, seq: number) => string;
  expanded: Set<string>;
  toggle: (id: string) => void;
  pinned: string | null;
  pin: (id: string | null) => void;
};

export const RunContext = createContext<RunView>({ run: null, expanded: new Set(), toggle: () => {}, pinned: null, pin: () => {} });
export const useRunView = () => useContext(RunContext);

export const STATUS_LOOK: Record<string, { color: string; text: string }> = {
  ok: { color: "var(--ok)", text: "Ran" },
  failed: { color: "var(--danger)", text: "Failed" },
  skipped: { color: "var(--muted)", text: "Skipped" },
  preview_blocked: { color: "var(--warn)", text: "Not stored (test run)" },
};

export function StatusLight({ node }: { node: EditorNode | undefined }) {
  if (!node) return <span className="h-2.5 w-2.5 shrink-0" />;
  const look = STATUS_LOOK[node.status] ?? { color: "var(--muted)", text: node.status };
  return (
    <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: look.color }} data-testid="node-light" data-status={node.status}
      title={`${look.text} · ${node.ms} ms${node.message ? `\n${node.message}` : ""}`} />
  );
}

export const summaryText = (summary: Record<string, unknown>) => {
  const keys = Object.keys(summary);
  const value = keys.length === 1 ? summary[keys[0]!] : summary;
  return JSON.stringify(value, null, 2) ?? "";
};

/** A node's picture (refreshes with each tick) or its value, in a fixed box. Double-click pins it
 * to the Viewer. */
export function NodePeek({ id, node, seq }: { id: string; node: EditorNode | undefined; seq: number }) {
  const { pin, pictureUrl = api.editorPictureUrl } = useRunView();
  return (
    <div className="nodrag nowheel mx-2 mb-2 flex h-[118px] cursor-zoom-in items-center justify-center overflow-hidden rounded-md border border-line bg-black/80"
      onDoubleClick={() => pin(id)} title="Double-click: show in the Viewer" data-testid={`peek-${id}`}>
      {!node ? <span className="text-[11px] text-muted">Run to see what passes here</span>
        : node.picture ? <img src={pictureUrl(id, 320, seq)} alt="" className="h-full w-full object-contain" />
          : <pre className="h-full w-full overflow-auto bg-panel p-1 text-[10px] leading-3">{node.status === "ok" ? summaryText(node.summary) : node.message || node.status}</pre>}
    </div>
  );
}

/** A Probe node's value: read only JSON with when it last changed; Expand shows more. */
export function ProbePanel({ id, node, seq }: { id: string; node: EditorNode | undefined; seq: number }) {
  const [big, setBig] = useState(false);
  const [received, setReceived] = useState<{ text: string; at: string } | null>(null);
  const text = node?.status === "ok" ? summaryText(node.summary) : "";
  useEffect(() => {
    if (text && text !== received?.text) setReceived({ text, at: new Date().toISOString() });
  }, [text, seq, received?.text]);
  const at = received ? new Date(received.at) : null;
  return (
    <div className="nodrag nowheel mx-2 mb-2 rounded-md border border-line" data-testid={`probe-${id}`}>
      <div className="flex h-6 items-center gap-2 border-b border-line px-2 text-[10px] text-muted">
        <span className="flex-1 truncate">{at ? `Last received ${at.toLocaleTimeString([], { hour12: false })}.${String(at.getMilliseconds()).padStart(3, "0")}` : "Nothing received"}</span>
        <button type="button" className="rounded px-1 hover:bg-raised hover:text-fg" onClick={() => setBig(!big)} aria-expanded={big}>{big ? "Collapse" : "Expand"}</button>
      </div>
      <pre className={`${big ? "h-64" : "h-28"} select-text overflow-auto p-1 text-[10px] leading-3`}>
        {received?.text ?? (node && node.status !== "ok" ? node.message || node.status : "")}
      </pre>
    </div>
  );
}

/** Below the canvas: collapsed and empty until a node is pinned (double-click its picture);
 * then the pinned node's picture large, or its value. */
export function Viewer({ titleOf }: { titleOf: (id: string) => string }) {
  const { run, pinned, pin, pictureUrl = api.editorPictureUrl } = useRunView();
  const [open, setOpen] = useState(false);
  useEffect(() => { if (pinned) setOpen(true); }, [pinned]);
  const node = pinned ? run?.nodes[pinned] : undefined;
  const seq = run?.seq ?? 0;
  return (
    <section className="shrink-0 border-t border-line bg-panel" data-testid="viewer">
      <div className="flex h-9 items-center gap-2 px-3">
        <button type="button" className="flex items-center gap-1 text-[11px] font-semibold tracking-wide text-muted uppercase hover:text-fg" aria-expanded={open}
          onClick={() => setOpen(!open)} title={open ? "Hide the Viewer" : "Show the Viewer"}>
          <span className="w-3">{open ? "▾" : "▸"}</span>Viewer
        </button>
        {pinned && <span className="min-w-0 truncate text-sm">{titleOf(pinned)} <span className="text-muted">· {pinned}</span></span>}
        {node && <StatusLight node={node} />}
        {node && <span className="shrink-0 text-xs text-muted tabular-nums">{node.ms} ms</span>}
        <div className="flex-1" />
        {pinned && <button type="button" className="h-7 rounded-md px-2 text-xs text-muted hover:bg-raised hover:text-fg" onClick={() => pin(null)} title="Stop showing this node">Clear</button>}
      </div>
      {open && (
        <div className="flex h-[300px] items-center justify-center border-t border-line bg-black/85" data-testid="viewer-body">
          {!pinned ? <span className="text-xs text-muted">Double-click a node's picture to show it here</span>
            : !node ? <span className="text-xs text-muted">Run to see what passes here</span>
              : node.picture ? <img src={pictureUrl(pinned, 1280, seq)} alt={titleOf(pinned)} className="h-full w-full object-contain" />
                : <pre className="h-full w-full overflow-auto bg-panel p-2 text-xs">{node.status === "ok" ? summaryText(node.summary) : node.message || node.status}</pre>}
        </div>
      )}
    </section>
  );
}
