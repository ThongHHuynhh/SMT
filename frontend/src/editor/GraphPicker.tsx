// Workflow picker in the editor toolbar: shows the open graph (with its unsaved dot) and drops down
// the library, plus New, Duplicate and Rename.
import { useEffect, useRef, useState } from "react";
import type { GraphListItem } from "../api";

export const GRAPH_NAME = /^[A-Za-z0-9_-]{1,64}$/;

/** Why a new graph name can't be used, or null when it can. */
export function nameProblem(name: string, graphs: GraphListItem[] | null): string | null {
  if (!GRAPH_NAME.test(name)) return "Letters, digits, - and _";
  if (graphs?.some((g) => g.name === name)) return `${name} exists`;
  return null;
}

type Mode = "new" | "duplicate" | "rename";
const MODE_LABEL: Record<Mode, string> = { new: "New", duplicate: "Duplicate", rename: "Rename" };
const DELETE_ARM_MS = 3000;

export function GraphPicker({ graphs, current, dirty, onOpen, onCreate, onDuplicate, onRename, onDelete }: {
  graphs: GraphListItem[] | null;
  current: string | null;
  dirty: boolean;
  onOpen: (name: string) => void;
  onCreate: (name: string) => Promise<boolean>;
  onDuplicate: (name: string) => Promise<boolean>;
  onRename: (name: string) => Promise<boolean>;
  onDelete: () => Promise<void>;
}) {
  const [armed, setArmed] = useState(false);
  useEffect(() => {
    if (!armed) return;
    const t = setTimeout(() => setArmed(false), DELETE_ARM_MS);
    return () => clearTimeout(t);
  }, [armed]);
  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState<Mode | null>(null);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const box = useRef<HTMLDivElement>(null);

  const close = () => { setOpen(false); setMode(null); setArmed(false); };
  useEffect(() => {
    if (!open) return;
    // Capture phase: the canvas stops pointer events before they bubble to the document.
    const onDown = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node)) close(); };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") close(); };
    document.addEventListener("pointerdown", onDown, true);
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("pointerdown", onDown, true); document.removeEventListener("keydown", onKey); };
  }, [open]);

  const start = (m: Mode) => {
    setMode(m);
    setName(m === "new" ? "" : m === "duplicate" ? `${current}_copy` : current ?? "");
  };
  const problem = mode && name.trim() ? (mode === "rename" && name.trim() === current ? "Same name" : nameProblem(name.trim(), graphs)) : null;
  const submit = async () => {
    const n = name.trim();
    if (!mode || !n || problem || busy) return;
    setBusy(true);
    const run = { new: onCreate, duplicate: onDuplicate, rename: onRename }[mode];
    const ok = await run(n).finally(() => setBusy(false));
    if (ok) close();
  };

  const action = (m: Mode, disabled: boolean, title: string) => (
    <button type="button" disabled={disabled} title={title} onClick={() => start(m)} data-testid={`graph-${m}`}
      className={`h-8 flex-1 border-l border-line first:border-l-0 disabled:cursor-not-allowed disabled:opacity-45 ${mode === m ? "bg-raised" : "enabled:hover:bg-raised"}`}>
      {MODE_LABEL[m]}
    </button>
  );

  return (
    <div ref={box} className="relative w-60 shrink-0">
      <button type="button" data-testid="graph-name" aria-haspopup="listbox" aria-expanded={open}
        title={current ? `${current}${dirty ? " · unsaved changes" : ""}` : "Open or create a workflow"}
        onClick={() => (open ? close() : setOpen(true))}
        className="flex h-9 w-full items-center gap-1 rounded-lg border border-line bg-panel px-3 text-left text-[15px] hover:bg-raised">
        <span className="min-w-0 flex-1 truncate font-medium">{current ?? "No workflow"}</span>
        {dirty && <span className="text-warn" title="Unsaved changes" data-testid="graph-dirty">●</span>}
        <span className="text-muted">▾</span>
      </button>
      {open && (
        <div className="absolute left-0 top-10 z-50 w-80 overflow-hidden rounded-lg border border-line bg-panel shadow-lg" data-testid="graph-menu">
          <div role="listbox" aria-label="Workflows" className="max-h-72 overflow-y-auto py-1" data-testid="graph-list">
            {graphs === null && <div className="px-3 leading-7 text-muted">Loading…</div>}
            {graphs?.length === 0 && <div className="px-3 leading-7 text-muted">No workflows</div>}
            {graphs?.map((g) => (
              <button key={g.name} type="button" role="option" aria-selected={g.name === current}
                title={`${g.title || g.name}\n${new Date(g.updated_at).toLocaleString()}`}
                onClick={() => { close(); onOpen(g.name); }}
                className={`flex h-7 w-full items-center gap-1 px-3 text-left ${g.name === current ? "bg-accent text-accent-fg" : "hover:bg-raised"}`}>
                <span className="min-w-0 flex-1 truncate">{g.name}</span>
                {g.name === current && dirty && <span className="text-warn" title="Unsaved changes">●</span>}
              </button>
            ))}
          </div>
          <div className="flex border-t border-line">
            {action("new", false, "Create an empty workflow")}
            {action("duplicate", current === null, "Copy this canvas, unsaved changes included, under a new name")}
            {action("rename", current === null || dirty, dirty ? "Save first" : "Rename this workflow")}
            <button type="button" disabled={current === null} data-testid="graph-delete" title="Delete this workflow (click twice)"
              onClick={() => { if (armed) { close(); void onDelete(); } else { setMode(null); setArmed(true); } }}
              className="h-8 flex-1 border-l border-line text-danger disabled:cursor-not-allowed disabled:opacity-45 enabled:hover:bg-raised">
              {armed ? "Confirm" : "Delete"}
            </button>
          </div>
          {mode && (
            <div className="flex items-center gap-1 border-t border-line p-1">
              <input autoFocus className="field min-w-0 flex-1" value={name} placeholder="name" aria-label={`${MODE_LABEL[mode]} name`}
                title="Letters, digits, - and _; Enter to confirm" data-testid="graph-new-name"
                onChange={(e) => setName(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter") void submit(); }} />
              <button type="button" disabled={!name.trim() || !!problem || busy} onClick={() => void submit()} title={problem ?? ""}
                className="h-7 w-16 rounded-md border border-accent bg-accent text-accent-fg disabled:cursor-not-allowed disabled:opacity-45">
                {MODE_LABEL[mode] === "New" ? "Create" : "OK"}
              </button>
            </div>
          )}
          {problem && <div className="truncate px-2 pb-1 text-xs text-danger" data-testid="graph-name-problem">{problem}</div>}
        </div>
      )}
    </div>
  );
}
