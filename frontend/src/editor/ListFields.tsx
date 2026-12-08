// Inspector controls for list settings: words separated by commas, a choice of several
// options, and tables (e.g. action definitions) edited in a large dialog.
import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { TextField } from "../components/fields";
import { Button } from "../components/ui";
import type { ColumnInfo } from "../lib/schemaForm";

const strings = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : []);

/** A list of words, typed as "a, b, c"; empty means none. */
export function ListField({ id, value, readOnly, onChange }: { id: string; value: unknown; readOnly: boolean; onChange: (v: string[]) => void }) {
  const text = strings(value).join(", ");
  if (readOnly) return <input id={id} className="field w-full" readOnly value={text} />;
  return (
    <TextField id={id} value={text} placeholder="none" invalid={false}
      onCommit={(t) => onChange(t.split(",").map((w) => w.trim()).filter(Boolean))} />
  );
}

/** Several of a fixed set of options, as one group of toggle buttons. */
export function MultiField({ id, value, options, readOnly, onChange }: { id: string; value: unknown; options: string[]; readOnly: boolean; onChange: (v: string[]) => void }) {
  const chosen = new Set(strings(value));
  return (
    <div id={id} className="inline-flex w-full overflow-hidden rounded-md border border-line" role="group">
      {options.map((o, i) => (
        <button key={o} type="button" disabled={readOnly} aria-pressed={chosen.has(o)}
          onClick={() => onChange(options.filter((x) => (x === o ? !chosen.has(o) : chosen.has(x))))}
          className={`h-7 min-w-0 flex-1 truncate px-1 text-xs ${i ? "border-l border-line" : ""} ${chosen.has(o) ? "bg-accent text-accent-fg" : "bg-panel hover:bg-raised"}`}>{o}</button>
      ))}
    </div>
  );
}

type Row = Record<string, unknown>;
const LONG = 120; // text columns allowing more than this many characters get a large box

const rowsOf = (v: unknown): Row[] => (Array.isArray(v) ? v.filter((r): r is Row => typeof r === "object" && r !== null) : []);
const text = (v: unknown) => (v === null || v === undefined ? "" : String(v));

function problemsOf(rows: Row[], columns: string[], info: Record<string, ColumnInfo>): string[] {
  const out: string[] = [];
  rows.forEach((r, i) => {
    for (const c of columns) {
      if (info[c]?.required && !text(r[c]).trim()) out.push(`Row ${i + 1}: ${info[c]?.title ?? c} is empty`);
    }
  });
  const first = columns[0];
  if (first) {
    const names = rows.map((r) => text(r[first]).trim().toLowerCase()).filter(Boolean);
    if (new Set(names).size !== names.length) out.push(`${info[first]?.title ?? first} must be different in every row`);
  }
  return out;
}

/** Rows of a table setting: one line each in the inspector, edited in a large dialog. */
export function TableField({ id, value, columns, enums, info, title, readOnly, onChange }: {
  id: string; value: unknown; columns: string[]; enums: Record<string, string[]>; info: Record<string, ColumnInfo>;
  title: string; readOnly: boolean; onChange: (v: Row[]) => void;
}) {
  const [open, setOpen] = useState(false);
  const rows = rowsOf(value);
  const [first, second] = columns;
  return (
    <div id={id} className="flex flex-col gap-1" data-testid="table-field">
      {rows.length === 0 && <div className="flex h-7 items-center text-xs text-muted">None</div>}
      {rows.map((r, i) => (
        <button key={i} type="button" onClick={() => setOpen(true)} data-testid="table-row"
          title={columns.map((c) => `${info[c]?.title ?? c}: ${text(r[c]) || "–"}`).join("\n")}
          className="flex h-7 min-w-0 items-center gap-2 rounded-md bg-raised px-2 text-left text-xs hover:bg-line">
          <span className="shrink-0 font-medium">{first ? text(r[first]) || "–" : `Row ${i + 1}`}</span>
          <span className="min-w-0 truncate text-muted">{second ? text(r[second]) : ""}</span>
        </button>
      ))}
      <Button small className="w-full" onClick={() => setOpen(true)} title={readOnly ? "Show every field" : "Edit in a large window"}>
        {readOnly ? "Show…" : "Edit…"}
      </Button>
      {open && (
        <TableDialog title={title} rows={rows} columns={columns} enums={enums} info={info} readOnly={readOnly}
          onClose={() => setOpen(false)} onApply={(next) => { onChange(next); setOpen(false); }} />
      )}
    </div>
  );
}

function TableDialog({ title, rows, columns, enums, info, readOnly, onClose, onApply }: {
  title: string; rows: Row[]; columns: string[]; enums: Record<string, string[]>; info: Record<string, ColumnInfo>;
  readOnly: boolean; onClose: () => void; onApply: (rows: Row[]) => void;
}) {
  const [draft, setDraft] = useState<Row[]>(() => rows.map((r) => ({ ...r })));
  const dialogRef = useRef<HTMLDialogElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const long = (c: string) => !enums[c] && (info[c]?.maxLength ?? 0) > LONG;
  const short = columns.filter((c) => !long(c));
  const wide = columns.filter(long);
  const problems = useMemo(() => problemsOf(draft, columns, info), [draft, columns, info]);
  const dirty = JSON.stringify(draft) !== JSON.stringify(rows);

  // A native modal: the page behind is inert and focus stays inside; focus returns on close.
  useEffect(() => {
    const dialog = dialogRef.current;
    const before = document.activeElement as HTMLElement | null;
    dialog?.showModal();
    return () => { dialog?.close(); before?.focus?.(); };
  }, []);
  // Keys never leave the dialog, so the graph editor's shortcuts (delete, undo) stay off.
  const onKey = (e: KeyboardEvent<HTMLDialogElement>) => {
    e.stopPropagation();
    if (e.key === "Escape") { e.preventDefault(); onClose(); }
  };
  const set = (i: number, c: string, v: string) => setDraft((d) => d.map((r, k) => (k === i ? { ...r, [c]: v } : r)));
  const add = () => {
    setDraft((d) => [...d, Object.fromEntries(columns.map((c) => [c, enums[c]?.[0] ?? ""]))]);
    requestAnimationFrame(() => listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: "smooth" }));
  };
  const move = (i: number, by: number) => setDraft((d) => {
    const j = i + by;
    if (j < 0 || j >= d.length) return d;
    const next = [...d];
    [next[i], next[j]] = [next[j]!, next[i]!];
    return next;
  });

  const label = (c: string, i: number) => (
    <label htmlFor={`tbl-${i}-${c}`} className="block text-xs text-muted" title={info[c]?.description || undefined}>
      {info[c]?.title ?? c}{info[c]?.required ? " *" : ""}
    </label>
  );
  const control = (r: Row, i: number, c: string) => {
    const common = { id: `tbl-${i}-${c}`, disabled: readOnly, title: info[c]?.description || undefined };
    if (enums[c]) {
      return (
        <select {...common} className="field w-full text-sm" value={text(r[c])} onChange={(e) => set(i, c, e.target.value)}>
          {enums[c]!.map((o) => <option key={o} value={o}>{o}</option>)}
        </select>
      );
    }
    if (long(c)) {
      return <textarea {...common} className="field w-full resize-none py-1.5 text-sm leading-5" style={{ height: "4.75rem" }}
        maxLength={info[c]?.maxLength} value={text(r[c])} onChange={(e) => set(i, c, e.target.value)} />;
    }
    return <input {...common} className="field w-full text-sm" maxLength={info[c]?.maxLength} value={text(r[c])} onChange={(e) => set(i, c, e.target.value)} />;
  };

  return (
    <dialog ref={dialogRef} aria-label={title} data-testid="table-dialog" onKeyDown={onKey} onCancel={(e) => e.preventDefault()}
      onClose={(e) => { if (!e.currentTarget.open) onClose(); }}
      className="m-auto overflow-visible bg-transparent p-0 text-fg backdrop:bg-black/40">
      <div className="flex h-[680px] w-[980px] max-w-[95vw] flex-col overflow-hidden rounded-lg border border-line bg-panel">
        <div className="flex h-12 shrink-0 items-center gap-3 border-b border-line px-4">
          <span className="text-base font-medium">{title}</span>
          <span className="text-xs text-muted">{draft.length} {draft.length === 1 ? "row" : "rows"}</span>
        </div>
        <div ref={listRef} className="min-h-0 flex-1 overflow-y-auto p-4" data-testid="table-cards">
          <div className="flex flex-col gap-3">
            {draft.length === 0 && <div className="text-sm text-muted">No rows yet</div>}
            {draft.map((r, i) => (
              <div key={i} className="rounded-lg border border-line bg-raised/40 p-3" data-testid="table-card">
                <div className="mb-2 flex h-7 items-center gap-2">
                  <span className="text-sm font-medium tabular-nums text-muted">{i + 1}</span>
                  <span className="min-w-0 flex-1 truncate text-sm font-medium">{columns[0] ? text(r[columns[0]]) : ""}</span>
                  {!readOnly && (
                    <div className="inline-flex overflow-hidden rounded-md border border-line">
                      <button type="button" className="h-7 w-8 text-xs hover:bg-raised disabled:opacity-40" disabled={i === 0} onClick={() => move(i, -1)} title="Move up" aria-label={`Move row ${i + 1} up`}>↑</button>
                      <button type="button" className="h-7 w-8 border-l border-line text-xs hover:bg-raised disabled:opacity-40" disabled={i === draft.length - 1} onClick={() => move(i, 1)} title="Move down" aria-label={`Move row ${i + 1} down`}>↓</button>
                      <button type="button" className="h-7 w-8 border-l border-line text-xs text-danger hover:bg-raised" onClick={() => setDraft((d) => d.filter((_, k) => k !== i))} title="Remove row" aria-label={`Remove row ${i + 1}`}>✕</button>
                    </div>
                  )}
                </div>
                {short.length > 0 && (
                  <div className="mb-2 grid gap-3" style={{ gridTemplateColumns: `repeat(${Math.min(short.length, 3)}, minmax(0,1fr))` }}>
                    {short.map((c) => <div key={c} className="flex flex-col gap-1">{label(c, i)}{control(r, i, c)}</div>)}
                  </div>
                )}
                {wide.map((c) => (
                  <div key={c} className="mb-2 flex flex-col gap-1 last:mb-0">
                    {label(c, i)}
                    {control(r, i, c)}
                  </div>
                ))}
              </div>
            ))}
          </div>
        </div>
        <div className="h-6 shrink-0 truncate px-4 text-xs leading-6 text-danger" title={problems.join("\n")} data-testid="table-problems">{problems.slice(0, 2).join(" · ")}</div>
        <div className="flex shrink-0 items-center gap-2 border-t border-line px-4 py-3">
          <Button className={`w-28 ${readOnly ? "invisible" : ""}`} onClick={add} title="Add a row at the end">+ Add row</Button>
          <div className="flex-1" />
          <Button className="w-20" onClick={onClose}>{readOnly ? "Close" : "Cancel"}</Button>
          <Button variant="primary" className={`w-20 ${readOnly ? "invisible" : ""}`} disabled={!dirty || problems.length > 0}
            title={problems.join("\n") || (dirty ? "Use these rows" : "Nothing changed")} onClick={() => onApply(draft)}>Apply</Button>
        </div>
      </div>
    </dialog>
  );
}
