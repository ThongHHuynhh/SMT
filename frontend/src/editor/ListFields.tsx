// Inspector controls for list settings: words separated by commas, a choice of several
// options, and a small table (e.g. which camera's item is which station item).
import { TextField } from "../components/fields";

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

/** Rows of flat objects, one column per property; a choice column gets a select. */
export function TableField({ id, value, columns, enums, readOnly, onChange }: {
  id: string; value: unknown; columns: string[]; enums: Record<string, string[]>; readOnly: boolean; onChange: (v: Row[]) => void;
}) {
  const rows: Row[] = Array.isArray(value) ? value.filter((r): r is Row => typeof r === "object" && r !== null) : [];
  const set = (i: number, key: string, v: string) => onChange(rows.map((r, k) => (k === i ? { ...r, [key]: v } : r)));
  return (
    <div id={id} className="flex flex-col gap-1" data-testid="table-field">
      <div className="grid gap-1 text-[11px] text-muted" style={{ gridTemplateColumns: `repeat(${columns.length}, minmax(0,1fr)) 28px` }}>
        {columns.map((c) => <span key={c} className="truncate">{c.replace(/_/g, " ")}</span>)}
        <span />
      </div>
      {rows.map((r, i) => (
        <div key={i} className="grid items-center gap-1" style={{ gridTemplateColumns: `repeat(${columns.length}, minmax(0,1fr)) 28px` }}>
          {columns.map((c) => enums[c] ? (
            <select key={c} className="field min-w-0" disabled={readOnly} value={String(r[c] ?? "")} onChange={(e) => set(i, c, e.target.value)} aria-label={c}>
              {enums[c]!.map((o) => <option key={o} value={o}>{o}</option>)}
            </select>
          ) : readOnly ? (
            <input key={c} className="field min-w-0" readOnly value={String(r[c] ?? "")} aria-label={c} />
          ) : (
            <TextField key={c} id={`${id}-${i}-${c}`} value={String(r[c] ?? "")} placeholder={c} invalid={false} onCommit={(t) => set(i, c, t)} />
          ))}
          <button type="button" disabled={readOnly} className="h-6 w-6 rounded-full text-muted hover:bg-raised hover:text-fg" title="Remove row" aria-label={`Remove row ${i + 1}`}
            onClick={() => onChange(rows.filter((_, k) => k !== i))}>×</button>
        </div>
      ))}
      {!readOnly && (
        <button type="button" className="h-7 rounded-md border border-dashed border-line text-xs text-muted hover:bg-raised" title="Add a row"
          onClick={() => onChange([...rows, Object.fromEntries(columns.map((c) => [c, enums[c]?.[0] ?? ""]))])}>+ Row</button>
      )}
    </div>
  );
}
