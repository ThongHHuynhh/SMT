// List editors for the Event manager's rules and for Steps from events: one line per item,
// its settings in a fold-out.
import { useEffect, useState, type ReactNode } from "react";
import { EventFilterField, TextField } from "../components/fields";
import { filterSummary, readFilter } from "../lib/eventFilter";

type Row = Record<string, unknown>;

const LEVEL_DOT: Record<string, string> = { alert: "bg-danger", warn: "bg-warn", info: "bg-muted" };
const LEVEL_TIP: Record<string, string> = { alert: "Act now: alert record", warn: "Look soon: alert record", info: "Stored for metrics only" };
const GROUP_TIP = "Repeats of the same track, zone, subject or action add to one alert";

function readRows(value: unknown): Row[] {
  return Array.isArray(value) ? value.filter((r): r is Row => typeof r === "object" && r !== null && !Array.isArray(r)) : [];
}

const str = (v: unknown) => (typeof v === "string" ? v : "");

function uniqueName(rows: Row[], key: string, base: string): string {
  const taken = new Set(rows.map((r) => str(r[key])));
  for (let i = 1; ; i++) if (!taken.has(`${base}-${i}`)) return `${base}-${i}`;
}

/** Number committed on blur or Enter; anything outside lo..hi is marked and not saved. */
function NumberInput({ value, lo, hi, label, title, readOnly, onCommit }: {
  value: number; lo: number; hi: number; label: string; title: string; readOnly: boolean; onCommit: (n: number) => void;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  const n = text.trim() === "" ? NaN : Number(text);
  const ok = Number.isFinite(n) && n >= lo && n <= hi;
  return (
    <input className="field h-6 w-20 tabular-nums" inputMode="decimal" value={text} readOnly={readOnly} aria-label={label} aria-invalid={!ok} title={title}
      onChange={(e) => setText(e.target.value)} onBlur={() => (ok ? n !== value && onCommit(n) : setText(String(value)))}
      onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()} />
  );
}

function Labeled({ label, title, children }: { label: string; title: string; children: ReactNode }) {
  return (
    <div className="flex items-center gap-2">
      <span className="w-14 shrink-0 text-xs text-muted" title={title}>{label}</span>
      <div className="min-w-0 flex-1">{children}</div>
    </div>
  );
}

/** Rows in order with a one-line summary each; a row's settings open below it. */
function RowList({ id, rows, readOnly, testid, addLabel, summary, onChange, newRow, body }: {
  id: string; rows: Row[]; readOnly: boolean; testid: string; addLabel: string;
  summary: (r: Row, i: number) => ReactNode; onChange: (rows: Row[]) => void; newRow: () => Row;
  body: (r: Row, i: number, edit: (patch: Row) => void) => ReactNode;
}) {
  const [open, setOpen] = useState<number | null>(null);
  const edit = (i: number, patch: Row) => onChange(rows.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  const move = (i: number) => {
    if (i === 0) return;
    const next = [...rows];
    [next[i - 1], next[i]] = [next[i]!, next[i - 1]!];
    onChange(next);
    setOpen(open === i ? i - 1 : open === i - 1 ? i : open);
  };
  const remove = (i: number) => {
    onChange(rows.filter((_, j) => j !== i));
    setOpen(open === i ? null : open !== null && open > i ? open - 1 : open);
  };
  return (
    <div id={id} className="flex flex-col gap-1" data-testid={testid}>
      {rows.length === 0 && <div className="text-xs text-muted">None</div>}
      {rows.map((r, i) => (
        <div key={i} className="rounded-md border border-line" data-testid={`${testid}-row`}>
          <div className="flex h-7 items-center gap-1 px-1 text-xs">
            <button type="button" className="flex h-6 min-w-0 flex-1 items-center gap-1.5 rounded-md px-1 text-left hover:bg-raised"
              aria-expanded={open === i} title={open === i ? "Fold" : "Edit"} onClick={() => setOpen(open === i ? null : i)}>
              <span className="w-3 shrink-0 text-muted">{open === i ? "▾" : "▸"}</span>
              {summary(r, i)}
            </button>
            {!readOnly && (
              <span className="inline-flex shrink-0">
                <button type="button" className="h-6 w-5 rounded-full text-muted hover:bg-raised hover:text-fg disabled:opacity-30" disabled={i === 0} onClick={() => move(i)} title="Move up (checked earlier)" aria-label={`Move ${i + 1} up`}>↑</button>
                <button type="button" className="h-6 w-5 rounded-full text-muted hover:bg-raised hover:text-danger" onClick={() => remove(i)} title="Remove" aria-label={`Remove ${i + 1}`}>×</button>
              </span>
            )}
          </div>
          {open === i && <div className="flex flex-col gap-1 border-t border-line p-2">{body(r, i, (patch) => edit(i, patch))}</div>}
        </div>
      ))}
      {!readOnly && (
        <button type="button" className="h-6 rounded-md border border-dashed border-line text-xs text-muted hover:bg-raised hover:text-fg"
          onClick={() => { onChange([...rows, newRow()]); setOpen(rows.length); }}>{addLabel}</button>
      )}
    </div>
  );
}

function NameInput({ value, label, taken, readOnly, onCommit }: { value: string; label: string; taken: boolean; readOnly: boolean; onCommit: (t: string) => void }) {
  return (
    <span title={taken ? "Name used twice" : "Letters, digits, - and _"}>
      {readOnly ? <input className="field w-full" readOnly value={value} aria-label={label} />
        : <TextField id={`${label}-input`} value={value} placeholder="" invalid={taken || !/^[A-Za-z0-9_-]{1,64}$/.test(value)} onCommit={(t) => t.trim() && onCommit(t.trim())} />}
    </span>
  );
}

/** Event manager rules: first match decides the level; alert and warn raise alert records. */
export function PolicyRulesField({ id, value, categories, enums, readOnly, onChange }: {
  id: string; value: unknown; categories: string[]; enums: Record<string, string[]>; readOnly: boolean; onChange: (v: unknown) => void;
}) {
  const rows = readRows(value);
  const names = rows.map((r) => str(r.name));
  const levels = enums.level ?? ["info", "warn", "alert"];
  const groups = enums.group_by ?? ["track", "zone", "subject", "action", "none"];
  return (
    <RowList id={id} rows={rows} readOnly={readOnly} testid="policy-rules" addLabel="+ rule" onChange={onChange}
      newRow={() => ({ name: uniqueName(rows, "name", "rule"), when: {}, level: "alert" })}
      summary={(r) => {
        const level = str(r.level) || "alert";
        return (
          <>
            <span className={`h-2 w-2 shrink-0 rounded-full ${LEVEL_DOT[level] ?? "bg-muted"}`} title={`${level}: ${LEVEL_TIP[level] ?? ""}`} />
            <span className="shrink-0 font-medium">{str(r.name) || "?"}</span>
            <span className="truncate text-muted">{filterSummary(readFilter(r.when))}</span>
          </>
        );
      }}
      body={(r, i, edit) => (
        <>
          <Labeled label="Name" title="Stored on its alerts; unique"><NameInput value={str(r.name)} label={`Rule ${i + 1} name`} readOnly={readOnly}
            taken={names.filter((n) => n === str(r.name)).length > 1} onCommit={(t) => edit({ name: t })} /></Labeled>
          <Labeled label="Level" title="alert: act now · warn: look soon · info: stored for metrics only">
            <select className="field h-6 w-full" disabled={readOnly} value={str(r.level) || "alert"} aria-label={`Rule ${i + 1} level`} onChange={(e) => edit({ level: e.target.value })}>
              {levels.map((l) => <option key={l} value={l} title={LEVEL_TIP[l]}>{l}</option>)}
            </select>
          </Labeled>
          <EventFilterField id={`${id}-${i}-when`} value={r.when} categories={categories} readOnly={readOnly} onChange={(f) => edit({ when: f ?? {} })} />
          <Labeled label="Message" title="{subject} {zone} {track} {action} {expected} {category} {camera} {score} are filled from the event; empty: the rule name">
            {readOnly ? <input className="field w-full" readOnly value={str(r.message)} />
              : <TextField id={`${id}-${i}-message`} value={str(r.message)} placeholder={str(r.name)} invalid={str(r.message).length > 200}
                onCommit={(t) => edit({ message: t })} />}
          </Labeled>
          <Labeled label="Group" title={GROUP_TIP}>
            <select className="field h-6 w-full" disabled={readOnly} value={str(r.group_by) || "track"} aria-label={`Rule ${i + 1} group by`} onChange={(e) => edit({ group_by: e.target.value })}>
              {groups.map((g) => <option key={g} value={g}>{g}</option>)}
            </select>
          </Labeled>
          <Labeled label="Cooldown" title="Seconds: a repeat this soon adds to the open alert; 0: every event is a new alert">
            <NumberInput value={typeof r.cooldown_s === "number" ? r.cooldown_s : 30} lo={0} hi={86400} label={`Rule ${i + 1} cooldown`}
              title="Seconds (0-86400)" readOnly={readOnly} onCommit={(n) => edit({ cooldown_s: n })} />
          </Labeled>
        </>
      )} />
  );
}

/** Steps from events: per step a start event and an optional end event. */
export function StepRulesField({ id, value, categories, readOnly, onChange }: {
  id: string; value: unknown; categories: string[]; readOnly: boolean; onChange: (v: unknown) => void;
}) {
  const rows = readRows(value);
  const ids = rows.map((r) => str(r.id));
  return (
    <RowList id={id} rows={rows} readOnly={readOnly} testid="step-rules" addLabel="+ step" onChange={onChange}
      newRow={() => ({ id: uniqueName(rows, "id", "step"), start: {} })}
      summary={(r, i) => (
        <>
          <span className="w-4 shrink-0 text-right text-muted tabular-nums">{i + 1}</span>
          <span className="shrink-0 font-medium">{str(r.id) || "?"}</span>
          <span className="truncate text-muted">{filterSummary(readFilter(r.start))}</span>
        </>
      )}
      body={(r, i, edit) => (
        <>
          <Labeled label="Id" title="Step id, as in the recipe; unique"><NameInput value={str(r.id)} label={`Step ${i + 1} id`} readOnly={readOnly}
            taken={ids.filter((n) => n === str(r.id)).length > 1} onCommit={(t) => edit({ id: t })} /></Labeled>
          <div className="text-xs text-muted" title="Event that starts the step">Start</div>
          <EventFilterField id={`${id}-${i}-start`} value={r.start} categories={categories} readOnly={readOnly} onChange={(f) => edit({ start: f ?? {} })} />
          <div className="flex h-6 items-center gap-2 text-xs text-muted">
            <label className="inline-flex items-center gap-1" title="Off: the step completes as soon as it starts">
              <input type="checkbox" className="h-3.5 w-3.5 accent-[var(--accent)]" disabled={readOnly} checked={r.end != null}
                onChange={(e) => edit({ end: e.target.checked ? {} : null })} />
              End event
            </label>
          </div>
          {r.end != null && <EventFilterField id={`${id}-${i}-end`} value={r.end} categories={categories} readOnly={readOnly} onChange={(f) => edit({ end: f ?? {} })} />}
        </>
      )} />
  );
}
