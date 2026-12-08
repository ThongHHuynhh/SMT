// Param form generated from a node's params_schema.
import { useEffect, useMemo, useState } from "react";
import { api, type NodeType, type Procedure, type PrototypeSet } from "../api";
import { Button } from "../components/ui";
import { checkValue, optionLabel, parseNumberInput, rangeText, schemaToFields, type FormField } from "../lib/schemaForm";
import { portColor } from "../lib/ports";
import { EventFilterField, TextField } from "../components/fields";
import { parseZones } from "../lib/zones";
import { PolicyRulesField, StepRulesField } from "./RuleLists";
import { ListField, MultiField, TableField } from "./ListFields";
import { RegionEditor, type Region } from "./RegionEditor";
import { VideoField } from "./VideoField";
import { ZoneEditor } from "./ZoneEditor";

const NULL = "__null__";

function show(v: unknown): string {
  if (v === undefined) return "";
  if (v === null) return "none";
  return typeof v === "object" ? JSON.stringify(v) : String(v);
}

/** Zone names and a button that opens the drawing dialog. */
function ZonesField({ id, value, readOnly, onChange }: { id: string; value: unknown; readOnly: boolean; onChange: (v: unknown) => void }) {
  const [open, setOpen] = useState(false);
  const zones = parseZones(value);
  return (
    <div className="flex items-center gap-2">
      <span id={id} className="min-w-0 flex-1 truncate text-xs" title={zones.map((z) => `${z.id}: ${z.polygon.length} corners`).join("\n")}>
        {zones.length ? zones.map((z) => z.id).join(", ") : <span className="text-muted">None</span>}
      </span>
      <Button small className="w-14" onClick={() => setOpen(true)} title={readOnly ? "View zones" : "Draw zones on a video frame"}>{readOnly ? "View" : "Draw"}</Button>
      {open && <ZoneEditor zones={zones} readOnly={readOnly} onClose={() => setOpen(false)} onApply={(z) => { onChange(z); setOpen(false); }} />}
    </div>
  );
}

/** Taught prototype sets to pick from; a name not in the list is kept and marked. */
function PrototypesField({ id, value, readOnly, onChange }: { id: string; value: unknown; readOnly: boolean; onChange: (v: unknown) => void }) {
  const [sets, setSets] = useState<PrototypeSet[] | null>(null);
  useEffect(() => {
    let live = true;
    api.prototypes().then((s) => live && setSets(s), () => live && setSets([]));
    return () => { live = false; };
  }, []);
  const current = typeof value === "string" ? value : "";
  const known = sets?.some((s) => s.name === current) ?? true;
  return (
    <select id={id} className="field w-full" disabled={readOnly} aria-invalid={!known} value={current}
      title={known ? "Taught sets (Teach page)" : `Set ${current} is not taught`}
      onChange={(e) => onChange(e.target.value === "" ? undefined : e.target.value)}>
      <option value="">{sets === null ? "Loading…" : "none"}</option>
      {current && !known && <option value={current}>{current} (not taught)</option>}
      {sets?.filter((s) => !s.error).map((s) => (
        <option key={s.name} value={s.name} title={`${s.procedure_id} · ${s.encoder_id}`}>{s.name} · {s.procedure_id}</option>
      ))}
    </select>
  );
}

type RecipeRow = { id: string; optional?: boolean; max_repeats?: number };

function readRecipe(value: unknown): RecipeRow[] {
  if (!Array.isArray(value)) return [];
  return value.filter((r): r is RecipeRow => typeof r === "object" && r !== null && typeof (r as RecipeRow).id === "string");
}

/** Text committed on blur or Enter, so typing a step id is one undo step. */
function CommitInput({ value, label, title, readOnly, onCommit }: { value: string; label: string; title: string; readOnly: boolean; onCommit: (t: string) => void }) {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  return (
    <input className="field h-6 min-w-0 flex-1" value={text} readOnly={readOnly} aria-label={label} title={title}
      onChange={(e) => setText(e.target.value)} onBlur={() => text.trim() && text.trim() !== value ? onCommit(text.trim()) : setText(value)}
      onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()} />
  );
}

/** Whole number 1-20, committed on blur or Enter; anything else is marked and not saved. */
function RepeatInput({ value, label, readOnly, onCommit }: { value: number; label: string; readOnly: boolean; onCommit: (n: number) => void }) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  const n = /^\d{1,2}$/.test(text.trim()) ? Number(text.trim()) : NaN;
  const ok = n >= 1 && n <= 20;
  return (
    <input className="field h-6 w-9 shrink-0 tabular-nums" inputMode="numeric" value={text} readOnly={readOnly} aria-label={label} aria-invalid={!ok}
      title="Starts in a row before it counts as rework (1-20)"
      onChange={(e) => setText(e.target.value)} onBlur={() => (ok && n !== value ? onCommit(n) : !ok && setText(String(value)))}
      onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()} />
  );
}

/** Recipe steps in order: id, optional, repeats; filled from a procedure's steps or typed. */
function RecipeField({ id, value, readOnly, onChange }: { id: string; value: unknown; readOnly: boolean; onChange: (v: unknown) => void }) {
  const rows = readRecipe(value);
  const [procedures, setProcedures] = useState<Procedure[] | null>(null);
  const [adding, setAdding] = useState("");
  useEffect(() => {
    let live = true;
    api.procedures().then((p) => live && setProcedures(p), () => live && setProcedures([]));
    return () => { live = false; };
  }, []);
  const set = (next: RecipeRow[]) => onChange(next.map((r) => ({ id: r.id, ...(r.optional ? { optional: true } : {}), ...(r.max_repeats && r.max_repeats > 1 ? { max_repeats: r.max_repeats } : {}) })));
  const edit = (i: number, patch: Partial<RecipeRow>) => set(rows.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  const move = (i: number, d: number) => {
    const j = i + d;
    if (j < 0 || j >= rows.length) return;
    const next = [...rows];
    [next[i], next[j]] = [next[j]!, next[i]!];
    set(next);
  };
  return (
    <div id={id} className="flex flex-col gap-1" data-testid="recipe-field">
      {!readOnly && (
        <select className="field w-full" value="" aria-label="Fill from procedure" title="Replace the steps with a procedure's steps, in order"
          onChange={(e) => { const p = procedures?.find((x) => x.id === e.target.value); if (p) set(p.steps.map((st) => ({ id: st.id }))); }}>
          <option value="">{procedures === null ? "Loading…" : "Fill from procedure…"}</option>
          {procedures?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
        </select>
      )}
      {rows.length === 0 && <div className="text-xs text-muted">No steps</div>}
      {rows.map((r, i) => (
        <div key={i} className="flex h-6 items-center gap-1 text-xs" data-testid="recipe-row">
          <span className="w-4 shrink-0 text-right text-muted tabular-nums">{i + 1}</span>
          <CommitInput value={r.id} readOnly={readOnly} label={`Step ${i + 1} id`} title="Step id, as on the Label page" onCommit={(t) => edit(i, { id: t })} />
          <input type="checkbox" className="h-3.5 w-3.5 shrink-0 accent-[var(--accent)]" checked={Boolean(r.optional)} disabled={readOnly} aria-label={`Step ${i + 1} optional`} title="Optional: may be skipped"
            onChange={(e) => edit(i, { optional: e.target.checked })} />
          <RepeatInput value={r.max_repeats ?? 1} readOnly={readOnly} label={`Step ${i + 1} repeats`} onCommit={(n) => edit(i, { max_repeats: n })} />
          {!readOnly && (
            <span className="inline-flex shrink-0">
              <button type="button" className="h-6 w-5 rounded-full text-muted hover:bg-raised hover:text-fg disabled:opacity-30" disabled={i === 0} onClick={() => move(i, -1)} title="Move up" aria-label={`Move step ${i + 1} up`}>↑</button>
              <button type="button" className="h-6 w-5 rounded-full text-muted hover:bg-raised hover:text-danger" onClick={() => set(rows.filter((_, j) => j !== i))} title="Remove" aria-label={`Remove step ${i + 1}`}>×</button>
            </span>
          )}
        </div>
      ))}
      {!readOnly && (
        <input className="field h-6 w-full text-xs" placeholder="Add step id" value={adding} aria-label="Add step id" title="Enter to add"
          onChange={(e) => setAdding(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && adding.trim()) { set([...rows, { id: adding.trim() }]); setAdding(""); } }} />
      )}
    </div>
  );
}

function ParamField({ field, params, onChange, readOnly }: {
  field: FormField; params: Record<string, unknown>; onChange: (key: string, v: unknown) => void; readOnly: boolean;
}) {
  const set = field.key in params;
  const raw = params[field.key];
  const effective = set ? raw : field.default;
  const error = checkValue(field, set ? raw : undefined);
  const id = `param-${field.key}`;
  const tip = [field.description, rangeText(field), field.hasDefault ? `Default: ${show(field.default) || "empty"}` : ""].filter(Boolean).join("\n");

  let control;
  if (field.widget === "policy_rules") {
    control = <PolicyRulesField id={id} value={effective} categories={field.categories ?? []} enums={field.itemEnums ?? {}} readOnly={readOnly} onChange={(v) => onChange(field.key, v)} />;
  } else if (field.widget === "step_rules") {
    control = <StepRulesField id={id} value={effective} categories={field.categories ?? []} readOnly={readOnly} onChange={(v) => onChange(field.key, v)} />;
  } else if (field.widget === "recipe") {
    control = <RecipeField id={id} value={effective} readOnly={readOnly} onChange={(v) => onChange(field.key, v)} />;
  } else if (field.widget === "prototypes") {
    control = <PrototypesField id={id} value={effective} readOnly={readOnly} onChange={(v) => onChange(field.key, v)} />;
  } else if (field.widget === "video") {
    control = <VideoField id={id} value={effective} readOnly={readOnly} onChange={(v) => onChange(field.key, v)} />;
  } else if (field.widget === "zones") {
    control = <ZonesField id={id} value={effective} readOnly={readOnly} onChange={(z) => onChange(field.key, z)} />;
  } else if (field.widget === "list") {
    control = <ListField id={id} value={effective} readOnly={readOnly} onChange={(v) => onChange(field.key, v)} />;
  } else if (field.widget === "multi") {
    control = <MultiField id={id} value={effective} options={field.options.map(String)} readOnly={readOnly} onChange={(v) => onChange(field.key, v)} />;
  } else if (field.widget === "table") {
    control = <TableField id={id} value={effective} columns={field.columns ?? []} enums={field.itemEnums ?? {}} info={field.columnInfo ?? {}}
      title={field.label} readOnly={readOnly} onChange={(v) => onChange(field.key, v)} />;
  } else if (field.widget === "event_filter") {
    control = <EventFilterField id={id} value={set ? raw : field.default} categories={field.options.map(String)} readOnly={readOnly} onChange={(f) => onChange(field.key, f)} />;
  } else if (field.kind === "boolean") {
    control = (
      <input id={id} type="checkbox" disabled={readOnly} checked={Boolean(effective)} onChange={(e) => onChange(field.key, e.target.checked)} className="h-4 w-4 accent-[var(--accent)]" />
    );
  } else if (field.kind === "enum") {
    control = (
      <select id={id} className="field w-full" disabled={readOnly} aria-invalid={Boolean(error)}
        value={effective === null || effective === undefined ? NULL : String(effective)}
        onChange={(e) => {
          const v = e.target.value;
          onChange(field.key, v === NULL ? null : field.options.find((o) => String(o) === v) ?? v);
        }}>
        {(field.nullable || effective === undefined) && <option value={NULL}>none</option>}
        {field.options.map((o) => (
          <option key={String(o)} value={String(o)}>{optionLabel(field, o)}</option>
        ))}
      </select>
    );
  } else if (field.kind === "json") {
    control = (
      <TextField id={id} multiline value={set ? JSON.stringify(raw) : ""} placeholder={show(field.default)} invalid={Boolean(error)}
        onCommit={(t) => {
          if (!t.trim()) return onChange(field.key, undefined);
          try { onChange(field.key, JSON.parse(t)); } catch { onChange(field.key, t); }
        }} />
    );
  } else {
    const numeric = field.kind === "number" || field.kind === "integer";
    control = readOnly ? (
      <input id={id} className="field w-full" readOnly value={show(effective)} />
    ) : (
      <TextField id={id} value={set && raw !== null ? String(raw) : ""} invalid={Boolean(error)}
        placeholder={set && raw === null ? "none" : show(field.default)}
        onCommit={(t) => onChange(field.key, numeric ? parseNumberInput(field, t) : t === "" && !field.required ? (field.nullable ? null : undefined) : t)} />
    );
  }

  return (
    <div className="px-3 py-1" data-testid={`field-${field.key}`}>
      <div className="flex h-5 items-center gap-1 text-xs">
        <label htmlFor={id} title={tip} className="cursor-help truncate text-muted">
          {field.label}
          {field.required && !field.hasDefault ? " *" : ""}
        </label>
        {error && <span className="truncate text-danger" title={error}>{error}</span>}
        {set && !readOnly && field.hasDefault && (
          <button type="button" className="ml-auto h-5 w-5 rounded-full text-muted hover:bg-raised hover:text-fg" title="Reset to default" aria-label={`Reset ${field.label}`}
            onClick={() => onChange(field.key, undefined)}>↺</button>
        )}
      </div>
      {control}
    </div>
  );
}

const REGION_KEYS = ["x", "y", "width", "height"] as const;

export function Inspector({ nodeId, spec, nodeType, params, readOnly, onParam, onParams, onRename, takenIds, note, camera }: {
  nodeId: string; spec: NodeType | undefined; nodeType: string; params: Record<string, unknown>; readOnly: boolean;
  onParam: (key: string, v: unknown) => void; onRename: (newId: string) => string | null; takenIds: Set<string>;
  onParams?: (values: Record<string, unknown>) => void; // several params as one change (one undo step)
  note?: string; // why the drafting assistant chose this node
  camera?: string; // the camera the node's pictures come from (its upstream Camera window)
}) {
  const fields = useMemo(() => (spec ? schemaToFields(spec.params_schema) : []), [spec]);
  const [idError, setIdError] = useState<string | null>(null);
  useEffect(() => setIdError(null), [nodeId]);
  const known = new Set(fields.map((f) => f.key));
  const extra = Object.keys(params).filter((k) => !known.has(k));
  const [drawing, setDrawing] = useState(false);
  const hasRegion = REGION_KEYS.every((k) => known.has(k)) && Boolean(onParams);
  const regionOf = (): Region => {
    const value = (k: (typeof REGION_KEYS)[number]) => {
      const raw = k in params ? params[k] : fields.find((f) => f.key === k)?.default;
      return typeof raw === "number" ? raw : k === "x" || k === "y" ? 0 : 1;
    };
    return { x: value("x"), y: value("y"), width: value("width"), height: value("height") };
  };

  return (
    <div className="flex min-h-0 flex-col" data-testid="inspector-node">
      <div className="px-3 pt-2 pb-1">
        <div className="truncate font-medium" title={nodeType}>{spec?.title ?? nodeType}</div>
        <div className="truncate text-xs text-muted" title={spec?.description}>{spec?.description ?? "Unknown node type"}</div>
      </div>
      <div className="px-3 py-1">
        <div className="flex h-5 items-center gap-1 text-xs">
          <label htmlFor="node-id" className="text-muted" title="Unique id; letters, digits, - and _">Id</label>
          {idError && <span className="truncate text-danger">{idError}</span>}
        </div>
        {readOnly ? (
          <input id="node-id" className="field w-full" readOnly value={nodeId} />
        ) : (
          <TextField id="node-id" value={nodeId} placeholder="" invalid={Boolean(idError)}
            onCommit={(t) => {
              if (!/^[A-Za-z0-9_-]{1,64}$/.test(t)) return setIdError("Letters, digits, - _");
              if (takenIds.has(t)) return setIdError("Taken");
              setIdError(onRename(t));
            }} />
        )}
      </div>
      {(note || (spec && (spec.inputs.length > 0 || spec.outputs.length > 0))) && (
        <details className="px-3 py-1 text-xs" data-testid="node-details">
          <summary className="cursor-pointer text-muted">Details</summary>
          {note && <div className="pt-1" data-testid="assist-note"><span className="text-muted">Draft: </span>{note}</div>}
          {spec && <div className="pt-1">{spec.description}</div>}
          {spec && [...spec.inputs.map((p) => ["in", p] as const), ...spec.outputs.map((p) => ["out", p] as const)].map(([dir, p]) => (
            <div key={dir + p.name} className="flex items-center gap-1 pt-1" title={p.description}>
              <span className="inline-block h-2 w-2 rounded-full" style={{ background: portColor(p.type) }} />
              <span className="text-muted">{dir}</span> {p.name}: {p.type}
            </div>
          ))}
          {spec?.stateful && <div className="pt-1 text-muted">Keeps state between ticks</div>}
        </details>
      )}
      <div className="min-h-0 flex-1 overflow-y-auto pb-2">
        {hasRegion && (
          <div className="px-3 py-1">
            <Button small className="w-full" onClick={() => setDrawing(true)} data-testid="draw-region"
              title={`Draw the region on a picture of camera ${camera ?? "cam0"} (a live frame when Live runs that camera)`}>
              {readOnly ? "Show region…" : "Draw region…"}
            </Button>
          </div>
        )}
        {drawing && (
          <RegionEditor region={regionOf()} camera={camera ?? "cam0"} readOnly={readOnly} onClose={() => setDrawing(false)}
            onApply={(r) => { onParams?.({ x: r.x, y: r.y, width: r.width, height: r.height }); setDrawing(false); }} />
        )}
        {fields.length === 0 && <div className="px-3 py-1 text-xs text-muted">No params</div>}
        {fields.map((f) => (
          <ParamField key={f.key} field={f} params={params} onChange={onParam} readOnly={readOnly} />
        ))}
        {extra.map((k) => (
          <div key={k} className="flex items-center gap-1 px-3 py-1 text-xs text-warn" title="Not in this node's schema; validation will report it">
            <span className="truncate">{k} = {show(params[k])}</span>
            {!readOnly && <Button small variant="ghost" className="ml-auto" onClick={() => onParam(k, undefined)}>Remove</Button>}
          </div>
        ))}
      </div>
    </div>
  );
}
