// Param form generated from a node's params_schema.
import { useEffect, useMemo, useState } from "react";
import type { NodeType } from "../api";
import { Button } from "../components/ui";
import { checkValue, parseNumberInput, rangeText, schemaToFields, type FormField } from "../lib/schemaForm";
import { portColor } from "../lib/ports";
import { cleanFilter, filterSummary, patternProblem, readFilter, TEXT_LABELS, TEXT_LIMITS, type EventFilterValue, type TextKey } from "../lib/eventFilter";
import { parseZones } from "../lib/zones";
import { ZoneEditor } from "./ZoneEditor";

const NULL = "__null__";

function show(v: unknown): string {
  if (v === undefined) return "";
  if (v === null) return "none";
  return typeof v === "object" ? JSON.stringify(v) : String(v);
}

/** Text input committed on blur/Enter, so typing does not create one undo step per key. */
function TextField({ value, placeholder, invalid, onCommit, id, multiline }: {
  value: string; placeholder: string; invalid: boolean; onCommit: (text: string) => void; id: string; multiline?: boolean;
}) {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  const commit = () => text !== value && onCommit(text);
  const common = {
    id,
    className: "field w-full",
    value: text,
    placeholder,
    "aria-invalid": invalid,
    onChange: (e: { target: { value: string } }) => setText(e.target.value),
    onBlur: commit,
  };
  return multiline ? (
    <textarea {...common} rows={3} className="field w-full py-1 font-mono text-xs" style={{ height: "auto" }} />
  ) : (
    <input {...common} onKeyDown={(e) => e.key === "Enter" && (e.currentTarget as HTMLInputElement).blur()} />
  );
}

/** Which events a logic node uses: category chips, subject and zone; track, action and camera folded. */
function EventFilterField({ id, value, categories, readOnly, onChange }: {
  id: string; value: unknown; categories: string[]; readOnly: boolean; onChange: (v: EventFilterValue | undefined) => void;
}) {
  const filter = readFilter(value);
  const chosen = filter.categories ?? [];
  const update = (next: EventFilterValue) => onChange(cleanFilter(next));
  const [errors, setErrors] = useState<Partial<Record<TextKey, string>>>({});
  useEffect(() => setErrors({}), [id, value]);
  // A bad pattern is refused before it reaches the graph; the field keeps the text, in red.
  const commitText = (k: TextKey, t: string) => {
    const problem = t ? patternProblem(t, TEXT_LIMITS[k]) : null;
    setErrors((e) => ({ ...e, [k]: problem ?? undefined }));
    if (!problem) update({ ...filter, [k]: t });
  };
  const text = (k: TextKey) => (
    <div key={k} className="flex items-center gap-2">
      <label htmlFor={`${id}-${k}`} className="w-14 shrink-0 text-xs text-muted" title={`${TEXT_LABELS[k]}: * any, ? one character; empty = any`}>{TEXT_LABELS[k]}</label>
      {readOnly ? (
        <input id={`${id}-${k}`} className="field w-full" readOnly value={filter[k] ?? ""} />
      ) : (
        <span className="w-full" title={errors[k] ?? ""}>
          <TextField id={`${id}-${k}`} value={filter[k] ?? ""} placeholder="any" invalid={Boolean(errors[k])} onCommit={(t) => commitText(k, t)} />
        </span>
      )}
    </div>
  );
  return (
    <div id={id} className="flex flex-col gap-1" title={filterSummary(filter)} data-testid="event-filter">
      {/* One line of fixed height: chips scroll sideways, so adding one never moves the fields below. */}
      <div className="flex h-7 items-center gap-1">
        <div className="flex min-w-0 flex-1 items-center gap-1 overflow-x-auto" data-testid="filter-chips">
          {chosen.length === 0 && <span className="text-xs text-muted">Any category</span>}
          {chosen.map((c) => (
            <span key={c} className="inline-flex h-6 shrink-0 items-center gap-1 rounded-md bg-raised px-2 text-xs">
              {c}
              {!readOnly && (
                <button type="button" className="h-4 w-4 rounded-full text-muted hover:text-danger" aria-label={`Remove ${c}`} title="Remove"
                  onClick={() => update({ ...filter, categories: chosen.filter((x) => x !== c) })}>✕</button>
              )}
            </span>
          ))}
        </div>
        {!readOnly && (
          <select className="field h-6 w-28 shrink-0 text-xs" aria-label="Add category" title="Add a category" value=""
            onChange={(e) => e.target.value && update({ ...filter, categories: [...chosen, e.target.value] })}>
            <option value="">+ category</option>
            {categories.filter((c) => !chosen.includes(c)).map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        )}
      </div>
      {text("subject")}
      {text("zone_id")}
      <details className="text-xs">
        <summary className="cursor-pointer text-muted">More</summary>
        <div className="flex flex-col gap-1 pt-1">{text("track_id")}{text("action")}{text("camera_id")}</div>
      </details>
    </div>
  );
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
  if (field.widget === "zones") {
    control = <ZonesField id={id} value={effective} readOnly={readOnly} onChange={(z) => onChange(field.key, z)} />;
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
          <option key={String(o)} value={String(o)}>{String(o)}</option>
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

export function Inspector({ nodeId, spec, nodeType, params, readOnly, onParam, onRename, takenIds }: {
  nodeId: string; spec: NodeType | undefined; nodeType: string; params: Record<string, unknown>; readOnly: boolean;
  onParam: (key: string, v: unknown) => void; onRename: (newId: string) => string | null; takenIds: Set<string>;
}) {
  const fields = useMemo(() => (spec ? schemaToFields(spec.params_schema) : []), [spec]);
  const [idError, setIdError] = useState<string | null>(null);
  useEffect(() => setIdError(null), [nodeId]);
  const known = new Set(fields.map((f) => f.key));
  const extra = Object.keys(params).filter((k) => !known.has(k));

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
      {spec && (spec.inputs.length > 0 || spec.outputs.length > 0) && (
        <details className="px-3 py-1 text-xs">
          <summary className="cursor-pointer text-muted">Details</summary>
          <div className="pt-1">{spec.description}</div>
          {[...spec.inputs.map((p) => ["in", p] as const), ...spec.outputs.map((p) => ["out", p] as const)].map(([dir, p]) => (
            <div key={dir + p.name} className="flex items-center gap-1 pt-1" title={p.description}>
              <span className="inline-block h-2 w-2 rounded-full" style={{ background: portColor(p.type) }} />
              <span className="text-muted">{dir}</span> {p.name}: {p.type}
            </div>
          ))}
          {spec.stateful && <div className="pt-1 text-muted">Keeps state between ticks</div>}
        </details>
      )}
      <div className="min-h-0 flex-1 overflow-y-auto pb-2">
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
