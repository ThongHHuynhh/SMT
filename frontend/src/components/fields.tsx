// Shared form fields: a text input that commits on blur, and the event filter editor.
import { useEffect, useState } from "react";
import { cleanFilter, filterSummary, patternProblem, readFilter, TEXT_LABELS, TEXT_LIMITS, VERIFICATIONS, type EventFilterValue, type TextKey } from "../lib/eventFilter";

/** Text input committed on blur/Enter, so typing does not create one undo step per key. */
export function TextField({ value, placeholder, invalid, onCommit, id, multiline }: {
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
export function EventFilterField({ id, value, categories, readOnly, onChange }: {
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
        <div className="flex flex-col gap-1 pt-1">
          {text("track_id")}{text("action")}{text("camera_id")}
          <div className="flex items-center gap-2">
            <label htmlFor={`${id}-verification`} className="w-14 shrink-0 text-xs text-muted" title="Result of a check, e.g. deviation: the answer was not the expected one">Result</label>
            <select id={`${id}-verification`} className="field w-full" disabled={readOnly}
              value={filter.verification?.length === 1 ? filter.verification[0] : filter.verification?.length ? "__many__" : ""}
              onChange={(e) => e.target.value !== "__many__" && update({ ...filter, verification: e.target.value ? [e.target.value] : [] })}>
              <option value="">any</option>
              {(filter.verification?.length ?? 0) > 1 && <option value="__many__">{filter.verification!.join(", ")}</option>}
              {VERIFICATIONS.map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </div>
        </div>
      </details>
    </div>
  );
}
