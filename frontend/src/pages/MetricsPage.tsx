// Metrics: numbers per hour, shift or day from stored events, with a column chart and table.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, errorText, type MetricBucket, type MetricMeasure, type MetricPeriod, type MetricGroup, type MetricResult, type MetricSpec } from "../api";
import { useCatalog } from "../catalog";
import { EventFilterField } from "../components/fields";
import { Button, Empty, SectionTitle, StatusLine, Toggle, useWidth, type Tone } from "../components/ui";
import { Latest } from "../lib/async";
import { formatValue, labelEvery, niceTicks, shortLabel } from "../lib/metricsChart";
import { isSafeName } from "../lib/names";

const MEASURES: { value: MetricMeasure; label: string; tip: string }[] = [
  { value: "count", label: "Count", tip: "How many events" },
  { value: "distinct_tracks", label: "Distinct tracks", tip: "How many different tracked people or objects" },
  { value: "sum", label: "Sum", tip: "Sum of a number in the events" },
  { value: "mean", label: "Mean", tip: "Average of a number in the events" },
  { value: "p50", label: "Median", tip: "Middle value (half are below)" },
  { value: "p95", label: "95th percentile", tip: "95% of values are at or below this" },
  { value: "max", label: "Max", tip: "Largest value" },
  { value: "share_of_time", label: "Share of time", tip: "Seconds in the events as a share of the period, e.g. idle time" },
  { value: "rate", label: "Rate", tip: "Share (%) of the events that also match Rate of, e.g. failed inspections" },
  { value: "state_time", label: "State time", tip: "Seconds a state was confirmed (unknown time not counted); Value = the state, e.g. true" },
];
const NUMBER_MEASURES = new Set<MetricMeasure>(["sum", "mean", "p50", "p95", "max", "share_of_time", "state_time"]);
const RANGES = [{ key: "24h", label: "24 h", hours: 24 }, { key: "7d", label: "7 days", hours: 24 * 7 }, { key: "30d", label: "30 days", hours: 24 * 30 }] as const;
type RangeKey = (typeof RANGES)[number]["key"];
const BLANK: MetricSpec = { name: "", title: "", where: {}, measure: "count", field_name: "seconds", period: "hour", group_by: "none" };
const PLOT_H = 220;
const AXIS_W = 44;
const BAR_MAX = 24;

/** Single-series column chart; every column carries a hover/focus tooltip. */
function ColumnChart({ result }: { result: MetricResult }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const buckets = result.buckets;
  const values = buckets.map((b) => b.value ?? 0);
  const ticks = niceTicks(Math.max(0, ...values), 4, Math.min(0, ...values));
  const top = ticks.at(-1) ?? 1;
  const bottom = ticks[0] ?? 0;
  const plotW = Math.max(0, width - AXIS_W);
  const slot = buckets.length ? plotW / buckets.length : 0;
  const barW = Math.max(2, Math.min(BAR_MAX, slot * 0.7));
  const every = labelEvery(slot, 44);
  const y = (v: number) => PLOT_H - ((v - bottom) / (top - bottom)) * PLOT_H;
  const zero = y(0) + 4;
  const shown = hover === null ? null : buckets[hover] ?? null;
  return (
    <div ref={ref} className="relative h-[256px] w-full" data-testid="metric-chart">
      {width > 0 && (
        <svg width={width} height={256} role="img" aria-label={`${result.spec.title || result.spec.name}: ${buckets.length} periods, total ${formatValue(result.total, result.unit)}`}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={AXIS_W} x2={width} y1={y(t) + 4} y2={y(t) + 4} stroke={t === 0 ? "var(--muted)" : "var(--line)"} strokeWidth={1} />
              <text x={AXIS_W - 6} y={y(t) + 8} textAnchor="end" fontSize={10} fill="var(--muted)">{formatValue(t, result.unit)}</text>
            </g>
          ))}
          {buckets.map((b, i) => {
            const x = AXIS_W + i * slot;
            const v = b.value;
            const h = v === null ? 0 : Math.abs(y(v) - y(0)); // grows from the zero line
            const bx = x + (slot - barW) / 2;
            const up = (v ?? 0) >= 0;
            const r = Math.min(4, h, barW / 2);
            return (
              <g key={b.start}>
                {v !== null && h > 0 && (
                  <path d={up
                    ? `M${bx} ${zero} V${zero - h + r} Q${bx} ${zero - h} ${bx + r} ${zero - h} H${bx + barW - r} Q${bx + barW} ${zero - h} ${bx + barW} ${zero - h + r} V${zero} Z`
                    : `M${bx} ${zero} V${zero + h - r} Q${bx} ${zero + h} ${bx + r} ${zero + h} H${bx + barW - r} Q${bx + barW} ${zero + h} ${bx + barW} ${zero + h - r} V${zero} Z`}
                    fill="var(--accent)" opacity={hover === null || hover === i ? 1 : 0.55} />
                )}
                {i % every === 0 && (
                  <text x={x + slot / 2} y={PLOT_H + 22} textAnchor="middle" fontSize={10} fill="var(--muted)">{shortLabel(b.label, result.spec.period)}</text>
                )}
                <rect x={x} y={0} width={slot} height={PLOT_H + 8} fill="transparent" tabIndex={0} aria-label={`${b.label}: ${formatValue(v, result.unit)}`}
                  onPointerEnter={() => setHover(i)} onPointerLeave={() => setHover(null)} onFocus={() => setHover(i)} onBlur={() => setHover(null)} />
              </g>
            );
          })}
        </svg>
      )}
      {shown && hover !== null && (
        <div className="pointer-events-none absolute top-1 z-10 w-44 rounded-md border border-line bg-panel px-2 py-1 text-xs shadow"
          style={{ left: Math.min(Math.max(0, AXIS_W + hover * slot + slot / 2 - 88), Math.max(0, width - 176)) }} data-testid="metric-tooltip">
          <div className="text-sm font-semibold tabular-nums">{formatValue(shown.value, result.unit)}</div>
          <div className="truncate text-muted">{shown.label}</div>
          <div className="text-muted">{shown.events} events</div>
        </div>
      )}
    </div>
  );
}

function ResultTable({ result }: { result: MetricResult }) {
  const groups = useMemo(() => {
    const seen = new Map<string, { key: string; title: string }>();
    for (const b of result.buckets) {
      for (const g of b.groups) {
        const key = `${g.kind}:${g.name}`;
        if (!seen.has(key)) seen.set(key, { key, title: g.kind === "value" ? g.name : g.kind === "none" ? "(no value)" : "(other)" });
      }
    }
    return [...seen.values()];
  }, [result]);
  return (
    <table className="w-full table-fixed text-xs" data-testid="metric-table">
      <thead className="sticky top-0 bg-panel text-left text-muted">
        <tr className="h-8 border-b border-line">
          <th className="w-48 px-3">Period</th>
          <th className="w-28 px-2 text-right">Value</th>
          <th className="w-20 px-2 text-right">Events</th>
          {groups.map((g) => <th key={g.key} className="truncate px-2 text-right" title={g.title}>{g.title}</th>)}
        </tr>
      </thead>
      <tbody>
        {result.buckets.map((b: MetricBucket) => (
          <tr key={b.start} className="h-8 border-b border-line last:border-0">
            <td className="truncate px-3" title={`${b.start} – ${b.end}`}>{b.label}</td>
            <td className="px-2 text-right tabular-nums">{formatValue(b.value, result.unit)}</td>
            <td className="px-2 text-right tabular-nums">{b.events}</td>
            {groups.map((g) => {
              const cell = b.groups.find((x) => `${x.kind}:${x.name}` === g.key);
              return <td key={g.key} className="px-2 text-right tabular-nums">{cell ? formatValue(cell.value, result.unit) : "–"}</td>;
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function MetricsPage() {
  const { byType } = useCatalog();
  const [list, setList] = useState<MetricSpec[] | null>(null);
  const [savedName, setSavedName] = useState<string | null>(null); // null: a new, unsaved metric
  const [spec, setSpec] = useState<MetricSpec>(BLANK);
  const [range, setRange] = useState<RangeKey>("24h");
  const [result, setResult] = useState<MetricResult | null>(null);
  const [resultKey, setResultKey] = useState("");
  const [table, setTable] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const queries = useRef(new Latest());

  const categories = useMemo(() => {
    const schema = byType.get("logic.counter")?.params_schema;
    const values = schema?.$defs?.EventCategory?.enum ?? [];
    return values.filter((v): v is string => typeof v === "string");
  }, [byType]);

  const loadList = useCallback(async () => {
    try {
      const l = await api.metrics();
      setList(l);
      return l;
    } catch (e) {
      setList([]);
      setMessage({ text: `Metrics: ${errorText(e)}`, tone: "danger" });
      return [];
    }
  }, []);
  useEffect(() => {
    void loadList().then((l) => { if (l[0]) { setSpec(l[0]); setSavedName(l[0].name); } });
  }, [loadList]);

  // Values follow the definition as it is edited (unsaved too), after a short pause.
  useEffect(() => {
    const token = queries.current.next();
    const ctrl = new AbortController();
    const key = JSON.stringify([spec, range]);
    const hours = RANGES.find((r) => r.key === range)!.hours;
    const t = window.setTimeout(async () => {
      const to = new Date();
      const from = new Date(to.getTime() - hours * 3600_000);
      try {
        const r = await api.queryMetric({ ...spec, name: spec.name || "draft" }, from.toISOString(), to.toISOString(), ctrl.signal);
        if (!queries.current.isCurrent(token)) return;
        setResult(r);
        setResultKey(key);
        setMessage(r.truncated ? { text: "Too many events: showing the first million", tone: "warn" } : { text: "", tone: "muted" });
      } catch (e) {
        if (!ctrl.signal.aborted && queries.current.isCurrent(token)) {
          setResult(null); // never show another definition's numbers under this one
          setMessage({ text: errorText(e), tone: "danger" });
        }
      }
    }, 400);
    return () => { ctrl.abort(); window.clearTimeout(t); };
  }, [spec, range]);

  const dirty = useMemo(() => {
    const saved = list?.find((m) => m.name === savedName);
    return !saved || JSON.stringify(saved) !== JSON.stringify(spec);
  }, [list, savedName, spec]);
  const nameProblem = !isSafeName(spec.name) ? "Name: letters, digits, - or _ (not a device name)" : savedName === null && list?.some((m) => m.name === spec.name) ? "Name already used" : null;

  const save = async () => {
    if (nameProblem) return setMessage({ text: nameProblem, tone: "danger" });
    setBusy(true);
    try {
      const saved = await api.saveMetric(spec);
      await loadList();
      setSavedName(saved.name);
      setSpec(saved);
      setMessage({ text: `Saved ${saved.name}`, tone: "ok" });
    } catch (e) {
      setMessage({ text: errorText(e), tone: "danger" });
    } finally {
      setBusy(false);
    }
  };
  const remove = async () => {
    if (!savedName) return;
    setBusy(true);
    try {
      await api.deleteMetric(savedName);
      const l = await loadList();
      const next = l[0] ?? BLANK;
      setSpec(next);
      setSavedName(l[0] ? next.name : null);
      setMessage({ text: `Deleted ${savedName}`, tone: "muted" });
    } catch (e) {
      setMessage({ text: errorText(e), tone: "danger" });
    } finally {
      setBusy(false);
    }
  };
  const open = (m: MetricSpec) => { setSpec(m); setSavedName(m.name); };
  const set = <K extends keyof MetricSpec>(key: K, value: MetricSpec[K]) => setSpec((s) => ({ ...s, [key]: value }));
  const numberMeasure = NUMBER_MEASURES.has(spec.measure);
  const stale = result !== null && resultKey !== JSON.stringify([spec, range]);

  return (
    <>
      <div className="grid min-h-0 flex-1 grid-cols-[280px_minmax(0,1fr)]">
        <aside className="flex min-h-0 flex-col border-r border-line bg-panel" data-testid="metrics-left">
          <SectionTitle right={<Button small variant="ghost" title="New metric" disabled={busy} onClick={() => { setSpec(BLANK); setSavedName(null); }}>+</Button>}>Metrics</SectionTitle>
          <div className="min-h-0 flex-1 overflow-y-auto pb-2" data-testid="metric-list">
            {list === null && <div className="px-3 text-muted">Loading…</div>}
            {list?.length === 0 && <div className="px-3 text-muted">None</div>}
            {list?.map((m) => (
              <button key={m.name} type="button" onClick={() => open(m)} title={m.name} disabled={busy}
                className={`mx-2 flex h-10 w-[calc(100%-16px)] flex-col justify-center rounded-md px-2 text-left ${m.name === savedName ? "bg-accent text-accent-fg" : "hover:bg-raised"}`}>
                <span className="w-full truncate">{m.title || m.name}</span>
                <span className="w-full truncate text-[11px] opacity-75">{m.measure} · per {m.period}</span>
              </button>
            ))}
          </div>
        </aside>
        <section className="flex min-h-0 flex-col gap-3 overflow-y-auto p-3" data-testid="metrics-main">
          <fieldset disabled={busy} className="grid shrink-0 grid-cols-[minmax(0,1fr)_minmax(0,1fr)] gap-3 rounded-lg border border-line bg-panel p-3" data-testid="metric-editor">
            <div className="grid grid-cols-[72px_minmax(0,1fr)] content-start items-center gap-2 text-xs">
              <label htmlFor="m-title" className="text-muted">Title</label>
              <input id="m-title" className="field" value={spec.title} onChange={(e) => set("title", e.target.value)} />
              <label htmlFor="m-name" className="text-muted" title="File name: letters, digits, - or _">Name</label>
              <input id="m-name" className="field" value={spec.name} readOnly={savedName !== null} aria-invalid={Boolean(spec.name) && Boolean(nameProblem)} onChange={(e) => set("name", e.target.value)} />
              <label htmlFor="m-measure" className="text-muted">Measure</label>
              <select id="m-measure" className="field" value={spec.measure} title={MEASURES.find((m) => m.value === spec.measure)?.tip} onChange={(e) => set("measure", e.target.value as MetricMeasure)}>
                {MEASURES.map((m) => <option key={m.value} value={m.value} title={m.tip}>{m.label}</option>)}
              </select>
              <label htmlFor="m-field" className={`text-muted ${numberMeasure ? "" : "invisible"}`} title={spec.measure === "state_time" ? "The state value: true, false, a choice" : "score, or a number in the events' evidence (e.g. seconds)"}>{spec.measure === "state_time" ? "Value" : "Number"}</label>
              <input id="m-field" className={`field ${numberMeasure ? "" : "invisible"}`} value={spec.field_name} onChange={(e) => set("field_name", e.target.value)} />
              <label htmlFor="m-period" className="text-muted">Per</label>
              <select id="m-period" className="field" value={spec.period} onChange={(e) => set("period", e.target.value as MetricPeriod)}>
                <option value="hour">hour</option><option value="shift">shift</option><option value="day">day</option>
              </select>
              <label htmlFor="m-source" className="text-muted" title="events: stored events. inspections: resolved inspections with their current (corrected) result">From</label>
              <select id="m-source" className="field" value={spec.source ?? "events"} onChange={(e) => set("source", e.target.value as "events" | "inspections" | "occurrences")}>
                <option value="events">events</option><option value="inspections">inspections</option><option value="occurrences">occurrences</option>
              </select>
              <label htmlFor="m-group" className="text-muted" title="Also split values by this (table)">Split by</label>
              <select id="m-group" className="field" value={spec.group_by} onChange={(e) => set("group_by", e.target.value as MetricGroup)}>
                {["none", "zone", "subject", "track", "action", "camera", "station"].map((g) => <option key={g} value={g}>{g}</option>)}
              </select>
            </div>
            <div className="flex min-w-0 flex-col gap-2 text-xs">
              <span className="text-muted" title="Which stored events the metric uses">Events</span>
              <EventFilterField id="m-where" value={spec.where} categories={categories} readOnly={false} onChange={(f) => set("where", (f ?? {}) as Record<string, unknown>)} />
              <div className={`flex flex-col gap-2 ${spec.measure === "rate" ? "" : "invisible"}`} data-testid="metric-rate-of">
                <span className="text-muted" title="The share of the events above that also match this">Rate of</span>
                <EventFilterField id="m-rate-of" value={spec.rate_of ?? {}} categories={categories} readOnly={false} onChange={(f) => set("rate_of", (f ?? {}) as Record<string, unknown>)} />
              </div>
              <div className="mt-auto flex gap-2">
                <Button className={`w-20 ${savedName ? "" : "invisible"}`} variant="danger" disabled={busy} onClick={() => void remove()} title="Delete this metric">Delete</Button>
                <div className="flex-1" />
                <Button variant="primary" className="w-20" disabled={busy || !dirty} onClick={() => void save()} title={nameProblem ?? "Save this metric"}>Save</Button>
              </div>
            </div>
          </fieldset>
          <div className="flex h-8 shrink-0 items-center gap-3">
            <div className="inline-flex overflow-hidden rounded-lg border border-line" role="group" aria-label="Time range">
              {RANGES.map((r) => (
                <button key={r.key} type="button" aria-pressed={range === r.key} onClick={() => setRange(r.key)}
                  className={`h-7 w-20 text-xs ${range === r.key ? "bg-accent text-accent-fg" : "bg-panel hover:bg-raised"}`}>{r.label}</button>
              ))}
            </div>
            <span className="truncate text-xs text-muted" title="Periods follow the site's time zone and shifts">{result ? `Time zone ${result.timezone}` : ""}</span>
            <div className="flex-1" />
            <Toggle checked={table} onChange={setTable} label="Table" title="Show the values as a table" />
          </div>
          <div className={`grid shrink-0 grid-cols-3 gap-3 transition-opacity ${stale ? "opacity-40" : ""}`} data-testid="metric-tiles">
            {[
              { label: "Total", value: result ? formatValue(result.total, result.unit) : "–", tip: "Over the whole range" },
              { label: "Events", value: result ? String(result.events_read) : "–", tip: "Stored events used" },
              { label: "Periods", value: result ? String(result.buckets.length) : "–", tip: `Periods of one ${spec.period}` },
            ].map((t) => (
              <div key={t.label} className="flex h-20 flex-col justify-center rounded-lg border border-line bg-panel px-4" title={t.tip}>
                <span className="text-xs text-muted">{t.label}</span>
                <span className="text-2xl font-semibold tabular-nums">{t.value}</span>
              </div>
            ))}
          </div>
          <div className="flex h-[288px] shrink-0 flex-col rounded-lg border border-line bg-panel" data-testid="metric-panel">
            <div className="flex h-8 shrink-0 items-center px-3 text-xs font-medium">{spec.title || spec.name || "New metric"}</div>
            <div className={`min-h-0 flex-1 px-2 transition-opacity ${table ? "overflow-y-auto" : ""} ${stale ? "opacity-40" : ""}`} aria-busy={stale}>
              {!result ? <Empty>Loading…</Empty> : table ? <ResultTable result={result} /> : <ColumnChart result={result} />}
            </div>
          </div>
        </section>
      </div>
      <StatusLine text={message.text} tone={message.tone} />
    </>
  );
}
