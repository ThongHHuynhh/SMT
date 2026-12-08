// Settings of the selected widget (edit mode): what it shows, how, and over which window.
import { EventFilterField } from "../components/fields";
import { Button } from "../components/ui";
import { readFilter } from "../lib/eventFilter";
import {
  CHART_LABEL, CHART_TIP, chartProblem, GROUP_LABEL, LEVEL_CHARTS, MEASURE_LABEL, NODE_MEASURE_LABEL, SOURCE_LABEL, WINDOW_LABEL,
  type Chart, type Group, type Level, type Measure, type NodeMeasure, type Source, type Widget, type Window,
} from "../lib/dashboard";

const NUMBER_MEASURES: Measure[] = ["sum", "mean", "p50", "p95", "max", "share_of_time"];

function Row({ label, tip, children }: { label: string; tip?: string; children: React.ReactNode }) {
  return (
    <label className="flex flex-col gap-0.5" title={tip}>
      <span className="text-xs text-muted">{label}</span>
      {children}
    </label>
  );
}

export function WidgetSettings({ widget, level, categories, onChange, onRemove, onDuplicate }: {
  widget: Widget; level: Level; categories: string[];
  onChange: (w: Widget) => void; onRemove: () => void; onDuplicate: () => void;
}) {
  const set = <K extends keyof Widget>(k: K, v: Widget[K]) => onChange({ ...widget, [k]: v });
  const nodes = widget.source === "nodes";
  const metric = ["tile", "line", "bar", "donut", "passfail"].includes(widget.chart);
  const problem = chartProblem(widget);
  const sources: Source[] = widget.chart === "nodes" ? ["nodes"] : widget.chart === "table" || widget.chart === "passfail"
    ? ["events", "inspections", "occurrences"] : ["events", "inspections", "occurrences", "nodes"];
  const groups: Group[] = nodes ? ["none", "node"] : ["none", "action", "camera", "node", "zone", "subject", "track", "result"];
  return (
    <div className="flex flex-col gap-2 p-3" data-testid="widget-settings">
      <Row label="Title"><input className="field" value={widget.title} maxLength={120} onChange={(e) => set("title", e.target.value)} /></Row>
      <Row label="Chart" tip={CHART_TIP[widget.chart]}>
        <select className="field" value={widget.chart} onChange={(e) => {
          const chart = e.target.value as Chart;
          onChange({ ...widget, chart, source: chart === "nodes" ? "nodes" : widget.source === "nodes" && (chart === "table" || chart === "passfail") ? "events" : widget.source,
            group_by: chart === "donut" && widget.group_by === "none" ? (widget.source === "nodes" ? "node" : "action") : widget.group_by });
        }}>
          {LEVEL_CHARTS[level].map((c) => <option key={c} value={c} title={CHART_TIP[c]}>{CHART_LABEL[c]}</option>)}
        </select>
      </Row>
      {widget.chart !== "picture" && (
        <>
          {widget.chart !== "nodes" && (
            <Row label="Data" tip="Stored results, or how the nodes ran">
              <select className="field" value={widget.source} onChange={(e) => {
                const source = e.target.value as Source;
                onChange({ ...widget, source, group_by: source === "nodes" && !["none", "node"].includes(widget.group_by) ? "none" : widget.group_by });
              }}>
                {sources.map((s) => <option key={s} value={s}>{SOURCE_LABEL[s]}</option>)}
              </select>
            </Row>
          )}
          {nodes && widget.chart !== "nodes" && (
            <Row label="Measure">
              <select className="field" value={widget.node_measure} onChange={(e) => set("node_measure", e.target.value as NodeMeasure)}>
                {(Object.keys(NODE_MEASURE_LABEL) as NodeMeasure[]).map((m) => <option key={m} value={m}>{NODE_MEASURE_LABEL[m]}</option>)}
              </select>
            </Row>
          )}
          {!nodes && (
            <Row label="Which" tip="Results to use; empty = all">
              <EventFilterField id={`wf-${widget.id}`} value={widget.where} categories={categories} readOnly={false} onChange={(f) => set("where", readFilter(f ?? {}))} />
            </Row>
          )}
          {!nodes && metric && widget.chart !== "passfail" && (
            <Row label="Measure">
              <select className="field" value={widget.measure} onChange={(e) => set("measure", e.target.value as Measure)}>
                {(Object.keys(MEASURE_LABEL) as Measure[]).map((m) => <option key={m} value={m}>{MEASURE_LABEL[m]}</option>)}
              </select>
            </Row>
          )}
          {!nodes && metric && NUMBER_MEASURES.includes(widget.measure) && (
            <Row label="Number" tip="score, or a number in the event's evidence (e.g. seconds)">
              <input className="field" value={widget.field_name} maxLength={64} onChange={(e) => set("field_name", e.target.value)} />
            </Row>
          )}
          {!nodes && widget.measure === "rate" && metric && (
            <Row label="Of which" tip="Rate: the share (%) of the results above that also match this">
              <EventFilterField id={`wr-${widget.id}`} value={widget.rate_of ?? {}} categories={categories} readOnly={false} onChange={(f) => set("rate_of", readFilter(f ?? {}))} />
            </Row>
          )}
          {metric && widget.chart !== "passfail" && (
            <Row label="Split by">
              <select className="field" value={widget.group_by} onChange={(e) => set("group_by", e.target.value as Group)}>
                {groups.map((g) => <option key={g} value={g}>{GROUP_LABEL[g]}</option>)}
              </select>
            </Row>
          )}
          <Row label="Window">
            <select className="field" value={widget.window} onChange={(e) => set("window", e.target.value as Window)}>
              {(Object.keys(WINDOW_LABEL) as Window[]).map((w) => <option key={w} value={w}>{WINDOW_LABEL[w]}</option>)}
            </select>
          </Row>
        </>
      )}
      <div className="h-5 truncate text-xs text-danger" title={problem ?? ""}>{problem}</div>
      <div className="flex gap-2">
        <Button className="flex-1" onClick={onDuplicate}>Duplicate</Button>
        <Button className="flex-1" variant="danger" onClick={onRemove}>Remove</Button>
      </div>
    </div>
  );
}
