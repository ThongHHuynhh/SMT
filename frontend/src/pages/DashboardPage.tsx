// Results → Dashboard: one customizable dashboard per station, camera, workflow and node.
// The bar picks the level (Station › Camera › Workflow › Node); Edit moves, resizes, adds and
// sets up widgets; Save keeps the layout for that level.
import { useEffect, useMemo, useRef, useState } from "react";
import { api, errorText } from "../api";
import { useCatalog } from "../catalog";
import { PageBar } from "../components/subtabs";
import { Button, StatusLine, useConfirm, useWidth, type Tone } from "../components/ui";
import { CameraPicture, Donut, NodesTable, ResultsTable, Series, Tile } from "../dashboard/Charts";
import { WidgetSettings } from "../dashboard/WidgetSettings";
import { Latest } from "../lib/async";
import {
  CHART_LABEL, chartProblem, gridHeight, LEVEL_CHARTS, levelOf, newWidget, place, WINDOW_LABEL,
  type Chart, type Layout, type Rect, type Tree, type Widget, type WidgetData,
} from "../lib/dashboard";
import { useDirty } from "../lib/dirty";

const GAP = 8;
const ROW = 88;
const POLL_MS = 5000;
const PICK_KEY = "vi-dashboard-pick";
type Pick = { camera: string; workflow: string; node: string };

function readPick(): Pick {
  try {
    const p = JSON.parse(localStorage.getItem(PICK_KEY) ?? "{}") as Partial<Pick>;
    return { camera: p.camera ?? "", workflow: p.workflow ?? "", node: p.node ?? "" };
  } catch {
    return { camera: "", workflow: "", node: "" };
  }
}

type Drag = { id: string; mode: "move" | "resize"; x0: number; y0: number; orig: Rect };

function Grid({ widgets, editing, selected, onSelect, onChange, body }: {
  widgets: Widget[]; editing: boolean; selected: string | null;
  onSelect: (id: string) => void; onChange: (widgets: Widget[]) => void; body: (w: Widget) => React.ReactNode;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [preview, setPreview] = useState<Widget[] | null>(null);
  const drag = useRef<Drag | null>(null);
  const shown = preview ?? widgets;
  const col = (width - GAP * 11) / 12;
  const pos = (w: Rect) => ({ left: w.x * (col + GAP), top: w.y * (ROW + GAP), width: w.w * col + (w.w - 1) * GAP, height: w.h * ROW + (w.h - 1) * GAP });

  useEffect(() => {
    const move = (e: PointerEvent) => {
      const d = drag.current;
      if (!d) return;
      const dx = Math.round((e.clientX - d.x0) / (col + GAP));
      const dy = Math.round((e.clientY - d.y0) / (ROW + GAP));
      const r = d.mode === "move" ? { ...d.orig, x: d.orig.x + dx, y: d.orig.y + dy } : { ...d.orig, w: d.orig.w + dx, h: d.orig.h + dy };
      setPreview(place(widgets, d.id, r));
    };
    const up = () => {
      if (!drag.current) return;
      drag.current = null;
      setPreview((p) => { if (p) onChange(p); return null; });
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    return () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
  }, [widgets, col, onChange]);

  const start = (e: React.PointerEvent, w: Widget, mode: Drag["mode"]) => {
    if (!editing || e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    onSelect(w.id);
    drag.current = { id: w.id, mode, x0: e.clientX, y0: e.clientY, orig: { x: w.x, y: w.y, w: w.w, h: w.h } };
  };

  const rows = Math.max(gridHeight(shown) + (editing ? 2 : 0), 1);
  return (
    <div ref={ref} className="relative" style={{ height: rows * (ROW + GAP) }} data-testid="dashboard-grid">
      {editing && width > 0 && Array.from({ length: rows * 12 }, (_, i) => (
        <div key={i} className="absolute rounded-md bg-raised" style={pos({ x: i % 12, y: Math.floor(i / 12), w: 1, h: 1 })} />
      ))}
      {width > 0 && shown.map((w) => (
        <section key={w.id} style={pos(w)} data-testid={`widget-${w.id}`}
          className={`absolute flex flex-col overflow-hidden rounded-lg border bg-panel ${selected === w.id && editing ? "border-accent ring-2 ring-accent/40" : "border-line"}`}
          onPointerDown={() => editing && onSelect(w.id)}>
          <header className={`flex h-7 shrink-0 items-center gap-2 px-2 text-xs ${editing ? "cursor-move select-none" : ""}`} onPointerDown={(e) => start(e, w, "move")}>
            <span className="min-w-0 flex-1 truncate font-medium" title={w.title}>{w.title || CHART_LABEL[w.chart]}</span>
            {w.chart !== "picture" && <span className="shrink-0 text-muted">{WINDOW_LABEL[w.window]}</span>}
          </header>
          <div className="min-h-0 flex-1">{body(w)}</div>
          {editing && (
            <div className="absolute right-0 bottom-0 h-4 w-4 cursor-se-resize" title="Resize" onPointerDown={(e) => start(e, w, "resize")}>
              <svg viewBox="0 0 10 10" className="h-full w-full text-muted"><path d="M9 3 3 9M9 6 6 9" stroke="currentColor" strokeWidth={1.2} /></svg>
            </div>
          )}
        </section>
      ))}
    </div>
  );
}

export function DashboardPage() {
  const { byType } = useCatalog();
  const [tree, setTree] = useState<Tree | null>(null);
  const [pick, setPick] = useState<Pick>(readPick);
  const [saved, setSaved] = useState<{ key: string; layout: Layout; isSaved: boolean } | null>(null);
  const [draft, setDraft] = useState<Layout | null>(null);
  const [past, setPast] = useState<Layout[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [data, setData] = useState<Record<string, WidgetData>>({});
  const [status, setStatus] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const [armed, confirm] = useConfirm();
  const loads = useRef(new Latest());

  const station = tree?.station.id ?? "";
  const workflow = tree?.workflows.find((w) => w.key === pick.workflow);
  const camera = tree?.cameras.find((c) => c.id === pick.camera);
  const { level, key, scope } = levelOf(station, camera ? pick.camera : "", workflow ? pick.workflow : "", workflow && workflow.nodes.some((n) => n.id === pick.node) ? pick.node : "");
  const editing = draft !== null;
  const layout = draft ?? (saved?.key === key ? saved.layout : null);
  const changed = editing && JSON.stringify(draft) !== JSON.stringify(saved?.layout);
  useDirty("dashboard", changed, "dashboard layout");
  const categories = useMemo(() => {
    const values = byType.get("logic.counter")?.params_schema?.$defs?.EventCategory?.enum ?? [];
    return values.filter((v): v is string => typeof v === "string");
  }, [byType]);
  const activeWorkflow = tree?.workflows.find((w) => w.active);
  const nodesOf = (workflow ?? activeWorkflow)?.nodes ?? [];

  useEffect(() => {
    api.dashboardTree().then(setTree, (e) => setStatus({ text: `Dashboard: ${errorText(e)}`, tone: "danger" }));
  }, []);
  useEffect(() => { try { localStorage.setItem(PICK_KEY, JSON.stringify(pick)); } catch { /* storage blocked */ } }, [pick]);

  // The layout of the level shown.
  useEffect(() => {
    if (!station) return;
    const token = loads.current.next();
    setDraft(null);
    setSelected(null);
    api.dashboardLayout(level, key).then((r) => {
      if (loads.current.isCurrent(token)) setSaved({ key, layout: r.layout, isSaved: r.saved });
    }, (e) => setStatus({ text: `Layout: ${errorText(e)}`, tone: "danger" }));
  }, [station, level, key]);

  // Widget data: every 5 s while visible; at once (debounced) after an edit.
  const scopeJson = JSON.stringify(scope);
  const widgetsJson = JSON.stringify(layout?.widgets.filter((w) => !chartProblem(w)) ?? []);
  useEffect(() => {
    if (!layout) return;
    const widgets = JSON.parse(widgetsJson) as Widget[];
    const ctl = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const load = async () => {
      if (!document.hidden && widgets.length) {
        try {
          const r = await api.dashboardData(JSON.parse(scopeJson), widgets, ctl.signal);
          setData(r.widgets);
          setStatus((s) => (s.tone === "danger" && s.text.startsWith("Data") ? { text: "", tone: "muted" } : s));
        } catch (e) {
          if (ctl.signal.aborted) return;
          setStatus({ text: `Data: ${errorText(e)}`, tone: "danger" });
        }
      }
      timer = setTimeout(() => void load(), POLL_MS);
    };
    timer = setTimeout(() => void load(), editing ? 400 : 0);
    return () => { ctl.abort(); clearTimeout(timer); };
  }, [scopeJson, widgetsJson, editing, layout]);

  const choose = (next: Partial<Pick>) => {
    if (changed && !window.confirm("Discard unsaved dashboard changes?")) return;
    setPick((p) => ({ ...p, ...next }));
  };
  const edit = (next: Layout) => { setPast((p) => [...p.slice(-30), draft ?? next]); setDraft(next); };
  const setWidgets = (widgets: Widget[]) => draft && edit({ ...draft, widgets });
  const sel = draft?.widgets.find((w) => w.id === selected);

  const save = async () => {
    if (!draft) return;
    const bad = draft.widgets.map((w) => [w, chartProblem(w)] as const).find(([, p]) => p);
    if (bad) return setStatus({ text: `${bad[0].title || bad[0].id}: ${bad[1]}`, tone: "danger" });
    try {
      const r = await api.saveDashboardLayout(level, key, draft);
      setSaved({ key, layout: r.layout, isSaved: true });
      setDraft(null);
      setPast([]);
      setStatus({ text: "Saved", tone: "ok" });
    } catch (e) {
      setStatus({ text: `Save: ${errorText(e)}`, tone: "danger" });
    }
  };
  const reset = async () => {
    try {
      const r = await api.resetDashboardLayout(level, key);
      setSaved({ key, layout: r.layout, isSaved: false });
      setDraft(null);
      setPast([]);
      setStatus({ text: "Back to the default layout", tone: "ok" });
    } catch (e) {
      setStatus({ text: `Reset: ${errorText(e)}`, tone: "danger" });
    }
  };

  const openNode = (id: string) => {
    if (editing) return;
    choose({ workflow: workflow?.key ?? activeWorkflow?.key ?? "", node: id });
  };

  const body = (w: Widget) => {
    const d = data[w.id];
    const problem = chartProblem(w);
    if (problem) return <div className="flex h-full items-center justify-center px-2 text-center text-xs text-danger">{problem}</div>;
    if (w.chart === "picture") return <CameraPicture camera={camera} />;
    if (!d) return <div className="flex h-full items-center justify-center text-xs text-muted">…</div>;
    if (d.error) return <div className="flex h-full items-center justify-center px-2 text-center text-xs text-danger" title={d.error}>{d.error}</div>;
    if (d.note) return <div className="flex h-full items-center justify-center px-2 text-center text-xs text-muted">{d.note}</div>;
    switch (w.chart) {
      case "tile": return <Tile data={d} />;
      case "line": return <Series widget={w} data={d} bars={false} />;
      case "bar": return <Series widget={w} data={d} bars />;
      case "donut": return <Donut data={d} />;
      case "passfail": return <Donut data={d} results />;
      case "table": return <ResultsTable data={d} />;
      case "nodes": return <NodesTable data={d} nodes={nodesOf} onNode={editing ? undefined : openNode} />;
      default: return null;
    }
  };

  return (
    <>
      <PageBar>
        <nav className="flex min-w-0 flex-1 items-center gap-1 overflow-hidden" aria-label="Dashboard level" data-testid="dashboard-crumbs">
          {editing ? (
            <span className="truncate text-muted" data-testid="dashboard-editing">Editing the {level} dashboard{level === "station" ? "" : ` · ${level === "camera" ? camera?.name ?? "" : key}`}</span>
          ) : (<>
          <button type="button" className={`h-7 max-w-32 shrink-0 truncate rounded-md px-2 font-medium ${level === "station" ? "bg-raised" : "hover:bg-raised"}`}
            onClick={() => choose({ camera: "", workflow: "", node: "" })} title="This PC's station">{station || "…"}</button>
          <span className="text-muted">›</span>
          <select className="field h-7 w-36 shrink-0" value={camera ? pick.camera : ""} aria-label="Camera" title="Camera" onChange={(e) => choose({ camera: e.target.value })}>
            <option value="">All cameras</option>
            {tree?.cameras.map((c) => <option key={c.id} value={c.id}>{c.name === c.id ? c.id : `${c.name} (${c.id})`}</option>)}
          </select>
          <span className="text-muted">›</span>
          <select className="field h-7 w-48 shrink-0" value={workflow ? pick.workflow : ""} aria-label="Workflow" title="Workflow (every revision of it)"
            onChange={(e) => choose({ workflow: e.target.value, node: "" })}>
            <option value="">All workflows</option>
            {tree?.workflows.map((w) => <option key={w.key} value={w.key}>{w.active ? "● " : ""}{w.key}</option>)}
          </select>
          <span className="text-muted">›</span>
          <select className="field h-7 w-36 shrink-0" value={workflow && pick.node ? pick.node : ""} aria-label="Node" title="Node" disabled={!workflow}
            onChange={(e) => choose({ node: e.target.value })}>
            <option value="">All nodes</option>
            {workflow?.nodes.map((n) => <option key={n.id} value={n.id}>{n.id}</option>)}
          </select>
          </>)}
        </nav>
        {editing ? (
          <>
            <select className="field h-7 w-36" value="" aria-label="Add widget" title="Add a widget at the bottom" disabled={(draft?.widgets.length ?? 0) >= 40}
              onChange={(e) => {
                if (!draft || !e.target.value) return;
                const w = newWidget(e.target.value as Chart, draft.widgets);
                edit({ ...draft, widgets: [...draft.widgets, w] });
                setSelected(w.id);
              }}>
              <option value="">Add widget…</option>
              {LEVEL_CHARTS[level].map((c) => <option key={c} value={c}>{CHART_LABEL[c]}</option>)}
            </select>
            <Button disabled={!past.length} onClick={() => { setDraft(past[past.length - 1] ?? draft); setPast((p) => p.slice(0, -1)); }} title="Undo">Undo</Button>
            <Button className="w-28" variant="danger" onClick={() => confirm("reset", () => void reset())} title="Forget this level's saved layout">
              {armed === "reset" ? "Confirm" : "Default"}
            </Button>
            <Button onClick={() => { setDraft(null); setPast([]); setSelected(null); }}>Cancel</Button>
            <Button variant="primary" className="w-20" disabled={!changed} onClick={() => void save()}>Save</Button>
          </>
        ) : (
          <Button className="w-20" disabled={!layout} onClick={() => layout && setDraft(layout)} title="Move, resize, add and set up widgets">Edit</Button>
        )}
      </PageBar>
      <div className="flex min-h-0 flex-1">
        <div className="min-h-0 min-w-0 flex-1 overflow-y-auto p-3" data-testid="dashboard" data-level={level}>
          {layout && (
            <Grid widgets={layout.widgets} editing={editing} selected={selected} onSelect={setSelected}
              onChange={setWidgets} body={body} />
          )}
          {layout && !layout.widgets.length && !editing && (
            <div className="p-6 text-center text-muted">No widgets · Edit to add some</div>
          )}
        </div>
        {editing && (
          <aside className="w-80 shrink-0 overflow-y-auto border-l border-line bg-panel" data-testid="dashboard-settings">
            {sel ? (
              <WidgetSettings key={sel.id} widget={sel} level={level} categories={categories}
                onChange={(w) => draft && edit({ ...draft, widgets: draft.widgets.map((x) => (x.id === w.id ? w : x)) })}
                onRemove={() => { if (draft) { edit({ ...draft, widgets: draft.widgets.filter((x) => x.id !== sel.id) }); setSelected(null); } }}
                onDuplicate={() => {
                  if (!draft) return;
                  const copy = { ...sel, id: newWidget(sel.chart, draft.widgets).id, y: gridHeight(draft.widgets) };
                  edit({ ...draft, widgets: [...draft.widgets, copy] });
                  setSelected(copy.id);
                }} />
            ) : (
              <div className="p-3 text-xs text-muted">Select a widget</div>
            )}
          </aside>
        )}
      </div>
      <StatusLine text={status.text || (saved && saved.key === key && !saved.isSaved && !editing ? "Default layout" : "")} tone={status.tone} />
    </>
  );
}
