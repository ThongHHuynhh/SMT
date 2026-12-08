// Node editor: workflow picker, palette, canvas, inspector, validate/save/deploy, undo/redo.
import {
  addEdge, applyEdgeChanges, applyNodeChanges, Background, BackgroundVariant, Controls, ReactFlow, ReactFlowProvider, useReactFlow,
  type Connection, type EdgeChange, type IsValidConnection, type NodeChange,
} from "@xyflow/react";
import { useCallback, useEffect, useMemo, useReducer, useRef, useState, type DragEvent } from "react";
import { api, ApiError, errorText, type DeploymentSummary, type EditorRun, type Graph, type GraphListItem, type Issue, type PackAdded } from "../api";
import { useCatalog } from "../catalog";
import { Button, Empty, isTyping, SectionTitle, StatusLine, Toolbar, type Tone } from "../components/ui";
import { Latest } from "../lib/async";
import { useDirty } from "../lib/dirty";
import { cameraOf } from "../lib/regions";
import { docGraph, docJson, editorReducer, initialEditor, type Doc } from "../lib/editorDoc";
import { edgeId, graphToFlow, uniqueNodeId, wireProblem, applyIssues, type VNode } from "../lib/graphFlow";
import { AddMonitorDialog } from "../editor/AddMonitorDialog";
import { DraftDialog } from "../editor/DraftDialog";
import { Inspector } from "../editor/Inspector";
import { nodeTypes } from "../editor/NodeCard";
import { GraphPicker, nameProblem } from "../editor/GraphPicker";
import { DRAG_MIME, Palette } from "../editor/Palette";
import { useEdgeColors } from "../editor/edgeColors";
import { RunContext, Viewer, type RunView } from "../editor/runView";

const LAST_KEY = "vi-editor-graph";

function storageGet(k: string): string | null {
  try { return localStorage.getItem(k); } catch { return null; }
}
function storageSet(k: string, v: string) {
  try { localStorage.setItem(k, v); } catch { /* storage blocked */ }
}

function issuesText(issues: Issue[]): string {
  const errors = issues.filter((i) => i.severity === "error").length;
  const label = errors ? `${errors} error${errors > 1 ? "s" : ""}` : `${issues.length} warning${issues.length > 1 ? "s" : ""}`;
  return `${label}: ${issues.map((i) => (i.node_id ? `${i.node_id}: ${i.message}` : i.message)).join("; ")}`;
}

type Status = { text: string; tone: Tone };
const ANY_DOC = -1; // status shown whichever document is open

function Editor() {
  const { catalog, error: catalogError, byType } = useCatalog();
  const rf = useReactFlow();
  const [graphs, setGraphs] = useState<GraphListItem[] | null>(null);
  const [st, dispatch] = useReducer(editorReducer, initialEditor);
  // Issues and status belong to one document (st.id); results for another document are hidden.
  const [issueState, setIssueState] = useState<{ id: number; issues: Issue[] }>({ id: 0, issues: [] });
  const [statusState, setStatusState] = useState<{ id: number; status: Status }>({ id: ANY_DOC, status: { text: "", tone: "muted" } });
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [drafting, setDrafting] = useState(false);
  const [addingMonitor, setAddingMonitor] = useState(false);
  // The editor's own run of the canvas (nothing stored): node lights, pictures, Viewer.
  const [run, setRun] = useState<EditorRun | null>(null);
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());
  const [pinned, setPinned] = useState<string | null>(null);
  const runView = useMemo<RunView>(() => ({
    run, expanded, pinned, pin: setPinned,
    toggle: (id) => setExpanded((cur) => { const next = new Set(cur); if (next.has(id)) next.delete(id); else next.add(id); return next; }),
  }), [run, expanded, pinned]);
  const stRef = useRef(st);
  stRef.current = st; // read-only mirror for callbacks
  const opens = useRef(new Latest());
  const validations = useRef(new Latest());
  const dragStart = useRef<Doc | null>(null);
  const wrapper = useRef<HTMLDivElement>(null);

  const { doc, name: current } = st;
  const graphJson = useMemo(() => docJson(doc), [doc]);
  const dirty = current !== null && graphJson !== st.saved;
  useDirty("editor", dirty, `graph ${current ?? ""}`);
  // Deploy button edge: what the station runs vs this canvas (hash from validation).
  const [checked, setChecked] = useState<{ json: string; hash: string } | null>(null);
  const [active, setActive] = useState<DeploymentSummary | null>(null);
  const [failed, setFailed] = useState<{ json: string; reason: string } | null>(null);
  const loadActive = useCallback(() => {
    api.activeDeployment().then((d) => setActive(d), () => setActive(null));
  }, []);
  useEffect(() => {
    loadActive();
    const t = setInterval(loadActive, 10_000); // deploys from elsewhere (CLI, another tab)
    return () => clearInterval(t);
  }, [loadActive]);
  const hash = checked?.json === graphJson ? checked.hash : null;
  const deployState = deployStateOf({ hasGraph: current !== null, dirty, hash, active, failed: failed?.json === graphJson ? failed.reason : null });

  const issues = issueState.id === st.id ? issueState.issues : [];
  const status = statusState.id === st.id || statusState.id === ANY_DOC ? statusState.status : { text: "", tone: "muted" as Tone };
  const setStatus = useCallback((s: Status, id: number = stRef.current.id) => setStatusState({ id, status: s }), []);
  const setIssues = useCallback((list: Issue[], id: number) => setIssueState({ id, issues: list }), []);
  const change = useCallback((update: (d: Doc) => Doc) => dispatch({ type: "edit", update }), []);

  // ---- graph library
  const loadList = useCallback(async () => {
    try {
      const list = await api.graphs();
      setGraphs(list);
      return list;
    } catch (e) {
      setGraphs([]);
      setStatus({ text: `Graphs: ${errorText(e)}`, tone: "danger" }, ANY_DOC);
      return [];
    }
  }, [setStatus]);

  const open = useCallback(async (name: string) => {
    const token = opens.current.next(); // the latest open wins, whatever order responses arrive in
    try {
      const g = await api.graph(name);
      if (!opens.current.isCurrent(token)) return;
      const flow = graphToFlow(g);
      dispatch({ type: "load", name, doc: { title: g.name, nodes: flow.nodes, edges: flow.edges, ui: g.ui } });
      storageSet(LAST_KEY, name);
      requestAnimationFrame(() => rf.fitView({ padding: 0.2 }));
    } catch (e) {
      if (opens.current.isCurrent(token)) setStatus({ text: `Open ${name}: ${errorText(e)}`, tone: "danger" }, ANY_DOC);
    }
  }, [rf, setStatus]);

  useEffect(() => {
    void loadList().then((list) => {
      const last = storageGet(LAST_KEY);
      const pick = list.find((g) => g.name === last) ?? list[0];
      if (pick && stRef.current.name === null) void open(pick.name);
    });
  }, [loadList, open]);

  const guardDiscard = () => !dirty || window.confirm("Discard unsaved changes?");

  // ---- validation (debounced on every edit)
  const validate = useCallback(async (json: string) => {
    const token = validations.current.next();
    const id = stRef.current.id;
    try {
      const r = await api.validate(JSON.parse(json) as Graph);
      if (!validations.current.isCurrent(token) || stRef.current.id !== id) return;
      if (docJson(stRef.current.doc) !== json) return; // edited since; the next validation reports
      setIssues(r.issues, id);
      if (r.hash) setChecked({ json, hash: r.hash });
      setStatus(r.issues.length ? { text: issuesText(r.issues), tone: r.valid ? "warn" : "danger" } : { text: `Valid · ${r.hash?.slice(0, 12) ?? ""}`, tone: "ok" }, id);
    } catch (e) {
      if (validations.current.isCurrent(token)) setStatus({ text: `Validate: ${errorText(e)}`, tone: "danger" }, id);
    }
  }, [setIssues, setStatus]);
  useEffect(() => {
    if (current === null) return;
    const t = setTimeout(() => void validate(graphJson), 500);
    return () => clearTimeout(t);
  }, [graphJson, current, validate]);

  // ---- actions: each captures the document id and only affects that document when it returns
  const save = useCallback(async () => {
    const { id, name, doc: d } = stRef.current;
    if (name === null) return;
    setBusy(true);
    try {
      const sent = docGraph(d);
      await api.saveGraph(name, sent);
      dispatch({ type: "saved", id, json: JSON.stringify(sent) }); // snapshot only; newer edits stay dirty
      setStatus({ text: `Saved ${name}`, tone: "ok" }, id);
      void loadList();
    } catch (e) {
      setStatus({ text: `Save ${name}: ${errorText(e)}`, tone: "danger" }, id);
    } finally {
      setBusy(false);
    }
  }, [loadList, setStatus]);

  const deploy = async () => {
    const { id, name, doc: d } = stRef.current;
    const sentNote = note;
    setBusy(true);
    try {
      const { status: code, data } = await api.deploy(docGraph(d), sentNote.trim(), name ?? undefined);
      setIssues([], id);
      setFailed(null);
      setActive(data);
      setStatus(code === 201 ? { text: `Deployed revision ${data.revision}`, tone: "ok" } : { text: `Unchanged · revision ${data.revision} active`, tone: "muted" }, id);
      if (code === 201 && stRef.current.id === id) setNote((cur) => (cur === sentNote ? "" : cur));
    } catch (e) {
      const json = docJson(d);
      if (e instanceof ApiError && e.issues.length) {
        setIssues(e.issues, id);
        setFailed({ json, reason: issuesText(e.issues) });
        setStatus({ text: `Not deployed · ${issuesText(e.issues)}`, tone: "danger" }, id);
      } else {
        setFailed({ json, reason: errorText(e) });
        setStatus({ text: `Deploy: ${errorText(e)}`, tone: "danger" }, id);
      }
    } finally {
      setBusy(false);
    }
  };

  // Picker actions resolve true when done, so the picker closes; false keeps it open.
  const saveAndOpen = async (name: string, graph: Graph, verb: string, after?: () => Promise<void>) => {
    const problem = nameProblem(name, await loadList());
    if (problem) {
      setStatus({ text: `${verb}: ${problem}`, tone: "danger" }, ANY_DOC);
      return false;
    }
    opens.current.invalidate();
    try {
      await api.saveGraph(name, graph);
      await after?.();
      await loadList();
      await open(name);
      return true;
    } catch (e) {
      setStatus({ text: `${verb}: ${errorText(e)}`, tone: "danger" }, ANY_DOC);
      void loadList();
      return false;
    }
  };

  const play = async (mode: "once" | "continuous") => {
    const { id, doc: d } = stRef.current;
    try {
      setRun(await api.editorRun(docGraph(d), mode));
      setStatus({ text: mode === "once" ? "Running once…" : "Running continuously · nothing is stored", tone: "muted" }, id);
    } catch (e) {
      if (e instanceof ApiError && e.issues.length) setIssues(e.issues, id);
      setStatus({ text: `Run: ${errorText(e)}`, tone: "danger" }, id);
    }
  };
  const stopRun = async () => {
    try { setRun(await api.editorStop()); } catch (e) { setStatus({ text: `Stop: ${errorText(e)}`, tone: "danger" }); }
  };
  const running = Boolean(run?.running);
  useEffect(() => { // a run that is still going (another tab, a reload)
    api.editorStatus().then((r) => { if (r.running) setRun(r); }, () => {});
  }, []);
  useEffect(() => {
    if (!running) return;
    const t = setInterval(() => { api.editorStatus().then(setRun, () => {}); }, 500);
    return () => clearInterval(t);
  }, [running]);
  const runError = run?.error ?? null;
  useEffect(() => {
    if (runError) setStatus({ text: `Run stopped: ${runError}`, tone: "danger" });
    else if (run && !run.running && run.seq) setStatus({ text: `Run finished · ${run.seq} tick${run.seq > 1 ? "s" : ""} · nothing stored`, tone: "ok" });
  }, [runError, run?.running]);
  // Another document: its node ids are not the run's.
  const docId = st.id;
  useEffect(() => {
    setPinned(null);
    setRun((r) => { if (r?.running) void api.editorStop(); return null; });
  }, [docId]);

  const createGraph = async (name: string) => {
    if (!guardDiscard()) return false;
    return saveAndOpen(name, { schema_version: 1, name, nodes: [], edges: [] }, "Create");
  };

  /** Save the canvas as shown (unsaved edits included) under a new name; the original keeps its saved version. */
  const duplicateGraph = async (name: string) => {
    const { name: from, doc: d } = stRef.current;
    if (from === null) return false;
    const g = docGraph(d);
    const ok = await saveAndOpen(name, { ...g, name: g.name === from ? name : g.name }, "Duplicate");
    if (ok) setStatus({ text: `Copied ${from} to ${name}`, tone: "ok" }, ANY_DOC);
    return ok;
  };

  /** Rename = save the saved version under the new name, then delete the old one. */
  const renameGraph = async (name: string) => {
    const { name: from } = stRef.current;
    if (from === null || dirty) return false;
    try {
      const g = await api.graph(from);
      const ok = await saveAndOpen(name, { ...g, name: g.name === from ? name : g.name }, "Rename", () => api.deleteGraph(from));
      if (ok) setStatus({ text: `Renamed ${from} to ${name}`, tone: "ok" }, ANY_DOC);
      return ok;
    } catch (e) {
      setStatus({ text: `Rename: ${errorText(e)}`, tone: "danger" }, ANY_DOC);
      return false;
    }
  };

  const removeGraph = async () => {
    const { id, name } = stRef.current;
    if (name === null) return;
    const opensBefore = opens.current.latest;
    try {
      await api.deleteGraph(name);
      const list = await loadList();
      // Another graph is open, or the user started opening one: leave it alone.
      if (stRef.current.id !== id || opens.current.latest !== opensBefore) return;
      opens.current.invalidate();
      dispatch({ type: "close" });
      setStatus({ text: `Deleted ${name}`, tone: "muted" }, ANY_DOC);
      if (list[0]) void open(list[0].name);
    } catch (e) {
      setStatus({ text: `Delete ${name}: ${errorText(e)}`, tone: "danger" }, ANY_DOC);
    }
  };

  /** A drafted graph opens under a new name, unsaved: nothing reaches the library until Save. */
  const openDraft = (name: string, g: Graph) => {
    if (!guardDiscard()) return;
    opens.current.invalidate();
    const flow = graphToFlow(g);
    dispatch({ type: "load", name, doc: { title: g.name, nodes: flow.nodes, edges: flow.edges, ui: g.ui }, unsaved: true });
    setDrafting(false);
    setStatus({ text: `Draft opened as ${name} · review, then Save`, tone: "warn" }, ANY_DOC);
    requestAnimationFrame(() => rf.fitView({ padding: 0.2 }));
  };

  const addMonitor = (name: string, r: PackAdded) => {
    const added = new Set(r.added);
    const flow = graphToFlow(r.graph);
    change((d) => ({ ...d, nodes: flow.nodes.map((n) => ({ ...n, selected: added.has(n.id) })), edges: flow.edges }));
    setAddingMonitor(false);
    setStatus({ text: `Added ${name}: ${r.added.length} nodes${r.reused.length ? `, reused ${r.reused.join(", ")}` : ""}${r.changed.length ? `, changed ${r.changed.join(", ")}` : ""} · check its zones and settings`, tone: "ok" });
    requestAnimationFrame(() => rf.fitView({ padding: 0.2 }));
  };

  const doUndo = useCallback(() => dispatch({ type: "undo" }), []);
  const doRedo = useCallback(() => dispatch({ type: "redo" }), []);

  const deleteSelected = useCallback(() => {
    change((d) => {
      const gone = new Set(d.nodes.filter((n) => n.selected).map((n) => n.id));
      const edges = d.edges.filter((e) => !e.selected && !gone.has(e.source) && !gone.has(e.target));
      if (!gone.size && edges.length === d.edges.length) return d;
      return { ...d, nodes: d.nodes.filter((n) => !gone.has(n.id)), edges };
    });
  }, [change]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e)) return;
      const mod = e.ctrlKey || e.metaKey;
      const k = e.key.toLowerCase();
      if (mod && k === "z" && !e.shiftKey) { e.preventDefault(); doUndo(); }
      else if (mod && (k === "y" || (k === "z" && e.shiftKey))) { e.preventDefault(); doRedo(); }
      else if (mod && k === "s") { e.preventDefault(); void save(); }
      else if (e.key === "Delete") { e.preventDefault(); deleteSelected(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [doUndo, doRedo, save, deleteSelected]);

  // ---- canvas handlers (selection and live drag are view changes, not undo steps)
  const onNodesChange = useCallback((changes: NodeChange<VNode>[]) => {
    const kept = changes.filter((c) => c.type !== "remove");
    dispatch({ type: "view", update: (d) => ({ ...d, nodes: applyNodeChanges(kept, d.nodes) }) });
  }, []);
  const onEdgesChange = useCallback((changes: EdgeChange[]) => {
    const kept = changes.filter((c) => c.type !== "remove");
    dispatch({ type: "view", update: (d) => ({ ...d, edges: applyEdgeChanges(kept, d.edges) }) });
  }, []);

  const typeOf = useCallback((id: string) => byType.get(stRef.current.doc.nodes.find((n) => n.id === id)?.data.type ?? ""), [byType]);
  const isValidConnection: IsValidConnection = useCallback(
    (c) => wireProblem({ source: c.source, sourceHandle: c.sourceHandle ?? null, target: c.target, targetHandle: c.targetHandle ?? null }, typeOf, stRef.current.doc.edges) === null,
    [typeOf],
  );
  const onConnect = useCallback((c: Connection) => {
    const problem = wireProblem(c, typeOf, stRef.current.doc.edges);
    if (problem) return setStatus({ text: problem, tone: "danger" });
    change((d) => (wireProblem(c, typeOf, d.edges) ? d : { ...d, edges: addEdge({ ...c, id: edgeId(c) }, d.edges) }));
  }, [change, typeOf, setStatus]);

  const addNode = useCallback((type: string, position?: { x: number; y: number }) => {
    if (stRef.current.name === null) return setStatus({ text: "Create or open a graph first", tone: "warn" }, ANY_DOC);
    let pos = position;
    if (!pos) {
      const box = wrapper.current?.getBoundingClientRect();
      const center = box ? { x: box.left + box.width / 2, y: box.top + box.height / 2 } : { x: 0, y: 0 };
      const p = rf.screenToFlowPosition(center);
      const k = stRef.current.doc.nodes.length % 5;
      pos = { x: p.x - 100 + k * 16, y: p.y - 40 + k * 16 };
    }
    const at = pos;
    change((d) => {
      const id = uniqueNodeId(type, d.nodes.map((n) => n.id));
      const node: VNode = { id, type: "vnode", position: at, data: { type, params: {}, issues: [] }, selected: true };
      return { ...d, nodes: [...d.nodes.map((n) => (n.selected ? { ...n, selected: false } : n)), node] };
    });
  }, [change, rf, setStatus]);

  const onDrop = (e: DragEvent) => {
    const type = e.dataTransfer.getData(DRAG_MIME);
    if (!type) return;
    e.preventDefault();
    const p = rf.screenToFlowPosition({ x: e.clientX, y: e.clientY });
    addNode(type, { x: p.x - 100, y: p.y - 20 });
  };

  // ---- inspector
  const selectedNodes = doc.nodes.filter((n) => n.selected);
  const selected = selectedNodes.length === 1 ? selectedNodes[0] : undefined;
  const setParam = (key: string, value: unknown) => {
    if (!selected) return;
    const target = selected.id;
    change((d) => ({
      ...d,
      nodes: d.nodes.map((n) => {
        if (n.id !== target) return n;
        const params = { ...n.data.params };
        if (value === undefined) delete params[key];
        else params[key] = value;
        return { ...n, data: { ...n.data, params } };
      }),
    }));
  };
  const setParams = (values: Record<string, unknown>) => {
    if (!selected) return;
    const target = selected.id;
    change((d) => ({
      ...d,
      nodes: d.nodes.map((n) => (n.id !== target ? n : { ...n, data: { ...n.data, params: { ...n.data.params, ...values } } })),
    }));
  };
  const renameNode = (newId: string): string | null => {
    if (!selected || newId === selected.id) return null;
    const old = selected.id;
    change((d) => (d.nodes.some((n) => n.id === newId) ? d : {
      ...d,
      nodes: d.nodes.map((n) => (n.id === old ? { ...n, id: newId } : n)),
      edges: d.edges.map((e) => {
        const ne = { ...e, source: e.source === old ? newId : e.source, target: e.target === old ? newId : e.target };
        return { ...ne, id: edgeId(ne) };
      }),
    }));
    return null;
  };

  const { nodes: shownNodes, graphIssues } = useMemo(() => applyIssues(doc.nodes, issues), [doc.nodes, issues]);
  const shownEdges = useEdgeColors(doc.edges, doc.nodes, byType);
  const statusShown = graphIssues.length && status.tone === "ok" ? { text: issuesText(graphIssues), tone: "danger" as Tone } : status;

  return (
    <>
      <Toolbar tall>
        <GraphPicker graphs={graphs} current={current} dirty={dirty}
          onOpen={(n) => {
            if (n === current) opens.current.invalidate(); // cancels a pending switch away
            else if (guardDiscard()) void open(n);
          }}
          onCreate={createGraph} onDuplicate={duplicateGraph} onRename={renameGraph} onDelete={removeGraph} />
        <div className="inline-flex overflow-hidden rounded-lg border border-line">
          <button type="button" className="h-[34px] px-4 text-[15px] hover:bg-raised disabled:opacity-45" disabled={!st.history.past.length} onClick={doUndo} title="Undo (Ctrl+Z)">Undo</button>
          <button type="button" className="h-[34px] border-l border-line px-4 text-[15px] hover:bg-raised disabled:opacity-45" disabled={!st.history.future.length} onClick={doRedo} title="Redo (Ctrl+Y)">Redo</button>
        </div>
        <Button large disabled={current === null} onClick={() => void validate(graphJson)} title="Check wiring, params and cycles">Validate</Button>
        <Button large onClick={() => setDrafting(true)} title="Draft a graph from a written goal with an LLM; it opens unsaved for review">Draft</Button>
        <Button large disabled={current === null} onClick={() => setAddingMonitor(true)} title="Add a ready monitor (restricted zone, count, check, procedure …) to this graph">Add monitor</Button>
        <Button large disabled={current === null || busy || !dirty} onClick={() => void save()} title="Save draft (Ctrl+S); invalid graphs are allowed">Save</Button>
        <div className="inline-flex overflow-hidden rounded-lg border border-line" role="group" aria-label="Test run">
          <button type="button" className="h-[34px] px-3 text-[15px] hover:bg-raised disabled:opacity-45" disabled={current === null || running}
            onClick={() => void play("once")} title="Run the canvas once on its inputs; nothing is stored" data-testid="run-once">▶ Once</button>
          <button type="button" aria-pressed={running && run?.mode === "continuous"} disabled={current === null}
            className={`h-[34px] border-l border-line px-3 text-[15px] disabled:opacity-45 ${running && run?.mode === "continuous" ? "bg-accent text-accent-fg" : "hover:bg-raised"}`}
            onClick={() => void (running && run?.mode === "continuous" ? stopRun() : play("continuous"))}
            title="Keep running the canvas on its inputs (Video / image nodes, or Live's cameras); nothing is stored" data-testid="run-continuous">↻ Continuous</button>
          <button type="button" className="h-[34px] w-10 border-l border-line text-[15px] hover:bg-raised disabled:opacity-45" disabled={!running}
            onClick={() => void stopRun()} title="Stop the test run" aria-label="Stop the test run" data-testid="run-stop">■</button>
        </div>
        <div className="flex-1" />
        <input className="field w-28" style={{ height: 36 }} placeholder="Note" value={note} onChange={(e) => setNote(e.target.value)} title="Deployment note" aria-label="Deployment note" />
        {/* Deployed: nothing to send, so the button rests greyed with a check (the edge stays green). */}
        <span title={deployState.tip} className="inline-flex rounded-lg" data-testid="deploy-edge"
          style={deployState.color ? { boxShadow: `0 0 0 2px var(--panel), 0 0 0 4px ${deployState.color}` } : undefined}>
          <Button large variant={deployState.kind === "deployed" ? "default" : "primary"} className="w-32"
            disabled={current === null || busy || deployState.kind === "deployed"} onClick={() => void deploy()}
            data-testid="deploy-button" data-state={deployState.kind}>
            {busy ? "Deploying…" : deployState.kind === "deployed" ? "✓ Deployed" : "Deploy"}
          </Button>
        </span>
      </Toolbar>
      <div className="grid min-h-0 flex-1 grid-cols-[240px_minmax(0,1fr)_300px]">
        <aside className="flex min-h-0 flex-col border-r border-line bg-panel" data-testid="editor-left">
          {catalog ? <Palette catalog={catalog} onAdd={(t) => addNode(t)} /> : <div className="p-3 text-muted">{catalogError ?? "Loading nodes…"}</div>}
        </aside>
        <RunContext.Provider value={runView}>
        <div className="flex min-h-0 min-w-0 flex-col">
        <div ref={wrapper} className="relative min-h-0 min-w-0 flex-1" data-testid="canvas" onDragOver={(e) => { e.preventDefault(); e.dataTransfer.dropEffect = "move"; }} onDrop={onDrop}>
          <ReactFlow
            nodes={shownNodes}
            edges={shownEdges}
            nodeTypes={nodeTypes}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            isValidConnection={isValidConnection}
            onNodeDragStart={() => { dragStart.current = stRef.current.doc; }}
            onNodeDragStop={() => {
              const before = dragStart.current;
              dragStart.current = null;
              if (before) dispatch({ type: "checkpoint", before });
            }}
            deleteKeyCode={null}
            fitView
            proOptions={{ hideAttribution: true }}
          >
            <Background variant={BackgroundVariant.Dots} gap={16} color="var(--canvas-dot)" />
            <Controls showInteractive={false} />
          </ReactFlow>
          {current === null && graphs !== null && (
            <div className="pointer-events-none absolute inset-0"><Empty>{graphs.length ? "Select a graph" : "No graphs"}</Empty></div>
          )}
        </div>
        <Viewer titleOf={(nid) => byType.get(doc.nodes.find((n) => n.id === nid)?.data.type ?? "")?.title ?? nid} />
        </div>
        </RunContext.Provider>
        <aside className="flex min-h-0 flex-col border-l border-line bg-panel" data-testid="inspector">
          <SectionTitle>Inspector</SectionTitle>
          {selected ? (
            <Inspector
              key={selected.id}
              nodeId={selected.id}
              nodeType={selected.data.type}
              spec={byType.get(selected.data.type)}
              params={selected.data.params}
              readOnly={false}
              onParam={setParam}
              onParams={setParams}
              camera={cameraOf({ nodes: doc.nodes.map((n) => ({ id: n.id, type: n.data.type, params: n.data.params })), edges: doc.edges }, selected.id)}
              onRename={renameNode}
              note={typeof selected.data.ui?.assist_note === "string" ? selected.data.ui.assist_note : undefined}
              takenIds={new Set(doc.nodes.filter((n) => n.id !== selected.id).map((n) => n.id))}
            />
          ) : current !== null ? (
            <div className="px-3 py-1">
              <label htmlFor="graph-title" className="flex h-5 items-center text-xs text-muted" title="Display name stored in the graph">Title</label>
              <input id="graph-title" key={`${st.id}:${doc.title}`} className="field w-full" defaultValue={doc.title}
                onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
                onBlur={(e) => { const v = e.target.value; if (v !== stRef.current.doc.title) change((d) => ({ ...d, title: v })); }} />
              <div className="pt-2 text-xs text-muted">{doc.nodes.length} nodes · {doc.edges.length} wires{selectedNodes.length > 1 ? ` · ${selectedNodes.length} selected` : ""}</div>
            </div>
          ) : null}
        </aside>
      </div>
      <StatusLine text={statusShown.text || (dirty ? "Unsaved" : "")} tone={statusShown.tone} />
      {addingMonitor && <AddMonitorDialog graph={docGraph(doc)} onClose={() => setAddingMonitor(false)} onAdded={addMonitor} />}
      {drafting && <DraftDialog takenNames={new Set(graphs?.map((g) => g.name) ?? [])} onOpen={openDraft} onClose={() => setDrafting(false)} />}
    </>
  );
}

export function EditorPage() {
  return (
    <ReactFlowProvider>
      <Editor />
    </ReactFlowProvider>
  );
}


type DeployState = { kind: "none" | "checking" | "pending" | "deployed" | "failed"; color: string | null; tip: string };

/** The Deploy button's edge: amber while unsaved or not what the station runs, green when the
 * saved canvas is the active deployment, red after a failed deploy of this exact canvas. */
export function deployStateOf({ hasGraph, dirty, hash, active, failed }: {
  hasGraph: boolean; dirty: boolean; hash: string | null; active: DeploymentSummary | null; failed: string | null;
}): DeployState {
  if (!hasGraph) return { kind: "none", color: null, tip: "Open a graph to deploy it" };
  if (failed) return { kind: "failed", color: "var(--danger)", tip: `Deploy failed: ${failed}` };
  if (dirty) return { kind: "pending", color: "var(--warn)", tip: "Unsaved changes: save, then deploy" };
  if (hash === null) return { kind: "checking", color: null, tip: "Deploy this canvas to the station" };
  if (active?.graph_hash === hash) return { kind: "deployed", color: "var(--ok)", tip: `Deployed: revision ${active.revision} runs this graph` };
  return { kind: "pending", color: "var(--warn)", tip: active ? `Not deployed: the station runs revision ${active.revision} (another graph or version)` : "Not deployed: nothing runs yet" };
}
