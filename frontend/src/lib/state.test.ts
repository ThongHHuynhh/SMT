import { describe, expect, it } from "vitest";
import { backoffMs, Latest } from "./async";
import { setDirty, unsavedWork } from "./dirty";
import { docJson, editorReducer, initialEditor, type Doc, type EditorState } from "./editorDoc";
import { checkValue, isMultiple, optionLabel, rangeText, schemaToFields } from "./schemaForm";
import { labelsDirty, labelsKey, parseSeconds } from "./segments";

const node = (id: string, x = 0, extra: Record<string, unknown> = {}) => ({
  id, type: "vnode" as const, position: { x, y: 0 }, data: { type: "t", params: {}, issues: [] }, ...extra,
});
const docA: Doc = { title: "A", nodes: [node("a")], edges: [] };
const docB: Doc = { title: "B", nodes: [node("b")], edges: [] };

/** Apply each action twice from the same state, as StrictMode does, and keep the second. */
function run(s: EditorState, ...actions: Parameters<typeof editorReducer>[1][]): EditorState {
  for (const a of actions) {
    const first = editorReducer(s, a);
    const second = editorReducer(s, a);
    expect(second).toEqual(first);
    s = second;
  }
  return s;
}

describe("editorReducer", () => {
  const loaded = run(initialEditor, { type: "load", name: "a", doc: docA });
  const rename = (t: string) => ({ type: "edit" as const, update: (d: Doc) => ({ ...d, title: t }) });

  it("loads with a new id, empty history and saved snapshot", () => {
    expect(loaded.id).toBe(1);
    expect(loaded.saved).toBe(docJson(docA));
    expect(loaded.history.past).toHaveLength(0);
  });
  it("opens a draft unsaved, so the graph is dirty until saved", () => {
    const s = run(loaded, { type: "load", name: "draft-1", doc: docB, unsaved: true });
    expect(s.name).toBe("draft-1");
    expect(s.saved).toBe("");
    expect(docJson(s.doc)).not.toBe(s.saved);
    const saved = run(s, { type: "saved", id: s.id, json: docJson(s.doc) });
    expect(saved.saved).toBe(docJson(docB));
  });
  it("records edits and undoes/redoes them, deterministic under double invocation", () => {
    const s = run(loaded, rename("x"), rename("y"));
    expect(s.history.past.map((d) => d.title)).toEqual(["A", "x"]);
    const u = run(s, { type: "undo" });
    expect(u.doc.title).toBe("x");
    const uu = run(u, { type: "undo" }, { type: "undo" });
    expect(uu.doc.title).toBe("A");
    const r = run(uu, { type: "redo" }, { type: "redo" });
    expect(r.doc.title).toBe("y");
    expect(r.history.future).toHaveLength(0);
  });
  it("does not record view changes or no-op edits", () => {
    const s = run(loaded, { type: "view", update: (d) => ({ ...d, nodes: d.nodes.map((n) => ({ ...n, selected: true })) }) }, { type: "edit", update: (d) => d });
    expect(s.history.past).toHaveLength(0);
    expect(s.doc.nodes[0]!.selected).toBe(true);
  });
  it("records a drag checkpoint only when something moved", () => {
    const before = loaded.doc;
    const same = run(loaded, { type: "checkpoint", before });
    expect(same.history.past).toHaveLength(0);
    const moved = run(loaded, { type: "view", update: (d) => ({ ...d, nodes: [node("a", 50)] }) }, { type: "checkpoint", before });
    expect(moved.history.past).toHaveLength(1);
    expect(run(moved, { type: "undo" }).doc.nodes[0]!.position.x).toBe(0);
  });
  it("ignores a save result for a document no longer shown, keeps newer edits", () => {
    const sentJson = docJson(loaded.doc);
    const edited = run(loaded, rename("newer"));
    const saved = run(edited, { type: "saved", id: loaded.id, json: sentJson });
    expect(saved.doc.title).toBe("newer"); // edits kept
    expect(saved.saved).toBe(sentJson); // still dirty vs current
    const other = run(edited, { type: "load", name: "b", doc: docB });
    expect(run(other, { type: "saved", id: loaded.id, json: "stale" }).saved).toBe(docJson(docB));
  });
  it("close bumps the id", () => {
    const c = run(loaded, { type: "close" });
    expect(c.id).toBe(2);
    expect(c.name).toBeNull();
  });
});

describe("request guards", () => {
  it("only the latest token is current; invalidate drops all", () => {
    const g = new Latest();
    const a = g.next();
    const b = g.next();
    expect(g.isCurrent(a)).toBe(false);
    expect(g.isCurrent(b)).toBe(true);
    g.invalidate();
    expect(g.isCurrent(b)).toBe(false);
  });
  it("backs off exponentially with a cap", () => {
    expect([0, 1, 2, 3, 4, 5, 9].map((n) => backoffMs(n))).toEqual([1000, 1000, 2000, 4000, 8000, 10000, 10000]);
  });
  it("tracks unsaved work by key", () => {
    expect(unsavedWork()).toBeNull();
    setDirty("graph", "graph");
    setDirty("labels", "labels");
    expect(unsavedWork()).toBe("graph, labels");
    setDirty("graph", null);
    setDirty("labels", null);
    expect(unsavedWork()).toBeNull();
  });
});

describe("multipleOf", () => {
  it("validates with float tolerance", () => {
    expect(isMultiple(0.3, 0.1)).toBe(true);
    expect(isMultiple(96, 4)).toBe(true);
    expect(isMultiple(33, 4)).toBe(false);
    expect(isMultiple(1e9, 0.5)).toBe(true);
    expect(isMultiple(1000000000.25, 1)).toBe(false);
    expect(isMultiple(0.7, 0.1)).toBe(true);
  });
  it("is kept in the form field and checked", () => {
    const [size] = schemaToFields({ properties: { size: { type: "integer", default: 96, minimum: 32, maximum: 256, multipleOf: 4 } } });
    expect(size!.multipleOf).toBe(4);
    expect(checkValue(size!, 33)).toBe("Multiple of 4");
    expect(checkValue(size!, 96)).toBeNull();
    expect(rangeText(size!)).toBe("32 ≤ x ≤ 256, multiple of 4");
  });
});

describe("model choices", () => {
  it("shows a model's name and keeps its id as the value", () => {
    const [model] = schemaToFields({ properties: { model: {
      type: "string", default: "rtmw-balanced", enum: ["rtmw-balanced", "mediapipe-full"],
      "x-option-labels": { "rtmw-balanced": "RTMW balanced", "mediapipe-full": "MediaPipe (needs --extra pose)" },
    } } });
    expect(model!.kind).toBe("enum");
    expect(optionLabel(model!, "mediapipe-full")).toBe("MediaPipe (needs --extra pose)");
    expect(checkValue(model!, "rtmw-balanced")).toBeNull();
    expect(checkValue(model!, "yolo")).toBe("Not an option");
  });
  it("falls back to the value without labels", () => {
    const [mode] = schemaToFields({ properties: { mode: { type: "string", enum: ["a"] } } });
    expect(optionLabel(mode!, "a")).toBe("a");
  });
});

describe("label snapshots", () => {
  const a = { step_id: "a", start_s: 0, end_s: 1 };
  const b = { step_id: "b", start_s: 2, end_s: 3 };
  it("ignores segment order and tracks procedure and role", () => {
    expect(labelsKey("p", "demo", [b, a])).toBe(labelsKey("p", "demo", [a, b]));
    expect(labelsKey("p", "test", [a])).not.toBe(labelsKey("p", "demo", [a]));
  });
  it("is dirty only with segments when nothing is saved", () => {
    expect(labelsDirty("x", null, 0)).toBe(false);
    expect(labelsDirty("x", null, 1)).toBe(true);
    expect(labelsDirty("x", "x", 3)).toBe(false);
    expect(labelsDirty("x", "y", 0)).toBe(true);
  });
  it("parses typed seconds", () => {
    expect(parseSeconds(" 1.25 ")).toBe(1.25);
    expect(parseSeconds("")).toBeNull();
    expect(parseSeconds("-1")).toBeNull();
    expect(parseSeconds("abc")).toBeNull();
  });
});
