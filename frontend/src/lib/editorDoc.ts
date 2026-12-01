// Editor document + undo/redo as one pure reducer (safe under StrictMode double invocation).
import type { Edge } from "@xyflow/react";
import { flowToGraph, type VNode } from "./graphFlow";
import { emptyHistory, record, redo, undo, type History } from "./history";

export type Doc = { title: string; nodes: VNode[]; edges: Edge[]; ui?: Record<string, unknown> };

export type EditorState = {
  /** Bumps whenever a different document is shown; async results carry it to detect staleness. */
  id: number;
  name: string | null;
  doc: Doc;
  history: History<Doc>;
  /** Graph JSON last saved (or loaded); dirty = current JSON differs. */
  saved: string;
};

export type EditorAction =
  | { type: "load"; name: string; doc: Doc; unsaved?: boolean } // unsaved: opens dirty (a draft not yet in the library)
  | { type: "close" }
  | { type: "edit"; update: (d: Doc) => Doc } // undoable
  | { type: "view"; update: (d: Doc) => Doc } // selection, live drag: not undoable
  | { type: "checkpoint"; before: Doc } // record a finished drag
  | { type: "undo" }
  | { type: "redo" }
  | { type: "saved"; id: number; json: string };

export const EMPTY_DOC: Doc = { title: "", nodes: [], edges: [] };

export const docGraph = (d: Doc) => flowToGraph(d.title, d.nodes, d.edges, d.ui);
export const docJson = (d: Doc) => JSON.stringify(docGraph(d));

/** Selection is view state, not part of the document. */
export const plain = (d: Doc): Doc => ({
  ...d,
  nodes: d.nodes.map((n) => (n.selected ? { ...n, selected: false } : n)),
  edges: d.edges.map((e) => (e.selected ? { ...e, selected: false } : e)),
});

export const initialEditor: EditorState = { id: 0, name: null, doc: EMPTY_DOC, history: emptyHistory(), saved: "" };

export function editorReducer(s: EditorState, a: EditorAction): EditorState {
  switch (a.type) {
    case "load":
      return { id: s.id + 1, name: a.name, doc: a.doc, history: emptyHistory(), saved: a.unsaved ? "" : docJson(a.doc) };
    case "close":
      return { ...initialEditor, id: s.id + 1 };
    case "edit": {
      const next = a.update(s.doc);
      if (next === s.doc) return s;
      return { ...s, doc: next, history: record(s.history, plain(s.doc)) };
    }
    case "view": {
      const next = a.update(s.doc);
      return next === s.doc ? s : { ...s, doc: next };
    }
    case "checkpoint":
      return docJson(a.before) === docJson(s.doc) ? s : { ...s, history: record(s.history, plain(a.before)) };
    case "undo": {
      const r = undo(s.history, plain(s.doc));
      return r ? { ...s, doc: r.value, history: r.history } : s;
    }
    case "redo": {
      const r = redo(s.history, plain(s.doc));
      return r ? { ...s, doc: r.value, history: r.history } : s;
    }
    case "saved":
      return a.id === s.id ? { ...s, saved: a.json } : s;
  }
}
