import { describe, expect, it } from "vitest";
import type { JSONSchema, NodeType, Tick } from "../api";
import { applyIssues, flowToGraph, graphToFlow, uniqueNodeId, wireProblem } from "./graphFlow";
import { emptyHistory, record, redo, undo } from "./history";
import { portsCompatible } from "./ports";
import { checkValue, parseNumberInput, rangeText, schemaToFields } from "./schemaForm";
import { findOverlaps, moveEdge, segmentProblems } from "./segments";
import { IDLE_COLOR, labelColor, lanesFromTicks, snapToFrame, timeToX, UNKNOWN_COLOR, xToTime } from "./timeline";

// Real schemas as Pydantic emits them for WindowParams and ChangeParams (backend/app/nodes).
const windowSchema: JSONSchema = {
  properties: {
    camera_id: { default: "cam0", description: "Camera whose buffer to read.", title: "Camera Id", type: "string" },
    seconds: { default: 2.0, description: "Window length.", exclusiveMinimum: 0, maximum: 30, title: "Seconds", type: "number" },
    sample_fps: {
      anyOf: [{ exclusiveMinimum: 0, maximum: 120, type: "number" }, { type: "null" }],
      default: 8.0,
      description: "Thin frames to this rate. Empty keeps all.",
      title: "Sample Fps",
    },
    max_side: { default: 160, minimum: 16, maximum: 1920, title: "Max Side", type: "integer" },
  },
  title: "WindowParams",
  type: "object",
};
const changeSchema: JSONSchema = {
  $defs: { EventCategory: { enum: ["motion_started", "motion_stopped"], title: "EventCategory", type: "string" } },
  properties: {
    on_rise: { anyOf: [{ $ref: "#/$defs/EventCategory" }, { type: "null" }], default: "motion_started", description: "Event when the signal turns true." },
    flag: { type: "boolean", default: false },
    must: { type: "string" },
  },
  required: ["must"],
  type: "object",
};

describe("schemaToFields", () => {
  it("maps numbers, integers, strings with ranges and defaults", () => {
    const [cam, sec, fps, side] = schemaToFields(windowSchema);
    expect(cam).toMatchObject({ key: "camera_id", kind: "string", default: "cam0", nullable: false, label: "Camera Id" });
    expect(sec).toMatchObject({ kind: "number", exclusiveMinimum: 0, maximum: 30, default: 2 });
    expect(fps).toMatchObject({ kind: "number", nullable: true, exclusiveMinimum: 0, maximum: 120, default: 8 });
    expect(side).toMatchObject({ kind: "integer", minimum: 16, maximum: 1920 });
    expect(rangeText(sec!)).toBe("0 < x ≤ 30");
  });
  it("resolves $ref enums inside nullable anyOf", () => {
    const [rise, flag, must] = schemaToFields(changeSchema);
    expect(rise).toMatchObject({ kind: "enum", nullable: true, options: ["motion_started", "motion_stopped"], description: "Event when the signal turns true." });
    expect(flag).toMatchObject({ kind: "boolean", default: false });
    expect(must).toMatchObject({ kind: "string", required: true, hasDefault: false });
  });
  it("checks values", () => {
    const [, sec, fps, side] = schemaToFields(windowSchema);
    expect(checkValue(sec!, 0)).toBe("> 0");
    expect(checkValue(sec!, 31)).toBe("≤ 30");
    expect(checkValue(sec!, 2.5)).toBeNull();
    expect(checkValue(sec!, null)).toBe("Required");
    expect(checkValue(fps!, null)).toBeNull();
    expect(checkValue(side!, 20.5)).toBe("Whole number");
    expect(checkValue(side!, 10)).toBe("≥ 16");
    const [rise, , must] = schemaToFields(changeSchema);
    expect(checkValue(rise!, "nope")).toBe("Not an option");
    expect(checkValue(must!, undefined)).toBe("Required");
  });
  it("parses number inputs", () => {
    const [, sec, fps] = schemaToFields(windowSchema);
    expect(parseNumberInput(sec!, "")).toBeUndefined();
    expect(parseNumberInput(fps!, " ")).toBeNull();
    expect(parseNumberInput(sec!, "1.5")).toBe(1.5);
    expect(parseNumberInput(sec!, "abc")).toBe("abc");
  });
});

describe("ports", () => {
  it("matches backend ports_compatible", () => {
    expect(portsCompatible("clip", "clip")).toBe(true);
    expect(portsCompatible("clip", "signal")).toBe(false);
    expect(portsCompatible("any", "signal")).toBe(true);
    expect(portsCompatible("events", "any")).toBe(true);
  });
  const nt = (inputs: [string, string][], outputs: [string, string][]): NodeType => ({
    type: "t", stage: "logic", title: "t", description: "", params_schema: {}, side_effect: "none", stateful: false, deprecated: false,
    inputs: inputs.map(([name, type]) => ({ name, type, required: true, description: "" })),
    outputs: outputs.map(([name, type]) => ({ name, type, required: true, description: "" })),
  });
  const types: Record<string, NodeType> = { a: nt([], [["clip", "clip"]]), b: nt([["clip", "clip"], ["sig", "signal"], ["x", "any"]], []) };
  const of = (id: string) => types[id];
  it("refuses wrong types, self loops and second wires", () => {
    expect(wireProblem({ source: "a", sourceHandle: "clip", target: "b", targetHandle: "clip" }, of, [])).toBeNull();
    expect(wireProblem({ source: "a", sourceHandle: "clip", target: "b", targetHandle: "x" }, of, [])).toBeNull();
    expect(wireProblem({ source: "a", sourceHandle: "clip", target: "b", targetHandle: "sig" }, of, [])).toBe("clip cannot feed signal");
    expect(wireProblem({ source: "a", sourceHandle: "clip", target: "b", targetHandle: "clip" }, of, [{ target: "b", targetHandle: "clip" }])).toBe("Input already wired");
    expect(wireProblem({ source: "a", sourceHandle: "clip", target: "a", targetHandle: "clip" }, of, [])).toBe("A node cannot feed itself");
  });
});

describe("graph flow", () => {
  const graph = {
    schema_version: 1 as const, name: "G", ui: { zoom: 1 },
    nodes: [{ id: "w", type: "input.window", params: { seconds: 1 }, position: { x: 0, y: 0 } }, { id: "m", type: "inference.motion", params: {}, position: { x: 240.4, y: 0 } }],
    edges: [{ source: "w", source_port: "clip", target: "m", target_port: "clip" }],
  };
  it("round-trips", () => {
    const { nodes, edges } = graphToFlow(graph);
    const back = flowToGraph("G", nodes, edges, graph.ui);
    expect(back.edges).toEqual(graph.edges);
    expect(back.nodes[1]!.position).toEqual({ x: 240, y: 0 });
    expect(back.nodes[0]!.params).toEqual({ seconds: 1 });
    expect(back.ui).toEqual({ zoom: 1 });
  });
  it("makes unique ids", () => {
    expect(uniqueNodeId("inference.motion", [])).toBe("motion");
    expect(uniqueNodeId("inference.motion", ["motion", "motion_2"])).toBe("motion_3");
  });
  it("splits node and graph issues", () => {
    const { nodes } = graphToFlow(graph);
    const r = applyIssues(nodes, [
      { severity: "error", message: "bad", node_id: "m" },
      { severity: "error", message: "cycle", node_id: null },
      { severity: "warning", message: "gone", node_id: "zzz" },
    ]);
    expect(r.nodes[1]!.data.issues).toHaveLength(1);
    expect(r.nodes[0]!.data.issues).toHaveLength(0);
    expect(r.graphIssues.map((i) => i.message)).toEqual(["cycle", "gone"]);
  });
});

describe("history", () => {
  it("undoes and redoes", () => {
    let h = emptyHistory<number>();
    h = record(h, 1);
    h = record(h, 2);
    const u = undo(h, 3)!;
    expect(u.value).toBe(2);
    const r = redo(u.history, 2)!;
    expect(r.value).toBe(3);
    expect(undo(emptyHistory<number>(), 0)).toBeNull();
    expect(record(u.history, 9).future).toEqual([]);
  });
});

describe("timeline mapping", () => {
  it("maps time and pixels both ways and clamps", () => {
    expect(timeToX(5, 10, 200)).toBe(100);
    expect(timeToX(-1, 10, 200)).toBe(0);
    expect(timeToX(20, 10, 200)).toBe(200);
    expect(xToTime(50, 10, 200)).toBe(2.5);
    expect(xToTime(500, 10, 200)).toBe(10);
    expect(timeToX(1, 0, 200)).toBe(0);
    expect(xToTime(timeToX(3.3, 10, 640), 10, 640)).toBeCloseTo(3.3);
  });
  it("snaps to frames", () => {
    expect(snapToFrame(1.01, 30)).toBeCloseTo(1.0);
    expect(snapToFrame(1.02, 30)).toBeCloseTo(31 / 30);
  });
  it("builds lanes from ticks", () => {
    const ticks: Tick[] = [
      { ts: 0, nodes: {}, outputs: { motion: { motion: { value: false, score: 1 } }, change: { events: [] }, m: { a: { label: "s1", unknown: false, top: [] } } } },
      { ts: 0.5, nodes: {}, outputs: { motion: { motion: { value: true, score: 9 } }, change: { events: [{ category: "motion_started", ts: 0.5, score: 9 }] }, m: { a: { label: "s1", unknown: false, top: [] } } } },
      { ts: 1, nodes: {}, outputs: { m: { a: { label: "x", unknown: true, top: [] } }, w: { clip: { frames: 8 } } } },
    ];
    const lanes = lanesFromTicks(ticks, 0.5, (n, p) => (n === "m" && p === "a" ? "action_scores" : null));
    expect(lanes.map((l) => l.key)).toEqual(["motion.motion", "change.events", "m.a"]);
    const sig = lanes[0]!;
    expect(sig.kind === "signal" && sig.max).toBe(9);
    const ev = lanes[1]!;
    expect(ev.kind === "events" && ev.events).toEqual([{ ts: 0.5, category: "motion_started", score: 9 }]);
    const act = lanes[2]!;
    expect(act.kind === "actions" && act.segments).toEqual([
      { start: 0, end: 1, label: "s1", unknown: false },
      { start: 1, end: 1.5, label: "unknown", unknown: true },
    ]);
  });
});

describe("label colours", () => {
  it("uses neutral for idle, warning for unknown, stable hues otherwise", () => {
    expect(labelColor("idle")).toBe(IDLE_COLOR);
    expect(labelColor("unknown")).toBe(UNKNOWN_COLOR);
    expect(labelColor("x", true)).toBe(UNKNOWN_COLOR);
    expect(labelColor("pick")).toBe(labelColor("pick"));
    expect(labelColor("pick")).not.toBe(IDLE_COLOR);
  });
});

describe("segments", () => {
  const segs = [
    { step_id: "a", start_s: 0, end_s: 2 },
    { step_id: "b", start_s: 2, end_s: 4 },
    { step_id: "c", start_s: 3.5, end_s: 5 },
  ];
  it("finds overlaps, not touching ends", () => {
    expect(findOverlaps(segs)).toEqual([[1, 2]]);
    expect(findOverlaps([segs[2]!, segs[0]!, { step_id: "d", start_s: 1, end_s: 4 }])).toEqual([[1, 2], [0, 2]]);
  });
  it("lists save problems", () => {
    expect(segmentProblems(segs, 4.5, new Set(["a", "b"]))).toEqual(["#3 outside the video", "#3 unknown step c", "#2 overlaps #3"]);
  });
  it("moves edges within bounds", () => {
    expect(moveEdge(segs, 0, "end", 1, 10)[0]).toEqual({ step_id: "a", start_s: 0, end_s: 1 });
    expect(moveEdge(segs, 0, "start", 5, 10)[0]!.start_s).toBeCloseTo(1.96);
    expect(moveEdge(segs, 1, "end", 99, 10)[1]!.end_s).toBe(10);
    expect(moveEdge(segs, 1, "start", -3, 10)[1]!.start_s).toBe(0);
  });
});

describe("state check tooltip", () => {
  it("shows the question and the answer, or why there is none", async () => {
    const { checkDetail } = await import("./timeline");
    expect(checkDetail({ question: "Open?", answer: "no", verification: "deviation" })).toBe("Open?\n→ no · deviation");
    expect(checkDetail({ question: "Open?", error: "timed out" })).toBe("Open?\n→ failed: timed out");
    expect(checkDetail({ category: "zone_entered" })).toBeUndefined();
  });
});
