import { describe, expect, it } from "vitest";
import type { Graph, NodeTick, NodeType, Stage } from "../api";
import { camerasOf, endNodes, inputKey, mergeTicks, nodeNames, otherCameraNodes } from "./workflow";

const spec = (type: string, stage: Stage, title: string) => ({ type, stage, title }) as unknown as NodeType;
const byType = new Map([
  spec("input.window", "input", "Camera window"),
  spec("ask.image", "inference", "Ask a vision model"),
  spec("ask.events", "logic", "Check answers"),
  spec("logic.events", "logic", "Event manager"),
  spec("result.store", "result", "Store events"),
].map((s) => [s.type, s]));
const edge = (source: string, target: string) => ({ source, source_port: "out", target, target_port: "in" });
const graph: Graph = {
  schema_version: 1, name: "g",
  nodes: [
    { id: "w0", type: "input.window", params: {} },
    { id: "w1", type: "input.window", params: { camera_id: "cam1" } },
    { id: "a0", type: "ask.image", params: {} },
    { id: "a1", type: "ask.image", params: {} },
    { id: "c0", type: "ask.events", params: {} },
    { id: "c1", type: "ask.events", params: {} },
    { id: "em", type: "logic.events", params: {} },
    { id: "st", type: "result.store", params: {} },
  ],
  edges: [edge("w0", "a0"), edge("w1", "a1"), edge("a0", "c0"), edge("a1", "c1"), edge("c0", "em"), edge("c1", "em"),
    edge("em", "st"), edge("c0", "st")],
};

describe("Live → Workflow helpers", () => {
  it("ends where outputs only reach result nodes", () => {
    expect(endNodes(graph, byType)).toEqual(["em"]);
    expect(endNodes({ ...graph, edges: graph.edges.filter((e) => !(e.source === "c1" && e.target === "em")) }, byType)).toEqual(["c1", "em"]);
  });
  it("names nodes by title, numbered when repeated", () => {
    const names = nodeNames(graph, byType);
    expect(names.get("a0")).toBe("Ask a vision model 1");
    expect(names.get("a1")).toBe("Ask a vision model 2");
    expect(names.get("em")).toBe("Event manager");
  });
  it("fades nodes that only see other cameras", () => {
    expect(camerasOf(graph)).toEqual(["cam0", "cam1"]);
    expect([...otherCameraNodes(graph, "cam0")].sort()).toEqual(["a1", "c1", "w1"]);
    expect(otherCameraNodes(graph, "").size).toBe(0);
  });
  it("names the node an input came from", () => {
    const names = nodeNames(graph, byType);
    expect(inputKey("answers ← a1.answers", names)).toBe("answers ← Ask a vision model 2 · answers");
    expect(inputKey("frames", names)).toBe("frames");
  });
  it("merges new ticks before kept ones and drops old ones", () => {
    const tick = (seq: number, at: number) => ({ seq, at }) as NodeTick;
    const kept = [tick(5, 100), tick(3, 90), tick(1, 10)];
    expect(mergeTicks(kept, [tick(7, 140), tick(6, 120)]).map((t) => t.seq)).toEqual([7, 6, 5, 3]);
    expect(mergeTicks(kept, []).map((t) => t.seq)).toEqual([5, 3, 1]);
    expect(mergeTicks(kept, [tick(9, 150)], 2).map((t) => t.seq)).toEqual([9, 5]);
  });
});
