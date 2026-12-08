import { describe, expect, it } from "vitest";
import type { NodeType } from "../api";
import { cameraOf, regionsFromGraph } from "./regions";

const graph = {
  nodes: [
    { id: "w0", type: "input.window", params: { camera_id: "cam0" } },
    { id: "w1", type: "input.window", params: { camera_id: "cam1" } },
    { id: "cw", type: "select.continuous_window", params: { x: 0.5, width: 0.5 } },
    { id: "cw1", type: "select.continuous_window", params: {} },
    { id: "z", type: "logic.zones", params: {} },
  ],
  edges: [{ source: "w0", target: "cw" }, { source: "w1", target: "cw1" }, { source: "cw", target: "z" }],
};
const spec = { type: "select.continuous_window", title: "Continuous windows", params_schema: { properties: {
  x: { default: 0 }, y: { default: 0.2 }, width: { default: 1 }, height: { default: 1 } } } } as unknown as NodeType;

describe("regions in a graph", () => {
  it("finds the camera upstream", () => {
    expect(cameraOf(graph, "z")).toBe("cam0");
    expect(cameraOf(graph, "cw1")).toBe("cam1");
    expect(cameraOf(graph, "nope")).toBeUndefined();
  });
  it("lists the regions of one camera with defaults filled in", () => {
    const byType = new Map([[spec.type, spec]]);
    expect(regionsFromGraph(graph, byType, "cam0")).toEqual([
      { key: "cw", nodeId: "cw", label: "Continuous windows · cw", x: 0.5, y: 0.2, width: 0.5, height: 1 }]);
    expect(regionsFromGraph(graph, byType, "cam1").map((r) => r.nodeId)).toEqual(["cw1"]);
  });
});
