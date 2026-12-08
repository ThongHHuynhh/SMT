import { describe, expect, it } from "vitest";
import { chartProblem, clampRect, compact, gridHeight, levelOf, newWidget, overlaps, place, type Widget } from "./dashboard";

const w = (id: string, x: number, y: number, ww: number, h: number): Widget => ({ ...newWidget("tile", []), id, x, y, w: ww, h });

describe("dashboard grid", () => {
  it("keeps rectangles on the 12 columns", () => {
    expect(clampRect({ x: 11, y: -2, w: 4, h: 20 })).toEqual({ x: 8, y: 0, w: 4, h: 8 });
  });
  it("pushes covered widgets down and pulls the rest up, never overlapping", () => {
    const start = [w("a", 0, 0, 6, 2), w("b", 6, 0, 6, 2), w("c", 0, 2, 12, 2)];
    const out = place(start, "c", { x: 0, y: 0, w: 12, h: 2 });
    expect(out.map((x) => [x.id, x.y])).toEqual([["a", 2], ["b", 2], ["c", 0]]);
    for (const a of out) for (const b of out) if (a !== b) expect(overlaps(a, b)).toBe(false);
  });
  it("rises into a gap left above", () => {
    expect(compact([w("a", 0, 3, 4, 1)])[0]?.y).toBe(0);
    expect(gridHeight([w("a", 0, 0, 4, 2), w("b", 0, 2, 4, 3)])).toBe(5);
  });
  it("keeps widget order after a move (saved order is stable)", () => {
    const out = place([w("a", 0, 0, 3, 1), w("b", 3, 0, 3, 1)], "b", { x: 0, y: 0, w: 3, h: 1 });
    expect(out.map((x) => x.id)).toEqual(["a", "b"]);
  });
});

describe("dashboard rules", () => {
  it("explains charts that cannot show the data", () => {
    expect(chartProblem({ ...newWidget("donut", []), group_by: "none" })).toMatch(/Split by/);
    expect(chartProblem({ ...newWidget("table", []), source: "nodes" })).toMatch(/not node behaviour/);
    expect(chartProblem({ ...newWidget("tile", []), measure: "rate" })).toMatch(/Of which/);
    expect(chartProblem(newWidget("line", []))).toBeNull();
  });
  it("adds new widgets below the others with a free id", () => {
    const n = newWidget("line", [w("w1", 0, 0, 12, 2)]);
    expect([n.id, n.y]).toEqual(["w2", 2]);
  });
  it("opens the deepest level chosen, with the narrowing scope", () => {
    expect(levelOf("st", "", "", "")).toEqual({ level: "station", key: "st", scope: { station: "st" } });
    expect(levelOf("st", "cam0", "", "x").level).toBe("camera");
    expect(levelOf("st", "cam0", "wf", "")).toEqual({ level: "workflow", key: "wf", scope: { station: "st", camera: "cam0", workflow: "wf" } });
    expect(levelOf("st", "", "wf", "count")).toEqual({ level: "node", key: "wf/count", scope: { station: "st", workflow: "wf", node: "count" } });
  });
});
