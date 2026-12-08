import { describe, expect, it } from "vitest";
import type { NodeType } from "../api";
import { nameProblem } from "./GraphPicker";
import { groupNodes, matches } from "./Palette";

const node = (type: string, title = type, description = ""): NodeType =>
  ({ type, title, description, inputs: [], outputs: [], params_schema: {} }) as unknown as NodeType;

describe("palette groups", () => {
  it("puts known types in their category, in category order, and the rest in Other", () => {
    const groups = groupNodes([node("result.event_store"), node("x.custom"), node("input.window"), node("logic.counter")]);
    expect(groups.map((g) => g.name)).toEqual(["Camera & pictures", "Rules & timing", "Results", "Other"]);
    expect(groups[3]?.nodes.map((n) => n.type)).toEqual(["x.custom"]);
  });
  it("drops empty categories", () => {
    expect(groupNodes([node("logic.timer")]).map((g) => g.name)).toEqual(["Rules & timing"]);
  });
  it("searches title, description and type, ignoring case", () => {
    const n = node("logic.counter", "Counter", "Counts events");
    expect(matches(n, "COUNT")).toBe(true);
    expect(matches(n, "logic.")).toBe(true);
    expect(matches(n, "events")).toBe(true);
    expect(matches(n, "zone")).toBe(false);
    expect(matches(n, "  ")).toBe(true);
  });
});

describe("workflow names", () => {
  const graphs = [{ name: "line_a", title: "", updated_at: "" }];
  it("rejects bad and taken names", () => {
    expect(nameProblem("line a", graphs)).toMatch(/Letters/);
    expect(nameProblem("line_a", graphs)).toBe("line_a exists");
    expect(nameProblem("line_b", graphs)).toBeNull();
    expect(nameProblem("x".repeat(65), null)).toMatch(/Letters/);
  });
});
