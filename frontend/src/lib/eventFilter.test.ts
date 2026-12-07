import { describe, expect, it } from "vitest";
import type { JSONSchema, Tick } from "../api";
import { cleanFilter, filterSummary, patternProblem, readFilter } from "./eventFilter";
import { schemaToFields } from "./schemaForm";
import { lanesFromTicks } from "./timeline";

describe("event filter", () => {
  it("reads params tolerantly and drops empty parts", () => {
    expect(readFilter({ categories: ["zone_entered", 3], zone_id: "spot", subject: "" })).toEqual({ categories: ["zone_entered"], zone_id: "spot" });
    expect(readFilter("nope")).toEqual({});
    expect(cleanFilter({ categories: [], subject: "" })).toEqual({}); // all events, not the default
    expect(patternProblem("x".repeat(65), 64)).toMatch(/64/);
    expect(patternProblem("a\u0085b")).toMatch(/control/); // NEL: control
    expect(patternProblem("a\u0378b")).toMatch(/control/); // unassigned
    expect(patternProblem("caf\u00e9")).toBeNull();
    expect(cleanFilter({ categories: ["a", "a"], zone_id: "spot" })).toEqual({ categories: ["a"], zone_id: "spot" });
  });

  it("checks patterns like the backend and summarises in one line", () => {
    expect(patternProblem("hand:*")).toBeNull();
    expect(patternProblem("zone[1]")).toMatch(/wildcards/);
    expect(patternProblem("a\\b")).toMatch(/wildcards/);
    expect(filterSummary({})).toBe("all events");
    expect(filterSummary({ categories: ["zone_entered"], zone_id: "spot" })).toBe("zone_entered · zone spot");
  });

  it("takes category choices from the filter's schema", () => {
    const schema: JSONSchema = {
      properties: { where: { $ref: "#/$defs/EventFilter", "x-widget": "event_filter" } },
      $defs: {
        EventFilter: { type: "object", properties: { categories: { type: "array", items: { $ref: "#/$defs/EventCategory" } } } },
        EventCategory: { type: "string", enum: ["zone_entered", "zone_exited"] },
      },
    };
    const [field] = schemaToFields(schema);
    expect(field!.widget).toBe("event_filter");
    expect(field!.options).toEqual(["zone_entered", "zone_exited"]);
  });
});

describe("count lanes", () => {
  it("draws counts from count outputs", () => {
    const ticks: Tick[] = [1, 2, 3].map((ts) => ({ ts, nodes: {}, outputs: { c: { count: { value: ts * 2, groups: {}, window_s: null } } } }));
    const [lane] = lanesFromTicks(ticks, 0.5, () => "count");
    expect(lane).toEqual({ kind: "count", key: "c.count", points: [{ ts: 1, value: 2 }, { ts: 2, value: 4 }, { ts: 3, value: 6 }], max: 6 });
  });
});

describe("verification in filters", () => {
  it("is kept when reading and cleaning, and summarised", () => {
    expect(readFilter({ categories: ["state_checked"], verification: ["deviation"] })).toEqual({ categories: ["state_checked"], verification: ["deviation"] });
    expect(cleanFilter({ verification: [] })).toEqual({});
    expect(filterSummary({ categories: ["state_checked"], verification: ["deviation"] })).toBe("state_checked · result deviation");
  });
});
