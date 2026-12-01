import { describe, expect, it } from "vitest";
import type { Graph, JSONSchema, Tick } from "../api";
import { schemaToFields } from "./schemaForm";
import { insidePolygon, nextZoneId, occupiedAt, parseZones, polygonProblem, staysOccupancy, zoneOccupancy, zoneProblems, zonesFromGraph, type Corner } from "./zones";

const SQUARE: Corner[] = [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]];

describe("zones", () => {
  it("checks names, corners and range like the backend", () => {
    expect(zoneProblems([{ id: "tray", polygon: SQUARE }])).toEqual([]);
    expect(zoneProblems([{ id: "a b", polygon: SQUARE }])[0]).toMatch(/letters/);
    expect(zoneProblems([{ id: "CON", polygon: SQUARE }])[0]).toMatch(/letters/);
    expect(zoneProblems([{ id: "a", polygon: SQUARE }, { id: "a", polygon: SQUARE }])).toEqual(["a: name used twice"]);
    expect(zoneProblems([{ id: "a", polygon: SQUARE.slice(0, 2) }])).toEqual(["a: needs 3 corners"]);
    expect(zoneProblems([{ id: "a", polygon: [[0, 0], [1.2, 0], [1, 1]] }])).toEqual(["a: corner outside the frame"]);
  });

  it("reads params tolerantly and names new zones", () => {
    expect(parseZones([{ id: "a", polygon: [[0, 0], [1, 0], [1, 1]] }, { id: 3 }, null])).toEqual([{ id: "a", polygon: [[0, 0], [1, 0], [1, 1]] }]);
    expect(parseZones("x")).toEqual([]);
    expect(nextZoneId([{ id: "zone1", polygon: [] }, { id: "zone3", polygon: [] }])).toBe("zone2");
  });

  it("tests points like the backend, concave shapes included", () => {
    const lShape: Corner[] = [[0, 0], [1, 0], [1, 0.5], [0.5, 0.5], [0.5, 1], [0, 1]];
    expect(insidePolygon(0.25, 0.75, lShape)).toBe(true);
    expect(insidePolygon(0.75, 0.75, lShape)).toBe(false);
    expect(insidePolygon(0.5, 0.5, SQUARE)).toBe(true);
  });

  it("turns zone events into occupied spans per node, subject and track", () => {
    const ev = (ts: number, category: string, subject: string, zone = "tray") => ({ ts, category, subject, track_id: "1", zone_id: zone });
    const ticks: Tick[] = [
      { ts: 1, nodes: {}, outputs: { z: { events: [ev(0.2, "zone_entered", "hand:left"), ev(0.5, "zone_entered", "hand:right")] } } },
      { ts: 2, nodes: {}, outputs: { z: { events: [ev(1.2, "zone_exited", "hand:left"), ev(1.5, "zone_entered", "hand:left", "shelf")] } } },
    ];
    const spans = zoneOccupancy(ticks, 9);
    expect(spans.get("z/tray")).toEqual([[0.2, 1.2], [0.5, 9]]);
    expect(spans.get("z/shelf")).toEqual([[1.5, 9]]);
    expect(occupiedAt(spans.get("z/tray"), 0.1)).toBe(false);
    expect(occupiedAt(spans.get("z/tray"), 3)).toBe(true);
  });

  it("finds zones in a graph and the zones widget in a schema", () => {
    const graph: Graph = { schema_version: 1, name: "g", edges: [], nodes: [
      { id: "z", type: "logic.zones", params: { zones: [{ id: "tray", polygon: SQUARE }] } },
      { id: "m", type: "inference.motion", params: {} },
    ] };
    expect(zonesFromGraph(graph).map((z) => z.key)).toEqual(["z/tray"]);
    const schema: JSONSchema = { properties: { zones: { type: "array", "x-widget": "zones" }, n: { type: "integer" } } };
    expect(schemaToFields(schema).map((f) => f.widget)).toEqual(["zones", undefined]);
  });
});

describe("zone shapes", () => {
  it("refuses repeated corners, flat shapes and crossing edges like the backend", () => {
    expect(polygonProblem(SQUARE)).toBeNull();
    expect(polygonProblem([[0.1, 0.1], [0.1, 0.1], [0.5, 0.5]])).toBe("a corner is repeated");
    expect(polygonProblem([[0.1, 0.1], [0.3, 0.3], [0.5, 0.5]])).toBe("the shape has no area");
    expect(polygonProblem([[0.1, 0.1], [0.5, 0.5], [0.5, 0.1], [0.1, 0.5]])).toBe("the shape has no area"); // halves cancel
    expect(polygonProblem([[0.1, 0.1], [0.7, 0.6], [0.7, 0.1], [0.1, 0.3]])).toBe("edges cross");
    expect(zoneProblems([{ id: "z", polygon: [[0.1, 0.1], [0.7, 0.6], [0.7, 0.1], [0.1, 0.3]] }])).toEqual(["z: edges cross"]);
  });
});

describe("open stays", () => {
  it("come from the server and never end", () => {
    const spans = staysOccupancy([{ node: "z", zone_id: "spot", since: 5 }, { node: "z", zone_id: "spot", since: 7 }]);
    expect(spans.get("z/spot")).toEqual([[5, Infinity], [7, Infinity]]);
    expect(occupiedAt(spans.get("z/spot"), 1e9)).toBe(true);
    expect(occupiedAt(spans.get("z/spot"), 4)).toBe(false);
  });
});
