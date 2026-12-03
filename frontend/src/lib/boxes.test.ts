import { describe, expect, it } from "vitest";
import type { Tick } from "../api";
import { boxFrameAt, boxTracks, fpsGaps, labelColors, lastBoxTracks } from "./boxes";

const tick = (ts: number, frames: unknown[]): Tick =>
  ({ ts, outputs: { detect: { detections: { model: "owlv2@x", frames } } }, runs: {} }) as unknown as Tick;
const portType = (node: string, port: string) => (node === "detect" && port === "detections" ? "detections" : null);

describe("object boxes", () => {
  const ticks = [
    tick(1, [{ ts: 1.0, boxes: [{ label: "glasses", score: 0.8, box: [0.1, 0.2, 0.3, 0.4] }] }]),
    tick(0.5, [{ ts: 0.5, boxes: [{ label: "case", score: null, box: [0.5, 0.5, 0.6, 0.6] }, { label: "bad", box: [1, 2] }] }]),
  ];
  it("collects frames in time order and drops malformed boxes", () => {
    const [track] = boxTracks(ticks, portType);
    expect(track!.model).toBe("owlv2@x");
    expect(track!.frames.map((f) => f.ts)).toEqual([0.5, 1.0]);
    expect(track!.frames[0]!.boxes.map((b) => b.label)).toEqual(["case"]);
  });
  it("gives each object name one colour in order of first sight", () => {
    const colors = labelColors(boxTracks(ticks, portType));
    expect([...colors.keys()]).toEqual(["case", "glasses"]);
    expect(colors.get("case")).not.toBe(colors.get("glasses"));
  });
  it("shows a frame only near its time", () => {
    const [track] = boxTracks(ticks, portType);
    expect(boxFrameAt(track!, 0.95)?.ts).toBe(1.0);
    expect(boxFrameAt(track!, 5)).toBeNull();
  });
  it("keeps a slow detector's box until its next sample", () => {
    const one = [tick(10, [{ ts: 10, boxes: [{ label: "glasses", score: 0.8, box: [0.1, 0.2, 0.3, 0.4] }] }])];
    const graph = { schema_version: 1 as const, name: "g", edges: [], nodes: [{ id: "detect", type: "inference.detect", params: { fps: 0.2 } }] };
    const [slow] = boxTracks(one, portType, fpsGaps(graph, new Map()));
    expect(slow!.gap).toBe(5);
    expect(boxFrameAt(slow!, 14)?.ts).toBe(10); // the pose clock runs ahead between samples
    const [unknown] = boxTracks(one, portType);
    expect(boxFrameAt(unknown!, 14)).toBeNull();
  });
  it("reads the fps default from the node catalogue when the graph leaves it out", () => {
    const graph = { schema_version: 1 as const, name: "g", edges: [], nodes: [{ id: "detect", type: "inference.detect", params: {} }] };
    const byType = new Map([["inference.detect", { params_schema: { properties: { fps: { default: 2 } } } }]]) as never;
    expect(fpsGaps(graph, byType)("detect")).toBe(0.5);
    expect(fpsGaps(graph, byType)("other")).toBe(0);
  });
  it("draws only the renamed boxes when a detector feeds Match examples", () => {
    const t = { ts: 1, runs: {}, outputs: {
      detect: { detections: { model: "owlv2", frames: [{ ts: 1, boxes: [{ label: "glasses", score: 0.6, box: [0, 0, 0.1, 0.1] }] }] } },
      match: { detections: { model: "dino", frames: [{ ts: 1, boxes: [{ label: "my-glasses", score: 0.8, box: [0, 0, 0.1, 0.1] }] }] } },
    } } as unknown as Tick;
    const types = (_n: string, p: string) => (p === "detections" ? "detections" : null);
    const edges = [{ source: "detect", source_port: "detections", target: "features", target_port: "detections" },
      { source: "features", source_port: "vectors", target: "match", target_port: "vectors" }];
    const graph = { schema_version: 1 as const, name: "g", nodes: [], edges };
    expect(lastBoxTracks(boxTracks([t], types), graph).map((x) => x.node)).toEqual(["match"]);
    expect(lastBoxTracks(boxTracks([t], types), { ...graph, edges: [] }).map((x) => x.node)).toEqual(["detect", "match"]);
  });
  it("gives renamed boxes the detector's sampling rate", () => {
    const graph = { schema_version: 1 as const, name: "g", nodes: [
      { id: "window", type: "input.window", params: {} },
      { id: "detect", type: "inference.detect", params: { fps: 0.2 } },
      { id: "features", type: "inference.image_embed", params: {} },
      { id: "match", type: "logic.match_examples", params: {} }],
    edges: [{ source: "window", source_port: "clip", target: "detect", target_port: "clip" },
      { source: "detect", source_port: "detections", target: "features", target_port: "detections" },
      { source: "window", source_port: "clip", target: "features", target_port: "clip" },
      { source: "features", source_port: "vectors", target: "match", target_port: "vectors" }] };
    const gaps = fpsGaps(graph, new Map());
    expect(gaps("match")).toBe(5);
    expect(gaps("window")).toBe(0);
  });
});
