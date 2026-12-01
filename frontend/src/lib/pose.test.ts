import { describe, expect, it } from "vitest";
import type { Tick } from "../api";
import { containRect, frameAt, handRuns, poseTracks, trackGap, type Point, type PoseFrame } from "./pose";

const hand: Point[] = Array.from({ length: 21 }, () => [0.5, 0.5, 0.9]);

function tick(ts: number, frames: PoseFrame[], extra: Record<string, unknown> = {}): Tick {
  return { ts, nodes: {}, outputs: { pose: { pose: { model: "m", frames } }, other: { x: extra } } };
}

describe("pose", () => {
  const typeOf = (node: string, port: string) => (node === "pose" && port === "pose" ? "pose" : null);

  it("collects frames of pose outputs only, in time order", () => {
    const ticks = [
      tick(1.0, [{ ts: 0.6, people: [] }, { ts: 0.9, people: [{ body: null, left_hand: hand, right_hand: hand }] }]),
      tick(0.5, [{ ts: 0.1, people: [] }]),
    ];
    const [track, ...rest] = poseTracks(ticks, typeOf);

    expect(rest).toEqual([]);
    expect(track!.key).toBe("pose.pose");
    expect(track!.frames.map((f) => f.ts)).toEqual([0.1, 0.6, 0.9]);
    expect(track!.gap).toBeCloseTo(0.5); // gaps 0.5 and 0.3: upper median
    expect(handRuns(track!).map((r) => r.hands)).toEqual([0, 2]);
  });

  it("finds the nearest frame and none when the playhead is far from any", () => {
    const frames = [0, 0.1, 0.2, 0.3].map((ts) => ({ ts, people: [] }));
    expect(frameAt(frames, 0.14, 0.15)?.ts).toBe(0.1);
    expect(frameAt(frames, 0.16, 0.15)?.ts).toBe(0.2);
    expect(frameAt(frames, -1, 0.15)).toBeNull();
    expect(frameAt(frames, 0.5, 0.15)).toBeNull();
    expect(frameAt([], 0, 1)).toBeNull();
    expect(trackGap(frames)).toBeCloseTo(0.1);
  });

  it("places a letterboxed video inside its box", () => {
    expect(containRect(1920, 1080, 1600, 1000)).toEqual({ x: 0, y: 50, w: 1600, h: 900 });
    expect(containRect(1080, 1920, 1600, 900).x).toBeCloseTo(546.875);
    expect(containRect(0, 0, 100, 100).w).toBe(0);
  });
});

describe("hand runs", () => {
  it("merges neighbouring frames with the same count and splits on gaps", () => {
    const one = { body: null, left_hand: hand, right_hand: null };
    const frames = [0, 0.1, 0.2, 0.3, 1.0, 1.1].map((ts) => ({ ts, people: ts === 0.3 ? [] : [one] }));
    const runs = handRuns({ key: "k", model: "m", frames, gap: 0.1 });
    expect(runs.map((r) => [r.hands, r.start])).toEqual([[1, 0], [0, 0.3], [1, 1.0]]);
  });
});
