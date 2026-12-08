import { describe, expect, it } from "vitest";
import type { LiveStatus } from "../api";
import { fitRegion, regionSource } from "./RegionEditor";

const status = (running: boolean, config: Partial<LiveStatus["config"]>) =>
  ({ running, config: { source: "0", max_side: 960, stride_s: 0.5, autostart: false, ...config } }) as LiveStatus;

describe("region picture source", () => {
  it("takes a live frame only from a running live camera", () => {
    expect(regionSource(status(true, {}), "cam0")).toEqual({ kind: "live", camera: "cam0" });
    expect(regionSource(status(false, {}), "cam0").kind).toBe("none");
  });
  it("uses the video a camera plays, running or not", () => {
    expect(regionSource(status(false, { source: "video:abc" }), "cam0")).toEqual({ kind: "video", videoId: "abc", fixed: true });
  });
  it("follows the camera in a several-camera station", () => {
    const cams = { cameras: [{ id: "cam0", source: "0", max_side: null }, { id: "cam1", source: "video:v1", max_side: null }] };
    expect(regionSource(status(true, cams), "cam0").kind).toBe("live");
    expect(regionSource(status(true, cams), "cam1")).toEqual({ kind: "video", videoId: "v1", fixed: true });
    expect(regionSource(status(true, cams), "cam9").kind).toBe("none");
  });
});

describe("fitRegion", () => {
  it("keeps the region inside the frame with a minimum size", () => {
    expect(fitRegion({ x: 0.9, y: -1, width: 0.5, height: 0.001 })).toEqual({ x: 0.5, y: 0, width: 0.5, height: 0.02 });
    expect(fitRegion({ x: 0.12345, y: 0.2, width: 0.3, height: 0.4 }).x).toBe(0.123);
  });
});
