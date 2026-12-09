import { describe, expect, it } from "vitest";
import type { CameraSetup, FoundCamera, OpenCamera } from "../api";
import { deviceRows, suggestId } from "./cameraRows";

const found = (source: string, state: FoundCamera["state"] = "free"): FoundCamera => ({
  source, kind: source.startsWith("video:") ? "video" : "usb", label: source.startsWith("video:") ? "line one.mp4" : `USB camera ${source}`,
  state, width: null, height: null, camera: null,
});

describe("device rows", () => {
  it("lists set-up cameras first with their scan state, then new finds", () => {
    const setup: CameraSetup = {
      cameras: [
        { id: "webcam", name: "", source: "0", max_side: 960, station: null },
        { id: "gone", name: "", source: "3", max_side: 960, station: null },
        { id: "door", name: "", source: "rtsp://cam/1", max_side: 960, station: null },
      ],
      stations: [],
      scan: { scanned_at: "", found: [found("0", "in_use"), found("1"), found("video:v1")], providers: [] },
    };
    expect(deviceRows(setup).map((r) => [r.camera?.id ?? null, r.source, r.state])).toEqual([
      ["webcam", "0", "unchecked"], ["gone", "3", "missing"], ["door", "rtsp://cam/1", "unchecked"],
      [null, "1", "free"], [null, "video:v1", "free"],
    ]);
  });
  it("shows what is open now, also cameras neither set up nor found", () => {
    const open = (source: string, frames: number): OpenCamera => ({
      source, connected: frames > 0, closing: false, users: ["live"], frames, reconnects: 0, error: null, fps: 30,
      size: null, last_frame_age_s: null, opened_at: 0, seconds: 4, max_side: 960,
    });
    const setup: CameraSetup = {
      cameras: [{ id: "webcam", name: "", source: "0", max_side: 960, station: null }],
      stations: [], scan: { scanned_at: "", found: [found("0", "in_use"), found("1")], providers: [] },
    };
    expect(deviceRows(setup, [open("0", 5), open("1", 0), open("rtsp://x/1", 3)]).map((r) => [r.source, r.state, r.open?.users])).toEqual([
      ["0", "open", ["live"]], ["1", "opening", ["live"]], ["rtsp://x/1", "open", ["live"]],
    ]);
  });
  it("leaves cameras unchecked before the first scan", () => {
    const setup: CameraSetup = { cameras: [{ id: "a", name: "", source: "0", max_side: 960, station: null }], stations: [], scan: null };
    expect(deviceRows(setup)[0]?.state).toBe("unchecked");
  });
});

describe("suggested camera names", () => {
  it("names USB cameras by index and videos by file name, never a taken name", () => {
    expect(suggestId({ source: "1", kind: "usb", label: "" }, [])).toBe("usb1");
    expect(suggestId({ source: "1", kind: "usb", label: "" }, ["USB1"])).toBe("usb1-2");
    expect(suggestId({ source: "video:v", kind: "video", label: "line one (2).mp4" }, [])).toBe("line-one-2");
    expect(suggestId({ source: "video:v", kind: "video", label: "..." }, [])).toBe("video");
  });
});
