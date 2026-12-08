// Rows of the Cameras page: cameras set up on this PC joined with what the last scan found.
import type { CameraSetup, FoundCamera, SetupCamera } from "../api";

export type DeviceState = "free" | "in_use" | "busy" | "missing" | "unchecked";
export type DeviceRow = {
  source: string;
  kind: "usb" | "video" | "stream";
  label: string;
  camera: SetupCamera | null; // set up under this name
  found: FoundCamera | null; // seen by the last scan
  state: DeviceState;
};

export const STATE_LABEL: Record<DeviceState, { text: string; tone: "ok" | "warn" | "danger" | "muted"; tip: string }> = {
  free: { text: "Ready", tone: "ok", tip: "Opened and gave a picture at the last scan" },
  in_use: { text: "In Live", tone: "ok", tip: "Live is using it; the scan did not touch it" },
  busy: { text: "Busy", tone: "warn", tip: "Opens but gives no picture: another program may hold it" },
  missing: { text: "Not found", tone: "danger", tip: "Not seen at the last scan" },
  unchecked: { text: "—", tone: "muted", tip: "Not checked: streams are not probed; Scan checks USB cameras" },
};

export function kindOf(source: string): DeviceRow["kind"] {
  if (/^\d+$/.test(source)) return "usb";
  if (source.startsWith("video:")) return "video";
  return "stream";
}

/** Set-up cameras first (their order), then found sources not set up yet (scan order). */
export function deviceRows(setup: CameraSetup): DeviceRow[] {
  const found = new Map((setup.scan?.found ?? []).map((f) => [f.source, f]));
  const rows: DeviceRow[] = setup.cameras.map((c) => {
    const f = found.get(c.source) ?? null;
    const kind = kindOf(c.source);
    const state: DeviceState = f ? f.state : setup.scan && kind !== "stream" ? "missing" : "unchecked";
    return { source: c.source, kind, label: f?.label ?? c.source, camera: c, found: f, state };
  });
  const used = new Set(setup.cameras.map((c) => c.source));
  for (const f of setup.scan?.found ?? []) {
    if (!used.has(f.source)) rows.push({ source: f.source, kind: f.kind, label: f.label, camera: null, found: f, state: f.state });
  }
  return rows;
}

/** A free camera name for a found source: usb0, or the video's file name. */
export function suggestId(found: Pick<DeviceRow, "source" | "kind" | "label">, taken: Iterable<string>): string {
  const lower = new Set([...taken].map((t) => t.toLowerCase()));
  const base = found.kind === "usb"
    ? `usb${found.source}`
    : found.label.replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 56) || "video";
  if (!lower.has(base.toLowerCase())) return base;
  for (let i = 2; ; i++) if (!lower.has(`${base}-${i}`.toLowerCase())) return `${base}-${i}`;
}
