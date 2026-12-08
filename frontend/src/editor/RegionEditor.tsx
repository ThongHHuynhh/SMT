// Dialog to draw the rectangle a node looks at (x, y, width, height as shares of the frame) on
// a picture of its camera: a fresh frame from Live when that camera is a live camera that is
// running, else the video it plays (video:<id>), else a library video to choose.
import { useCallback, useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { api, errorText, type LiveStatus, type Video } from "../api";
import { TextField } from "../components/fields";
import { Button } from "../components/ui";
import { containRect } from "../lib/pose";
import { clamp01 } from "../lib/zones";

export type Region = { x: number; y: number; width: number; height: number };
type Source = { kind: "live"; camera: string } | { kind: "video"; videoId: string; fixed: boolean } | { kind: "none"; reason: string };

const MIN = 0.02; // smallest side, as a share of the frame
const round = (v: number) => Math.round(v * 1000) / 1000;

/** Where the camera's picture comes from, from the live settings and status. */
export function regionSource(status: LiveStatus, camera: string): Source {
  const config = status.config;
  const configured = config.cameras?.length ? config.cameras.find((c) => c.id === camera)?.source : config.source;
  if (configured?.startsWith("video:")) return { kind: "video", videoId: configured.slice(6), fixed: true };
  if (configured !== undefined && status.running) return { kind: "live", camera };
  return { kind: "none", reason: configured === undefined
    ? `Camera ${camera} is not in the live settings`
    : "Live is stopped: start it (Live → Start) to take a frame, or pick a video" };
}

/** A region kept inside the frame with a minimum size. */
export function fitRegion(r: Region): Region {
  const width = Math.min(1, Math.max(MIN, r.width));
  const height = Math.min(1, Math.max(MIN, r.height));
  const x = Math.min(1 - width, Math.max(0, r.x));
  const y = Math.min(1 - height, Math.max(0, r.y));
  return { x: round(x), y: round(y), width: round(width), height: round(height) };
}

export function RegionEditor({ region, camera, readOnly, onApply, onClose }: {
  region: Region; camera: string; readOnly: boolean; onApply: (r: Region) => void; onClose: () => void;
}) {
  const [draft, setDraft] = useState<Region>(region);
  const [source, setSource] = useState<Source | null>(null);
  const [frameUrl, setFrameUrl] = useState<string | null>(null);
  const [videos, setVideos] = useState<Video[]>([]);
  const [time, setTime] = useState(0);
  const [size, setSize] = useState({ w: 16, h: 9 });
  const [slot, setSlot] = useState({ w: 0, h: 0 });
  const [drag, setDrag] = useState<{ x0: number; y0: number } | null>(null);
  const [note, setNote] = useState("");
  const dialogRef = useRef<HTMLDialogElement>(null);
  const slotRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  // A native modal: the page behind is inert and focus stays inside; focus returns on close.
  useEffect(() => {
    const dialog = dialogRef.current;
    const before = document.activeElement as HTMLElement | null;
    dialog?.showModal();
    return () => { dialog?.close(); before?.focus?.(); };
  }, []);
  useEffect(() => {
    const el = slotRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSlot({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    api.videos().then(setVideos, () => setVideos([]));
    api.live().then((s) => setSource(regionSource(s, camera)),
      (e) => setSource({ kind: "none", reason: `Live: ${errorText(e)}` }));
  }, [camera]);

  const takeFrame = useCallback(async () => {
    if (source?.kind !== "live") return;
    try {
      const blob = await api.liveFrame(undefined, source.camera);
      const url = URL.createObjectURL(blob);
      setFrameUrl((old) => { if (old) URL.revokeObjectURL(old); return url; });
      setNote(`Frame from ${source.camera} at ${new Date().toLocaleTimeString()}`);
    } catch (e) {
      setNote(`No frame: ${errorText(e)}`);
    }
  }, [source]);
  useEffect(() => { void takeFrame(); }, [takeFrame]);
  useEffect(() => () => { if (frameUrl) URL.revokeObjectURL(frameUrl); }, [frameUrl]);
  useEffect(() => { if (videoRef.current) videoRef.current.currentTime = time; }, [time, source]);

  const video = source?.kind === "video" ? videos.find((v) => v.id === source.videoId) : undefined;
  const rect = containRect(size.w, size.h, slot.w, slot.h);
  const at = (e: PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    return { x: clamp01((e.clientX - box.left) / rect.w), y: clamp01((e.clientY - box.top) / rect.h) };
  };
  const onDown = (e: PointerEvent<SVGSVGElement>) => {
    if (readOnly) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const p = at(e);
    setDrag({ x0: p.x, y0: p.y });
    setDraft(fitRegion({ x: p.x, y: p.y, width: MIN, height: MIN }));
  };
  const onMove = (e: PointerEvent<SVGSVGElement>) => {
    if (!drag) return;
    const p = at(e);
    setDraft(fitRegion({ x: Math.min(drag.x0, p.x), y: Math.min(drag.y0, p.y),
      width: Math.abs(p.x - drag.x0), height: Math.abs(p.y - drag.y0) }));
  };
  const onKey = (e: KeyboardEvent<HTMLDialogElement>) => {
    e.stopPropagation(); // the graph editor's shortcuts stay off while the dialog is open
    if (e.key === "Escape") { e.preventDefault(); onClose(); }
  };
  const setNumber = (key: keyof Region, text: string) => {
    const v = Number(text);
    if (Number.isFinite(v)) setDraft((d) => fitRegion({ ...d, [key]: v }));
  };
  const changed = JSON.stringify(fitRegion(draft)) !== JSON.stringify(fitRegion(region));
  const sourceText = source === null ? "Looking for the camera…" : source.kind === "live" ? `Live camera ${source.camera}`
    : source.kind === "video" ? `Video ${video?.name ?? source.videoId}${source.fixed ? ` (what camera ${camera} plays)` : ""}`
    : source.reason;

  return (
    <dialog ref={dialogRef} aria-label="Region" data-testid="region-editor" onKeyDown={onKey} onCancel={(e) => e.preventDefault()}
      onClose={(e) => { if (!e.currentTarget.open) onClose(); }}
      className="m-auto overflow-visible bg-transparent p-0 text-fg backdrop:bg-black/40">
      <div className="grid h-[640px] w-[1040px] max-w-[95vw] grid-cols-[minmax(0,1fr)_260px] overflow-hidden rounded-lg border border-line bg-panel">
        <div className="flex min-w-0 flex-col gap-2 p-3">
          <div ref={slotRef} className="relative aspect-video w-full overflow-hidden rounded-lg bg-black" data-testid="region-frame">
            {source?.kind === "live" && frameUrl && (
              <img src={frameUrl} alt={`Camera ${camera}`} className="absolute inset-0 h-full w-full object-contain"
                onLoad={(e) => setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
            )}
            {source?.kind === "video" && (
              <video ref={videoRef} key={source.videoId} src={api.videoFileUrl(source.videoId)} muted preload="auto"
                className="absolute inset-0 h-full w-full object-contain"
                onLoadedMetadata={(e) => { setSize({ w: e.currentTarget.videoWidth, h: e.currentTarget.videoHeight }); e.currentTarget.currentTime = time; }} />
            )}
            {source?.kind === "none" && <div className="absolute inset-0 flex items-center justify-center px-6 text-center text-sm text-white/70">{source.reason}</div>}
            {rect.w > 0 && source?.kind !== "none" && (
              <svg className={`absolute ${readOnly ? "" : "cursor-crosshair"}`} style={{ left: rect.x, top: rect.y, width: rect.w, height: rect.h }}
                onPointerDown={onDown} onPointerMove={onMove} onPointerUp={() => setDrag(null)} data-testid="region-canvas">
                <defs>
                  <mask id="region-hole">
                    <rect width="100%" height="100%" fill="white" />
                    <rect x={draft.x * rect.w} y={draft.y * rect.h} width={draft.width * rect.w} height={draft.height * rect.h} fill="black" />
                  </mask>
                </defs>
                <rect width="100%" height="100%" fill="black" fillOpacity={0.45} mask="url(#region-hole)" />
                <rect x={draft.x * rect.w} y={draft.y * rect.h} width={draft.width * rect.w} height={draft.height * rect.h}
                  fill="none" stroke="var(--accent)" strokeWidth={2} data-testid="region-rect" />
              </svg>
            )}
          </div>
          <div className="flex h-8 items-center gap-2 text-xs">
            {source?.kind === "video" ? (
              <>
                <label htmlFor="region-time" className="text-muted">Time</label>
                <input id="region-time" type="range" className="flex-1" min={0} max={Math.max(0.1, video?.duration_s ?? 60)} step={0.1}
                  value={time} onChange={(e) => setTime(Number(e.target.value))} />
                <span className="w-14 text-right tabular-nums">{time.toFixed(1)} s</span>
              </>
            ) : (
              <span className="truncate text-muted">{readOnly ? "" : "Drag on the picture to draw the region"}</span>
            )}
          </div>
        </div>
        <div className="flex min-h-0 flex-col gap-2 border-l border-line p-3 text-xs">
          <span className="text-muted">Picture</span>
          <div className="h-10 text-sm leading-5" title={sourceText} data-testid="region-source">{sourceText}</div>
          {source?.kind === "live" && (
            <Button className="w-full" onClick={() => void takeFrame()} title="Take a new frame from the camera">Take new frame</Button>
          )}
          {source?.kind !== "live" && (
            <select className="field w-full" aria-label="Video" value={source?.kind === "video" ? source.videoId : ""}
              disabled={source?.kind === "video" && source.fixed}
              onChange={(e) => setSource(e.target.value ? { kind: "video", videoId: e.target.value, fixed: false } : source)}>
              <option value="">Pick a library video…</option>
              {videos.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}
            </select>
          )}
          <div className="h-5 truncate text-muted" title={note}>{note}</div>
          <div className="mt-2 grid grid-cols-[56px_minmax(0,1fr)] items-center gap-2" data-testid="region-numbers">
            {(["x", "y", "width", "height"] as const).map((k) => (
              <div key={k} className="contents">
                <label htmlFor={`region-${k}`} className="text-muted" title="Share of the frame, 0 to 1">{k === "x" ? "Left" : k === "y" ? "Top" : k === "width" ? "Width" : "Height"}</label>
                {readOnly ? <input id={`region-${k}`} className="field" readOnly value={draft[k]} /> : (
                  <TextField id={`region-${k}`} value={String(draft[k])} placeholder="" invalid={false}
                    onCommit={(t) => setNumber(k, t)} />
                )}
              </div>
            ))}
          </div>
          <div className="flex-1" />
          <div className="flex gap-2">
            <Button className="w-full" onClick={() => setDraft({ x: 0, y: 0, width: 1, height: 1 })} disabled={readOnly} title="The whole frame">Whole frame</Button>
          </div>
          <div className="flex gap-2">
            <Button className="flex-1" onClick={onClose}>{readOnly ? "Close" : "Cancel"}</Button>
            <Button variant="primary" className={`flex-1 ${readOnly ? "invisible" : ""}`} disabled={!changed}
              onClick={() => onApply(fitRegion(draft))} title={changed ? "Use this region" : "Nothing changed"}>Apply</Button>
          </div>
        </div>
      </div>
    </dialog>
  );
}
