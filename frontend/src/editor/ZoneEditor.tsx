// Dialog to draw zones on a frame of an uploaded video. Corners are shares of the frame.
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { api, type Video } from "../api";
import { Button } from "../components/ui";
import { containRect } from "../lib/pose";
import { labelColor } from "../lib/timeline";
import { clamp01, MAX_CORNERS, MAX_ZONES, nextZoneId, zoneProblems, type Corner, type ZoneDef } from "../lib/zones";

const CLOSE_PX = 12; // clicking this close to the first corner closes the shape

export function ZoneEditor({ zones, readOnly, onApply, onClose }: {
  zones: ZoneDef[]; readOnly: boolean; onApply: (zones: ZoneDef[]) => void; onClose: () => void;
}) {
  const [draft, setDraft] = useState<ZoneDef[]>(() => zones.map((z) => ({ id: z.id, polygon: z.polygon.map(([x, y]) => [x, y] as Corner) })));
  const [selected, setSelected] = useState(0);
  const [drawing, setDrawing] = useState<Corner[] | null>(null);
  const [drag, setDrag] = useState<{ zone: number; corner: number } | null>(null);
  const [videos, setVideos] = useState<Video[] | null>(null);
  const [videoId, setVideoId] = useState("");
  const [time, setTime] = useState(0);
  const [slot, setSlot] = useState({ w: 0, h: 0 });
  const [videoSize, setVideoSize] = useState({ w: 16, h: 9 });
  const slotRef = useRef<HTMLDivElement>(null);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    api.videos().then((v) => { setVideos(v); if (v[0]) setVideoId(v[0].id); }, () => setVideos([]));
  }, []);
  // A native modal: the page behind is inert and focus stays inside; focus returns on close.
  useEffect(() => {
    const dialog = dialogRef.current;
    const before = document.activeElement as HTMLElement | null;
    dialog?.showModal();
    return () => {
      dialog?.close();
      before?.focus?.();
    };
  }, []);
  useEffect(() => {
    const el = slotRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSlot({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  useEffect(() => { if (videoRef.current) videoRef.current.currentTime = time; }, [time, videoId]);

  const video = videos?.find((v) => v.id === videoId);
  const rect = containRect(videoSize.w, videoSize.h, slot.w, slot.h);
  const problems = useMemo(() => zoneProblems(draft), [draft]);
  const changed = JSON.stringify(draft) !== JSON.stringify(zones);
  const toPx = ([x, y]: Corner) => [x * rect.w, y * rect.h] as const;
  const fromEvent = (e: PointerEvent<SVGSVGElement>): Corner => {
    const box = e.currentTarget.getBoundingClientRect();
    return [clamp01((e.clientX - box.left) / rect.w), clamp01((e.clientY - box.top) / rect.h)];
  };

  const finish = (corners: Corner[]) => {
    if (corners.length < 3) return;
    setDraft((d) => [...d, { id: nextZoneId(d), polygon: corners }]);
    setSelected(draft.length);
    setDrawing(null);
  };

  // Keys never leave the dialog, so the graph editor's shortcuts (delete, undo) stay off.
  const onKey = (e: KeyboardEvent<HTMLDialogElement>) => {
    e.stopPropagation();
    const typing = ["INPUT", "SELECT", "TEXTAREA"].includes((e.target as HTMLElement).tagName);
    if (e.key === "Escape") {
      e.preventDefault(); // the dialog's own Escape would close it without our state
      if (drawing) setDrawing(null);
      else onClose();
      return;
    }
    if (typing || !drawing) return;
    if (e.key === "Enter") finish(drawing);
    else if (e.key === "Backspace") setDrawing(drawing.slice(0, -1));
    else return;
    e.preventDefault();
  };

  const onDown = (e: PointerEvent<SVGSVGElement>) => {
    if (readOnly || !drawing) return;
    const p = fromEvent(e);
    const first = drawing[0];
    if (first && drawing.length >= 3) {
      const [fx, fy] = toPx(first);
      const [px, py] = toPx(p);
      if (Math.hypot(fx - px, fy - py) <= CLOSE_PX) return finish(drawing);
    }
    if (drawing.length < MAX_CORNERS) setDrawing([...drawing, p]);
  };
  const onMove = (e: PointerEvent<SVGSVGElement>) => {
    if (!drag) return;
    const p = fromEvent(e);
    setDraft((d) => d.map((z, i) => (i !== drag.zone ? z : { ...z, polygon: z.polygon.map((c, j) => (j === drag.corner ? p : c)) })));
  };

  return (
    <dialog ref={dialogRef} aria-label="Zones" data-testid="zone-editor" onKeyDown={onKey} onCancel={(e) => e.preventDefault()}
      onClose={(e) => { if (!e.currentTarget.open) onClose(); }}
      className="m-auto overflow-visible bg-transparent p-0 text-fg backdrop:bg-black/40">
      <div className="grid h-[640px] w-[1040px] grid-cols-[minmax(0,1fr)_260px] overflow-hidden rounded-lg border border-line bg-panel">
        <div className="flex min-w-0 flex-col gap-2 p-3">
          <div ref={slotRef} className="relative aspect-video w-full overflow-hidden rounded-lg bg-black" data-testid="zone-frame">
            {video && (
              <video ref={videoRef} key={video.id} src={api.videoFileUrl(video.id)} muted preload="auto" className="absolute inset-0 h-full w-full object-contain"
                onLoadedMetadata={(e) => { setVideoSize({ w: e.currentTarget.videoWidth, h: e.currentTarget.videoHeight }); e.currentTarget.currentTime = time; }} />
            )}
            {rect.w > 0 && (
              <svg className={`absolute ${drawing ? "cursor-crosshair" : ""}`} style={{ left: rect.x, top: rect.y }} width={rect.w} height={rect.h}
                onPointerDown={onDown} onPointerMove={onMove} onPointerUp={() => setDrag(null)} onPointerLeave={() => setDrag(null)} data-testid="zone-canvas">
                {draft.map((z, i) => {
                  const color = labelColor(z.id || "zone");
                  const pts = z.polygon.map((c) => toPx(c).join(",")).join(" ");
                  const [lx, ly] = z.polygon[0] ? toPx(z.polygon[0]) : [0, 0];
                  return (
                    <g key={i} onPointerDown={() => !drawing && setSelected(i)}>
                      <polygon points={pts} fill={color} fillOpacity={i === selected ? 0.25 : 0.12} stroke={color} strokeWidth={i === selected ? 3 : 2} />
                      <text x={lx + 4} y={ly - 6} fontSize={14} fill="#fff" stroke="#000" strokeWidth={3} paintOrder="stroke">{z.id}</text>
                      {i === selected && !readOnly && !drawing && z.polygon.map((c, j) => {
                        const [cx, cy] = toPx(c);
                        return <circle key={j} cx={cx} cy={cy} r={7} fill="#fff" stroke={color} strokeWidth={2} className="cursor-move"
                          onPointerDown={(e) => { e.stopPropagation(); e.currentTarget.ownerSVGElement?.setPointerCapture(e.pointerId); setDrag({ zone: i, corner: j }); }} />;
                      })}
                    </g>
                  );
                })}
                {drawing && (
                  <g>
                    <polyline points={drawing.map((c) => toPx(c).join(",")).join(" ")} fill="none" stroke="#facc15" strokeWidth={2} strokeDasharray="6 4" />
                    {drawing.map((c, j) => {
                      const [cx, cy] = toPx(c);
                      return <circle key={j} cx={cx} cy={cy} r={j === 0 ? 8 : 5} fill={j === 0 ? "#facc15" : "#fff"} stroke="#000" />;
                    })}
                  </g>
                )}
              </svg>
            )}
          </div>
          <div className="flex h-8 items-center gap-2">
            <select className="field w-56" value={videoId} aria-label="Video" title="Frame source" onChange={(e) => { setVideoId(e.target.value); setTime(0); }} disabled={!videos?.length}>
              {!videos?.length && <option value="">{videos === null ? "Loading…" : "No videos"}</option>}
              {videos?.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}
            </select>
            <input type="range" className="flex-1" min={0} max={video?.duration_s ?? 0} step={0.1} value={time} aria-label="Frame time" title="Pick a frame"
              onChange={(e) => setTime(Number(e.target.value))} disabled={!video} />
            <span className="w-14 text-right text-xs tabular-nums text-muted">{time.toFixed(1)} s</span>
          </div>
          <div className="h-5 truncate text-xs text-muted" data-testid="zone-hint">
            {drawing ? `Click corners · click the first corner or Enter to finish · Backspace undo · Esc cancel (${drawing.length})` : ""}
          </div>
        </div>
        <div className="flex min-h-0 flex-col border-l border-line">
          <div className="flex h-10 items-center px-3 font-medium">Zones</div>
          <div className="min-h-0 flex-1 overflow-y-auto" data-testid="zone-list">
            {draft.length === 0 && <div className="px-3 text-xs text-muted">None</div>}
            {draft.map((z, i) => (
              <div key={i} className={`mx-2 flex h-9 items-center gap-2 rounded-md px-2 ${i === selected ? "bg-raised" : ""}`} onClick={() => setSelected(i)}>
                <span className="h-3 w-3 shrink-0 rounded-full" style={{ background: labelColor(z.id || "zone") }} />
                <input className="field h-7 min-w-0 flex-1" value={z.id} readOnly={readOnly} aria-label={`Zone ${i + 1} name`} title="Name used in events"
                  onChange={(e) => setDraft((d) => d.map((x, k) => (k === i ? { ...x, id: e.target.value } : x)))} />
                <span className="w-6 text-right text-xs tabular-nums text-muted" title="Corners">{z.polygon.length}</span>
                <button type="button" className={`h-6 w-6 rounded-full text-muted hover:bg-line hover:text-danger ${readOnly ? "invisible" : ""}`} aria-label={`Delete ${z.id}`} title="Delete"
                  onClick={(e) => { e.stopPropagation(); setDraft((d) => d.filter((_, k) => k !== i)); setSelected(0); }}>✕</button>
              </div>
            ))}
          </div>
          <div className="h-12 truncate px-3 text-xs leading-4 text-danger" title={problems.join("\n")} data-testid="zone-problems">{problems.slice(0, 3).join(" · ")}</div>
          <div className="flex items-center gap-2 border-t border-line p-3">
            <Button className={`w-24 ${readOnly ? "invisible" : ""}`} disabled={Boolean(drawing) || draft.length >= MAX_ZONES} onClick={() => setDrawing([])} title="Draw a new zone">Add zone</Button>
            <div className="flex-1" />
            <Button className="w-16" onClick={onClose}>{readOnly ? "Close" : "Cancel"}</Button>
            <Button variant="primary" className={`w-16 ${readOnly ? "invisible" : ""}`} disabled={!changed || problems.length > 0 || Boolean(drawing)}
              title={problems.join("\n") || (changed ? "Use these zones" : "Nothing changed")}
              onClick={() => onApply(draft)}>Apply</Button>
          </div>
        </div>
      </div>
    </dialog>
  );
}
