// Video player slot and a time-aligned timeline with lanes and a playhead.
import { Fragment, useEffect, useRef, useState, type MouseEvent, type ReactNode, type RefObject } from "react";
import { boxFrameAt, drawBoxes, labelColors, type BoxTrack } from "../lib/boxes";
import { containRect, drawPose, frameAt, type PoseTrack } from "../lib/pose";
import { labelColor } from "../lib/timeline";
import type { InspectedRegion } from "../lib/regions";
import { occupiedAt, type ZoneDef } from "../lib/zones";
import { formatTime, timeToX, xToTime } from "../lib/timeline";
import { Empty, useWidth } from "./ui";

/** Current playback time; follows playback every animation frame while playing. */
export function useVideoTime(ref: RefObject<HTMLVideoElement | null>, src: string | null): { time: number; duration: number; playing: boolean } {
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    const v = ref.current;
    setTime(0);
    setDuration(0);
    setPlaying(false);
    if (!v) return;
    let raf = 0;
    const tick = () => {
      setTime(v.currentTime);
      if (!v.paused) raf = requestAnimationFrame(tick);
    };
    const onPlay = () => { setPlaying(true); raf = requestAnimationFrame(tick); };
    const onPause = () => { setPlaying(false); cancelAnimationFrame(raf); setTime(v.currentTime); };
    const onTime = () => setTime(v.currentTime);
    const onMeta = () => setDuration(Number.isFinite(v.duration) ? v.duration : 0);
    v.addEventListener("play", onPlay);
    v.addEventListener("pause", onPause);
    v.addEventListener("ended", onPause);
    v.addEventListener("seeked", onTime);
    v.addEventListener("timeupdate", onTime);
    v.addEventListener("loadedmetadata", onMeta);
    v.addEventListener("durationchange", onMeta);
    return () => {
      cancelAnimationFrame(raf);
      v.removeEventListener("play", onPlay);
      v.removeEventListener("pause", onPause);
      v.removeEventListener("ended", onPause);
      v.removeEventListener("seeked", onTime);
      v.removeEventListener("timeupdate", onTime);
      v.removeEventListener("loadedmetadata", onMeta);
      v.removeEventListener("durationchange", onMeta);
    };
  }, [ref, src]);
  return { time, duration, playing };
}

/** Fixed 16:9 slot; the video letterboxes inside it. `overlay` draws on top without taking clicks. */
export function VideoSlot({ videoRef, src, empty, overlay }: { videoRef: RefObject<HTMLVideoElement | null>; src: string | null; empty: string; overlay?: ReactNode }) {
  return (
    <div className="relative aspect-video max-h-[52vh] w-full overflow-hidden rounded-lg border border-line bg-black" data-testid="player">
      {src ? (
        <video ref={videoRef} key={src} src={src} controls preload="metadata" className="absolute inset-0 h-full w-full object-contain" />
      ) : (
        <div className="absolute inset-0 text-white/70"><Empty>{empty}</Empty></div>
      )}
      {src && <Fragment key={src}>{overlay}</Fragment>}
    </div>
  );
}

export type MediaRef = RefObject<HTMLVideoElement | HTMLImageElement | null>;

/** Pixel size of the picture in a <video> or <img>; follows new metadata and new images. */
export function useNaturalSize(media: MediaRef): { w: number; h: number } {
  const [size, setSize] = useState({ w: 0, h: 0 });
  useEffect(() => {
    const el = media.current;
    if (!el) return;
    const read = () => {
      const w = el instanceof HTMLVideoElement ? el.videoWidth : el.naturalWidth;
      const h = el instanceof HTMLVideoElement ? el.videoHeight : el.naturalHeight;
      setSize((cur) => (cur.w === w && cur.h === h ? cur : { w, h }));
    };
    read();
    el.addEventListener("loadedmetadata", read);
    el.addEventListener("load", read);
    const poll = window.setInterval(read, 1000); // a stream may change size without events
    return () => {
      el.removeEventListener("loadedmetadata", read);
      el.removeEventListener("load", read);
      window.clearInterval(poll);
    };
  }, [media]);
  return size;
}

/** Skeletons of the tracked frame nearest to `time`, drawn over the video picture. */
export function PoseOverlay({ videoRef, tracks, time, boxes = [] }: {
  videoRef: MediaRef; tracks: PoseTrack[]; time: number; boxes?: BoxTrack[];
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const videoSize = useNaturalSize(videoRef);
  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    const el = canvas.current;
    const ctx = el?.getContext("2d");
    if (!el || !ctx) return;
    const dpr = window.devicePixelRatio || 1;
    el.width = Math.round(size.w * dpr);
    el.height = Math.round(size.h * dpr);
    ctx.clearRect(0, 0, el.width, el.height);
    const rect = containRect(videoSize.w, videoSize.h, el.width, el.height);
    if (rect.w === 0) return;
    for (const track of tracks) {
      const frame = frameAt(track.frames, time, track.gap * 1.5);
      if (frame) drawPose(ctx, frame, rect, dpr);
    }
    const colors = labelColors(boxes);
    for (const track of boxes) {
      const frame = boxFrameAt(track, time);
      if (frame) drawBoxes(ctx, frame, rect, dpr, colors);
    }
  }, [tracks, boxes, time, size, videoSize]);
  return <canvas ref={canvas} className="pointer-events-none absolute inset-0 h-full w-full" data-testid="pose-overlay" />;
}

export type LaneSpec = { key: string; label: string; title?: string; height?: number; render: (width: number, height: number) => ReactNode };

const STEPS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600];
export const LABEL_W = 132;

/**
 * Lanes share one time axis: x = t / duration * plotWidth. Clicking the ruler or a lane
 * background seeks; children that handle their own pointer events stop propagation.
 */
export function Timeline({ duration, time, onSeek, lanes, empty }: {
  duration: number; time: number; onSeek: (t: number) => void; lanes: LaneSpec[]; empty?: string;
}) {
  const [plotRef, width] = useWidth<HTMLDivElement>();
  const step = STEPS.find((s) => duration <= 0 || (s * width) / duration >= 70) ?? 3600;
  const ticks: number[] = [];
  if (duration > 0) for (let t = 0; t <= duration + 1e-9 && ticks.length < 500; t += step) ticks.push(t);
  const seek = (e: MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    onSeek(xToTime(e.clientX - rect.left, duration, rect.width));
  };
  const px = timeToX(time, duration, width);

  return (
    <div className="grid grid-cols-[132px_minmax(0,1fr)] rounded-lg border border-line bg-panel" data-testid="timeline">
      <div className="h-6 border-r border-b border-line px-2 text-[11px] leading-6 text-muted">{formatTime(time)}</div>
      <div ref={plotRef} className="relative h-6 cursor-pointer border-b border-line" onClick={seek} title="Click to seek">
        <svg width={width} height={24} className="absolute inset-0">
          {ticks.map((t) => {
            const x = timeToX(t, duration, width);
            return (
              <g key={t}>
                <line x1={x} x2={x} y1={16} y2={24} stroke="var(--line)" />
                <text x={x + 3} y={13} fontSize={10} fill="var(--muted)">{step >= 1 ? formatTime(t).replace(/\.00$/, "") : formatTime(t)}</text>
              </g>
            );
          })}
        </svg>
        {duration > 0 && <div className="pointer-events-none absolute top-0 h-6 w-0.5 bg-danger" style={{ left: px - 1 }} />}
      </div>
      {lanes.length === 0 && (
        <div className="col-span-2 h-10 px-3 text-muted"><Empty>{empty ?? "No lanes"}</Empty></div>
      )}
      {lanes.map((lane, i) => {
        const h = lane.height ?? 32;
        const last = i === lanes.length - 1;
        return (
          <div key={lane.key} className="contents">
            <div className={`truncate border-r border-line px-2 text-[11px] text-muted ${last ? "" : "border-b"}`} style={{ height: h, lineHeight: `${h}px` }} title={lane.title ?? lane.label}>
              {lane.label}
            </div>
            <div className={`relative cursor-pointer overflow-hidden border-line ${last ? "" : "border-b"}`} style={{ height: h }} onClick={seek} data-testid={`lane-${lane.key}`}>
              {width > 0 && lane.render(width, h)}
              {duration > 0 && <div className="pointer-events-none absolute top-0 z-10 w-0.5 bg-danger" style={{ left: px - 1, height: h }} />}
            </div>
          </div>
        );
      })}
    </div>
  );
}

/** Zone outlines over the video picture; a zone is filled while something is in it. */
export function ZonesOverlay({ videoRef, zones, occupancy, time }: {
  videoRef: MediaRef; zones: { key: string; zone: ZoneDef }[];
  occupancy: Map<string, [number, number][]>; time: number;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const videoSize = useNaturalSize(videoRef);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const rect = containRect(videoSize.w, videoSize.h, size.w, size.h);
  return (
    <div ref={box} className="pointer-events-none absolute inset-0" data-testid="zones-overlay">
      {rect.w > 0 && (
        <svg className="absolute" style={{ left: rect.x, top: rect.y }} width={rect.w} height={rect.h}>
          {zones.map(({ key, zone }) => {
            const color = labelColor(zone.id);
            const active = occupiedAt(occupancy.get(key), time);
            const [lx, ly] = zone.polygon[0] ?? [0, 0];
            return (
              <g key={key} data-active={active}>
                <polygon points={zone.polygon.map(([x, y]) => `${x * rect.w},${y * rect.h}`).join(" ")}
                  fill={color} fillOpacity={active ? 0.35 : 0} stroke={color} strokeWidth={active ? 3 : 2} />
                <text x={lx * rect.w + 4} y={ly * rect.h - 6} fontSize={13} fill="#fff" stroke="#000" strokeWidth={3} paintOrder="stroke">{zone.id}</text>
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}

/** Rectangles nodes inspect (e.g. Continuous windows), dashed, labelled by node. */
export function RegionsOverlay({ videoRef, regions }: { videoRef: MediaRef; regions: InspectedRegion[] }) {
  const box = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const videoSize = useNaturalSize(videoRef);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const rect = containRect(videoSize.w, videoSize.h, size.w, size.h);
  return (
    <div ref={box} className="pointer-events-none absolute inset-0" data-testid="regions-overlay">
      {rect.w > 0 && (
        <svg className="absolute" style={{ left: rect.x, top: rect.y }} width={rect.w} height={rect.h}>
          {regions.map((r) => {
            const color = labelColor(r.nodeId);
            const top = r.y * rect.h;
            return (
              <g key={r.key} data-testid="region-box">
                <rect x={r.x * rect.w + 1} y={top + 1} width={Math.max(0, r.width * rect.w - 2)} height={Math.max(0, r.height * rect.h - 2)}
                  fill="none" stroke={color} strokeWidth={2} strokeDasharray="8 5" />
                <text x={r.x * rect.w + 6} y={top + (top > 18 ? -6 : 16)} fontSize={13} fill="#fff" stroke="#000" strokeWidth={3} paintOrder="stroke">{r.label}</text>
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}
