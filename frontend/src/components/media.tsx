// Video player slot and a time-aligned timeline with lanes and a playhead.
import { useEffect, useState, type MouseEvent, type ReactNode, type RefObject } from "react";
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

/** Fixed 16:9 slot; the video letterboxes inside it. */
export function VideoSlot({ videoRef, src, empty }: { videoRef: RefObject<HTMLVideoElement | null>; src: string | null; empty: string }) {
  return (
    <div className="relative aspect-video max-h-[52vh] w-full overflow-hidden rounded-lg border border-line bg-black" data-testid="player">
      {src ? (
        <video ref={videoRef} key={src} src={src} controls preload="metadata" className="absolute inset-0 h-full w-full object-contain" />
      ) : (
        <div className="absolute inset-0 text-white/70"><Empty>{empty}</Empty></div>
      )}
    </div>
  );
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
