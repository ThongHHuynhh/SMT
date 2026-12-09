"""Drive one engine from several cameras of one station.

``StationRunner`` (live) runs one acquisition thread per camera it reads itself, each with its
own buffer, reconnect loop and source session, and one tick thread. A feed without a source
reads a camera someone else fills (a camera hub view): no thread here, only its frames. A
camera that fails, stalls or whose capture backend throws never stops the others: its thread
logs, waits and reads again, and its branch of the graph skips while it has no frames. Ticks
run every stride on the newest frame time of any camera (the station clock: every live camera
stamps frames on the same steady wall clock).

``OfflineStationRunner`` replays several recordings on one station timeline: each file's
frame times plus an explicit ``offset_s`` (the recording's start on the timeline), merged in
time order, ticked on that timeline. The same files and offsets give the same result.
"""

import heapq
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.platform.engine import Engine, TickResult
from app.platform.types import Frame
from app.runtime.runner import RunStats, _record
from app.runtime.sources import FrameSource

log = logging.getLogger(__name__)

TickCallback = Callable[[TickResult], None]
RETRY_S = 1.0  # wait before reading again after a capture backend error


@dataclass(slots=True)
class CameraFeed:
    camera_id: str
    source: FrameSource | None  # None: the buffer is filled elsewhere (a camera hub view)
    buffer: Any  # FrameBuffer, or a CameraView when ``source`` is None
    offset_s: float = 0.0  # recorded files only: where the file starts on the station timeline
    frames: int = 0
    errors: int = 0
    last_error: str | None = None
    finished: bool = False


class StationRunner:
    def __init__(self, feeds: list[CameraFeed], engine: Engine, *, stride_s: float = 0.5,
                 on_tick: TickCallback | None = None) -> None:
        if stride_s <= 0:
            raise ValueError("stride_s must be positive")
        if not feeds or len({f.camera_id for f in feeds}) != len(feeds):
            raise ValueError("give each camera once")
        self.feeds, self.engine, self.stride_s, self.on_tick = feeds, engine, stride_s, on_tick
        self.stats = RunStats()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._acquirers: list[threading.Thread] = []

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    @property
    def source_finished(self) -> bool:
        """Every camera thread ended on its own (not by stop): the run needs a restart."""
        return bool(self._acquirers) and not self._stop.is_set() and \
            all(not t.is_alive() for t in self._acquirers)

    def start(self) -> None:
        if self.running:
            raise RuntimeError("runner already started")
        self._stop.clear()
        self.stats = RunStats()
        self.engine.reset_state()
        for feed in self.feeds:
            feed.buffer.clear()  # a hub view: only frames from now on
            feed.finished, feed.frames, feed.errors, feed.last_error = False, 0, 0, None
            if feed.source is not None:
                feed.source.open()
        self._acquirers = [threading.Thread(target=self._acquire, args=(feed,),
                                            name=f"vi-acquire-{feed.camera_id}", daemon=True)
                           for feed in self.feeds if feed.source is not None]
        self._threads = [*self._acquirers,
                         threading.Thread(target=self._tick_loop, name="vi-tick", daemon=True)]
        for thread in self._threads:
            thread.start()

    def stop(self, timeout: float = 5.0) -> RunStats:
        self._stop.set()
        for feed in self.feeds:
            interrupt = getattr(feed.source, "interrupt", None)
            if callable(interrupt):
                interrupt()
        for thread in self._threads:
            thread.join(timeout)
            if thread.is_alive():
                log.warning("thread %s did not stop within %.1fs", thread.name, timeout)
        self._count_frames()
        return self.stats

    @staticmethod
    def _frames(feed: CameraFeed) -> int:
        return feed.frames if feed.source is not None else int(getattr(feed.buffer, "frames", 0))

    def _count_frames(self) -> None:
        self.stats.frames = sum(self._frames(feed) for feed in self.feeds)

    def cameras(self) -> list[dict[str, Any]]:
        """Health per camera: connection, frames, errors, last frame age, session."""
        now = time.time()
        out = []
        for feed in self.feeds:
            own = feed.source is not None
            camera = feed.source if own else feed.buffer  # a hub view tells its camera's state
            status = getattr(camera, "status", None)
            latest = feed.buffer.latest()
            out.append({
                "id": feed.camera_id,
                "connected": bool(getattr(status, "connected", None)) and not feed.finished,
                "frames": self._frames(feed), "reconnects": getattr(status, "reconnects", 0),
                "error": (feed.last_error if own else getattr(camera, "backend_error", None))
                or getattr(status, "last_error", None),
                "fps": round(float(getattr(camera, "nominal_fps", 0.0)), 2),
                "last_frame_age_s": None if latest is None else round(max(0.0, now - latest.ts), 3),
                "session": None if latest is None else latest.session,
                "backend_errors": feed.errors if own else getattr(camera, "backend_errors", 0)})
        return out

    def _acquire(self, feed: CameraFeed) -> None:
        assert feed.source is not None
        try:
            while not self._stop.is_set():
                try:
                    frame = feed.source.read()
                except Exception as exc:  # the capture backend threw: this camera only
                    feed.errors += 1
                    feed.last_error = f"{type(exc).__name__}: {exc}"
                    log.exception("camera %s: capture failed", feed.camera_id)
                    try:
                        feed.source.close()  # reopened by the next read
                    except Exception:
                        log.exception("camera %s: close failed", feed.camera_id)
                    if self._stop.wait(RETRY_S):
                        break
                    continue
                if frame is None:
                    break
                try:
                    feed.buffer.append(frame)
                except ValueError as exc:  # time went backwards: skip the frame
                    feed.last_error = str(exc)
                    continue
                feed.frames += 1
        finally:
            feed.finished = True
            try:
                feed.source.close()
            except Exception:
                log.exception("closing camera %s failed", feed.camera_id)

    def _newest(self) -> float | None:
        times = [ts for feed in self.feeds if (ts := feed.buffer.latest_ts()) is not None]
        return max(times) if times else None

    def _tick_loop(self) -> None:
        next_wake = time.monotonic() + self.stride_s
        last_tick_ts: float | None = None
        while not self._stop.wait(max(0.0, next_wake - time.monotonic())):
            self._count_frames()
            tick_ts = self._newest()
            if tick_ts is None or tick_ts == last_tick_ts:
                self.stats.ticks_without_new_frames += 1
            else:
                last_tick_ts = tick_ts
                try:
                    result = self.engine.tick(tick_ts)
                    _record(self.stats, result)
                    if self.on_tick:
                        self.on_tick(result)
                except Exception as exc:
                    log.exception("tick failed")
                    self.stats.error = f"{type(exc).__name__}: {exc}"
            next_wake += self.stride_s
            now = time.monotonic()
            if now > next_wake:
                missed = int((now - next_wake) // self.stride_s) + 1
                self.stats.ticks_dropped += missed
                next_wake += missed * self.stride_s


class OfflineStationRunner:
    """Recordings of one station replayed on one timeline, as fast as possible."""

    def __init__(self, feeds: list[CameraFeed], engine: Engine, *, stride_s: float = 0.5,
                 on_tick: TickCallback | None = None,
                 cancel: threading.Event | None = None) -> None:
        if stride_s <= 0:
            raise ValueError("stride_s must be positive")
        if not feeds or len({f.camera_id for f in feeds}) != len(feeds):
            raise ValueError("give each camera once")
        self.feeds, self.engine, self.stride_s = feeds, engine, stride_s
        self.on_tick, self.cancel = on_tick, cancel
        self.stats = RunStats()

    def _shifted(self, feed: CameraFeed) -> Frame | None:
        assert feed.source is not None
        frame = feed.source.read()
        if frame is None:
            return None
        return Frame(feed.camera_id, frame.seq, frame.ts + feed.offset_s, frame.image,
                     frame.session or f"{feed.camera_id}@file")

    def run(self) -> RunStats:
        for feed in self.feeds:
            assert feed.source is not None, "a recording plays from its own source"
            feed.source.open()
        try:
            heap: list[tuple[float, int, Frame]] = []
            for index, feed in enumerate(self.feeds):
                if (frame := self._shifted(feed)) is not None:
                    heapq.heappush(heap, (frame.ts, index, frame))
            next_tick: float | None = None
            last_tick: float | None = None
            last_ts: float | None = None
            while heap:
                if self.cancel is not None and self.cancel.is_set():
                    return self.stats
                ts, index, frame = heapq.heappop(heap)
                feed = self.feeds[index]
                if next_tick is None:
                    next_tick = ts + self.stride_s
                while ts > next_tick:  # every frame up to the tick time is in first
                    self._tick(next_tick)
                    last_tick = next_tick
                    next_tick += self.stride_s
                feed.buffer.append(frame)
                feed.frames += 1
                self.stats.frames += 1
                last_ts = ts
                if (nxt := self._shifted(feed)) is not None:
                    heapq.heappush(heap, (nxt.ts, index, nxt))
            if last_ts is not None and (last_tick is None or last_ts > last_tick):
                self._tick(last_ts)
        finally:
            for feed in self.feeds:
                if feed.source is not None:
                    feed.source.close()
        return self.stats

    def _tick(self, tick_ts: float) -> None:
        result = self.engine.tick(tick_ts)
        _record(self.stats, result)
        if self.on_tick:
            self.on_tick(result)
