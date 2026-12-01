"""Drive an engine from a frame source.

``OfflineRunner`` replays a source as fast as possible and ticks on the source
clock, so the same video gives the same result every run (benchmarks, CLI).

``LiveRunner`` uses two threads. The acquisition thread reads the source into
the buffer and never waits on inference. The tick thread wakes every stride and
ticks on the newest buffered timestamp. When a tick overruns, the missed ticks
are dropped rather than queued.
"""

import logging
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from app.platform.engine import Engine, TickResult
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.sources import FrameSource

log = logging.getLogger(__name__)

TickCallback = Callable[[TickResult], None]


@dataclass(slots=True)
class RunStats:
    frames: int = 0
    ticks: int = 0
    ticks_with_failures: int = 0
    ticks_dropped: int = 0
    ticks_without_new_frames: int = 0
    tick_ms: deque[float] = field(default_factory=lambda: deque(maxlen=1000))
    error: str | None = None

    def summary(self) -> dict[str, float | int | str | None]:
        latencies = sorted(self.tick_ms.copy())  # copy is atomic; another thread may append
        return {
            "frames": self.frames,
            "ticks": self.ticks,
            "ticks_with_failures": self.ticks_with_failures,
            "ticks_dropped": self.ticks_dropped,
            "ticks_without_new_frames": self.ticks_without_new_frames,
            "tick_ms_p50": round(statistics.median(latencies), 2) if latencies else None,
            "tick_ms_max": round(latencies[-1], 2) if latencies else None,
            "error": self.error,
        }


def _record(stats: RunStats, result: TickResult) -> None:
    stats.ticks += 1
    stats.tick_ms.append(result.duration_ms)
    if result.failed:
        stats.ticks_with_failures += 1


class OfflineRunner:
    def __init__(self, source: FrameSource, buffer: FrameBuffer, engine: Engine,
                 *, stride_s: float = 0.5, on_tick: TickCallback | None = None,
                 cancel: threading.Event | None = None) -> None:
        """``cancel``: when set, the replay stops after the current frame."""
        if stride_s <= 0:
            raise ValueError("stride_s must be positive")
        self.source, self.buffer, self.engine = source, buffer, engine
        self.stride_s = stride_s
        self.on_tick = on_tick
        self.cancel = cancel
        self.stats = RunStats()

    def run(self) -> RunStats:
        self.source.open()
        try:
            next_tick: float | None = None
            last_tick: float | None = None
            last_ts: float | None = None
            while (frame := self.source.read()) is not None:
                if self.cancel is not None and self.cancel.is_set():
                    return self.stats
                self.buffer.append(frame)
                self.stats.frames += 1
                last_ts = frame.ts
                if next_tick is None:
                    next_tick = frame.ts + self.stride_s
                while frame.ts >= next_tick:
                    self._tick(next_tick)
                    last_tick = next_tick
                    next_tick += self.stride_s
            if last_ts is not None and (last_tick is None or last_ts > last_tick):
                self._tick(last_ts)  # evaluate the tail after the last full stride
        finally:
            self.source.close()
        return self.stats

    def _tick(self, tick_ts: float) -> None:
        result = self.engine.tick(tick_ts)
        _record(self.stats, result)
        if self.on_tick:
            self.on_tick(result)


class LiveRunner:
    def __init__(self, source: FrameSource, buffer: FrameBuffer, engine: Engine,
                 *, stride_s: float = 0.5, pace_to_source: bool = True,
                 on_tick: TickCallback | None = None) -> None:
        """``pace_to_source`` holds each frame until its timestamp is due, so a file plays
        like a camera. A live camera is already paced, so it costs nothing there."""
        if stride_s <= 0:
            raise ValueError("stride_s must be positive")
        self.source, self.buffer, self.engine = source, buffer, engine
        self.stride_s = stride_s
        self.pace_to_source = pace_to_source
        self.on_tick = on_tick
        self.stats = RunStats()
        self._stop = threading.Event()
        self._source_done = threading.Event()
        self._threads: list[threading.Thread] = []

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    @property
    def source_finished(self) -> bool:
        return self._source_done.is_set()

    def start(self) -> None:
        if self.running:
            raise RuntimeError("runner already started")
        self._stop.clear()
        self._source_done.clear()
        self.stats = RunStats()
        self.buffer.clear()
        self.engine.reset_state()
        self.source.open()
        self._threads = [
            threading.Thread(target=self._acquire, name="vi-acquire", daemon=True),
            threading.Thread(target=self._tick_loop, name="vi-tick", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def stop(self, timeout: float = 5.0) -> RunStats:
        """Stop both threads. The acquisition thread closes the source itself, so a
        source is never closed while a read is in progress. A source that can wait (a
        camera reconnecting) is interrupted so the thread ends promptly."""
        self._stop.set()
        interrupt = getattr(self.source, "interrupt", None)
        if callable(interrupt):
            interrupt()
        for thread in self._threads:
            thread.join(timeout)
            if thread.is_alive():
                log.warning("thread %s did not stop within %.1fs", thread.name, timeout)
        return self.stats

    def wait_for_source(self, timeout: float | None = None) -> bool:
        return self._source_done.wait(timeout)

    def _acquire(self) -> None:
        started_wall: float | None = None
        first_ts = 0.0
        try:
            while not self._stop.is_set():
                frame = self.source.read()
                if frame is None:
                    break
                if self.pace_to_source:
                    if started_wall is None:
                        started_wall, first_ts = time.monotonic(), frame.ts
                    delay = started_wall + (frame.ts - first_ts) - time.monotonic()
                    if delay > 0 and self._stop.wait(delay):
                        break
                self.buffer.append(frame)
                self.stats.frames += 1
        except Exception as exc:
            log.exception("acquisition failed")
            self.stats.error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                self.source.close()
            except Exception:
                log.exception("closing the source failed")
            finally:
                self._source_done.set()  # always: the live manager restarts on it

    def _tick_loop(self) -> None:
        next_wake = time.monotonic() + self.stride_s
        last_tick_ts: float | None = None
        while not self._stop.wait(max(0.0, next_wake - time.monotonic())):
            tick_ts = self.buffer.latest_ts()
            if tick_ts is None or tick_ts == last_tick_ts:
                self.stats.ticks_without_new_frames += 1
            else:
                last_tick_ts = tick_ts
                try:
                    result = self.engine.tick(tick_ts)
                    _record(self.stats, result)
                    if self.on_tick:
                        self.on_tick(result)
                except Exception as exc:  # node errors are caught by the engine
                    log.exception("tick failed")
                    self.stats.error = f"{type(exc).__name__}: {exc}"
            next_wake += self.stride_s
            now = time.monotonic()
            if now > next_wake:
                missed = int((now - next_wake) // self.stride_s) + 1
                self.stats.ticks_dropped += missed
                next_wake += missed * self.stride_s
