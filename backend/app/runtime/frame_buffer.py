"""Thread-safe rolling buffer of recent frames for one camera.

The acquisition thread appends; the tick thread reads windows. ``append`` is
O(1) and never waits on a reader for longer than a list copy, so slow inference
cannot stall acquisition.

Memory: frames are stored raw. 1080p BGR is about 6.2 MB per frame, so the
default bound (240 frames) is about 1.5 GB. The 30 s evidence buffer from the
spec belongs in a separate, encoded buffer (F6), not here.
"""

import threading
from collections import deque

import numpy as np

from app.platform.types import Clip, Frame


class FrameBuffer:
    def __init__(self, camera_id: str, *, max_seconds: float = 4.0, max_frames: int = 240) -> None:
        if max_seconds <= 0 or max_frames <= 0:
            raise ValueError("max_seconds and max_frames must be positive")
        self.camera_id = camera_id
        self.max_seconds = max_seconds
        self._frames: deque[Frame] = deque(maxlen=max_frames)
        self._lock = threading.Lock()
        self.frames_in = 0

    def append(self, frame: Frame) -> None:
        if frame.camera_id != self.camera_id:
            raise ValueError(f"frame from {frame.camera_id!r} sent to buffer {self.camera_id!r}")
        with self._lock:
            if self._frames and frame.ts <= self._frames[-1].ts:
                raise ValueError(f"frame ts {frame.ts} is not after {self._frames[-1].ts}")
            if frame.image.base is not None:  # a view: the caller could still write through it
                frame = Frame(frame.camera_id, frame.seq, frame.ts, frame.image.copy(),
                              frame.session)
            frame.image.flags.writeable = False
            self._frames.append(frame)
            self.frames_in += 1
            while frame.ts - self._frames[0].ts > self.max_seconds:
                self._frames.popleft()

    def set_limits(self, max_seconds: float, max_frames: int) -> None:
        """Keep up to ``max_seconds`` / ``max_frames`` from now on; shrinking drops the oldest
        frames at once."""
        if max_seconds <= 0 or max_frames <= 0:
            raise ValueError("max_seconds and max_frames must be positive")
        with self._lock:
            self.max_seconds = max_seconds
            if self._frames.maxlen != max_frames:
                self._frames = deque(self._frames, maxlen=max_frames)  # keeps the newest
            while self._frames and self._frames[-1].ts - self._frames[0].ts > max_seconds:
                self._frames.popleft()

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()

    def latest_ts(self) -> float | None:
        with self._lock:
            return self._frames[-1].ts if self._frames else None

    def latest(self) -> Frame | None:
        """The newest frame (read-only image), e.g. for a live view."""
        with self._lock:
            return self._frames[-1] if self._frames else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)

    def window(self, seconds: float, *, end_ts: float | None = None,
               sample_fps: float | None = None, after_ts: float | None = None) -> Clip | None:
        """Frames with ``end_ts - seconds < ts <= end_ts``, optionally thinned to ``sample_fps``.

        ``end_ts`` defaults to the newest frame. Returns None when no frame falls
        in the window. Only frames already received are used. Frames of an older source
        session than the newest frame in the window (before a reconnect) are left out, and
        with ``after_ts`` the frames at or before it too (a reader that started later).
        """
        with self._lock:
            if not self._frames:
                return None
            end = self._frames[-1].ts if end_ts is None else end_ts
            start = end - seconds if after_ts is None else max(end - seconds, after_ts)
            selected = [f for f in self._frames if start < f.ts <= end]
        if selected and selected[0].session != selected[-1].session:
            selected = [f for f in selected if f.session == selected[-1].session]
        if sample_fps is not None:
            selected = _thin(selected, 1.0 / sample_fps)
        if not selected:
            return None
        return Clip(
            camera_id=self.camera_id,
            frames=np.stack([f.image for f in selected]),
            timestamps=np.array([f.ts for f in selected], dtype=np.float64),
            session=selected[-1].session,
        )


def _thin(frames: list[Frame], period: float) -> list[Frame]:
    """Keep frames at least ``period`` apart, anchored on the newest frame."""
    kept: list[Frame] = []
    for frame in reversed(frames):
        if not kept or kept[-1].ts - frame.ts >= period * 0.999:
            kept.append(frame)
    kept.reverse()
    return kept
