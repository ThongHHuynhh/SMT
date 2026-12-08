"""Frame sources: where frames come from. Recorded videos and live cameras."""

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from app.platform.types import Frame


class SourceError(RuntimeError):
    pass


class FrameSource(Protocol):
    camera_id: str

    @property
    def nominal_fps(self) -> float: ...

    def open(self) -> None: ...

    def read(self) -> Frame | None:
        """Next frame, or None at the end of the stream."""
        ...

    def close(self) -> None: ...


class VideoFileSource:
    """A recorded video. Timestamps are seconds from the file start (frame index / fps).

    Variable-frame-rate files get evenly spaced timestamps. On ``loop`` the
    timestamps keep increasing, but the picture jumps back to the first frame.
    """

    def __init__(self, path: str | Path, *, camera_id: str = "cam0", fps: float | None = None,
                 max_side: int | None = None, loop: bool = False) -> None:
        self.path = Path(path)
        self.camera_id = camera_id
        self._fps_override = fps
        self._max_side = max_side
        self._loop = loop
        self._cap: cv2.VideoCapture | None = None
        self._fps = 0.0
        self._seq = 0

    @property
    def nominal_fps(self) -> float:
        return self._fps

    def open(self) -> None:
        if not self.path.is_file():
            raise SourceError(f"video file not found: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise SourceError(f"cannot decode video file: {self.path}")
        fps = self._fps_override or float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0:
            cap.release()
            raise SourceError(f"{self.path} reports no frame rate; pass fps explicitly")
        self._cap, self._fps, self._seq = cap, fps, 0

    def read(self) -> Frame | None:
        if self._cap is None:
            raise SourceError("source is not open")
        ok, image = self._cap.read()
        if not ok and self._loop and self._seq > 0:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, image = self._cap.read()
        if not ok:
            return None
        frame = Frame(self.camera_id, self._seq, self._seq / self._fps, self._resize(image))
        self._seq += 1
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _resize(self, image: np.ndarray) -> np.ndarray:
        if self._max_side is None or max(image.shape[:2]) <= self._max_side:
            return image
        scale = self._max_side / max(image.shape[:2])
        size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


log = logging.getLogger(__name__)


@dataclass(slots=True)
class CameraStatus:
    connected: bool | None = None  # None until the first open attempt
    frames: int = 0
    reconnects: int = 0
    last_error: str | None = None
    since: float | None = None  # wall time of the last connect or disconnect


@dataclass(frozen=True, slots=True)
class CameraChange:
    connected: bool
    at: float  # wall time
    error: str | None
    reconnects: int


OPEN_TIMEOUT_MS = 5000  # stream URLs: give up opening after this long
READ_TIMEOUT_MS = 5000  # stream URLs: a read stalled this long counts as lost
MAX_CHANGES = 100


class CameraSource:
    """A live camera: a USB index ("0") or a stream URL (rtsp://, http://), or a video file
    played at its own speed (for testing a station without a camera).

    The camera never "ends": when it fails to open or to deliver frames, ``read``
    reconnects with growing waits (1 s up to ``max_backoff_s``) until it works again or
    ``interrupt`` is called. Opening happens inside ``read`` (the acquisition thread),
    never in the caller of ``open``. Stream URLs get open and read timeouts.

    Frame times follow a steady clock anchored to wall time: they never go backwards
    when the wall clock is corrected backwards (they re-anchor only forwards). All frames
    keep the first frame's size, so a camera that comes back at another resolution does
    not break windows. Each connect and disconnect is recorded for ``drain_changes``.
    """

    def __init__(self, source: str, *, camera_id: str = "cam0", max_side: int | None = None,
                 max_backoff_s: float = 10.0, session_prefix: str = "") -> None:
        self.source = source.strip()
        self.camera_id = camera_id
        # Frames carry a source session that changes on every (re)connect, so nothing taken
        # before a reconnect is mixed with frames after it.
        self.session_prefix = session_prefix
        self._connects = 0
        self._max_side = max_side
        self._max_backoff_s = max_backoff_s
        self._cap: cv2.VideoCapture | None = None
        self._fps = 0.0
        self._seq = 0
        self._last_ts = 0.0
        self._anchor: tuple[float, float] | None = None  # (wall, monotonic) at the anchor
        self._shape: tuple[int, int] | None = None  # (height, width) of every frame out
        self._backoff = 1.0
        self._interrupted = threading.Event()
        self._file_clock: tuple[float, int] | None = None  # (monotonic start, frame index)
        self.is_file = Path(self.source).is_file()
        self.status = CameraStatus()
        self._changes: deque[CameraChange] = deque(maxlen=MAX_CHANGES)
        self._changes_lock = threading.Lock()

    @property
    def nominal_fps(self) -> float:
        return self._fps

    @property
    def session(self) -> str:
        """Changes on every connect: ``<prefix><camera>#<connects>``."""
        return f"{self.session_prefix}{self.camera_id}#{self._connects}"

    def open(self) -> None:
        """Arm the source. The camera itself opens on the first ``read``."""
        self._interrupted.clear()

    def interrupt(self) -> None:
        """Stop waiting: ``read`` returns None as soon as possible."""
        self._interrupted.set()

    def drain_changes(self) -> list[CameraChange]:
        with self._changes_lock:
            out = list(self._changes)
            self._changes.clear()
        return out

    def read(self) -> Frame | None:
        while not self._interrupted.is_set():
            if self._cap is None and not self._connect():
                self._wait_backoff()
                continue
            assert self._cap is not None
            ok, image = self._cap.read()
            if not ok and self.is_file:  # a file plays as an endless camera
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._file_clock = None
                ok, image = self._cap.read()
            if not ok or image is None:
                self._lost("no frame from camera")
                self._wait_backoff()
                continue
            self._backoff = 1.0  # a usable frame: the next failure starts with short waits
            if self.is_file:
                self._pace_file()
            self._seq += 1
            self.status.frames += 1
            return Frame(self.camera_id, self._seq, self._next_ts(), self._shaped(image),
                         self.session)
        return None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self.status.connected:
            self.status.connected = False

    def _wait_backoff(self) -> None:
        self._interrupted.wait(self._backoff)
        self._backoff = min(self._backoff * 2, self._max_backoff_s)

    def _next_ts(self) -> float:
        wall, mono = time.time(), time.monotonic()
        if self._anchor is None:
            self._anchor = (wall, mono)
        ts = self._anchor[0] + (mono - self._anchor[1])
        if wall > ts + 1.0:  # the wall clock moved forwards: follow it
            self._anchor, ts = (wall, mono), wall
        self._last_ts = max(ts, self._last_ts + 1e-6)
        return self._last_ts

    def _open_capture(self) -> cv2.VideoCapture:
        if self.source.isdigit():
            return cv2.VideoCapture(int(self.source))
        if self.is_file:
            return cv2.VideoCapture(self.source)
        return cv2.VideoCapture(self.source, cv2.CAP_FFMPEG,
                                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                                 cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS])

    def _connect(self) -> bool:
        cap = self._open_capture()
        if not cap.isOpened():
            cap.release()
            self._lost(f"cannot open camera {self.source!r}")
            return False
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._cap, self._fps = cap, fps if math.isfinite(fps) and fps > 0 else 30.0
        self._connects += 1
        self._file_clock = None
        if not self.status.connected:
            first = self.status.connected is None
            if not first:
                self.status.reconnects += 1
            self.status.connected, self.status.since = True, time.time()
            self.status.last_error = None
            if not first:
                self._record(True)
            log.info("camera %s connected (%s)", self.camera_id, self.source)
        return True

    def _lost(self, reason: str) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self.status.connected is not False or self.status.last_error != reason:
            log.warning("camera %s: %s", self.camera_id, reason)
        was = self.status.connected
        self.status.connected, self.status.last_error = False, reason
        if was is not False:  # connected, or never connected yet: worth an event
            self.status.since = time.time()
            self._record(False)

    def _record(self, connected: bool) -> None:
        with self._changes_lock:
            self._changes.append(CameraChange(connected, time.time(), self.status.last_error,
                                              self.status.reconnects))

    def _pace_file(self) -> None:
        """Hold each file frame until its time, so a file plays like a camera."""
        assert self._cap is not None
        index = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))
        if self._file_clock is None:
            self._file_clock = (time.monotonic(), index)
        start, first = self._file_clock
        self._interrupted.wait(max(0.0, start + (index - first) / self._fps - time.monotonic()))

    def _shaped(self, image: np.ndarray) -> np.ndarray:
        """Downscale to max_side, then keep every frame at the first frame's size."""
        if self._max_side is not None and max(image.shape[:2]) > self._max_side:
            scale = self._max_side / max(image.shape[:2])
            size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        if self._shape is None:
            self._shape = (image.shape[0], image.shape[1])
        elif image.shape[:2] != self._shape:
            log.warning("camera %s: frame size changed to %s; scaling to %s", self.camera_id,
                        image.shape[:2], self._shape)
            image = cv2.resize(image, (self._shape[1], self._shape[0]),
                               interpolation=cv2.INTER_AREA)
        return image
