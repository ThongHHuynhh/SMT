"""Cameras this PC has open: the camera hub, owned by the Cameras page.

Only the hub opens and closes camera devices. Each open camera has one acquisition thread
reading it into one frame buffer; Live and the editor's test run read that buffer through
views of their own (``CameraView``: their camera id, their source session, and only frames
newer than their start). So the editor's run and Live are separate engines on the same
pictures, and neither opens a device:

- Cameras → Open / Close opens or closes one. Close is refused while Live or an editor run
  uses the camera: stop that first.
- Live opens the cameras its deployed workflow needs when it starts (``lease`` with
  ``open_closed``) and leaves them open when it stops.
- The editor's run reads only cameras that are open.

A camera's buffer keeps as many seconds as its most demanding user needs (at least
DEFAULT_SECONDS). A camera that drops keeps reconnecting (``CameraSource``) until it is
closed; a capture backend that throws is closed and read again after RETRY_S. Nothing is
stored: after a server restart every camera is closed until Open or Live opens it.
"""

import itertools
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from app.platform.types import Clip, Frame
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.sources import CameraChange, CameraSource, CameraStatus

log = logging.getLogger(__name__)

DEFAULT_SECONDS = 4.0  # buffer of a camera nobody reads yet
MAX_BUFFER_FPS = 60  # buffer frame cap = seconds x this, bounding memory
RETRY_S = 1.0  # wait before reading again after a capture backend error
STOP_TIMEOUT_S = 8.0  # a stream read can block up to its 5 s read timeout
MAX_OPEN = 16  # cameras open at once (each holds a thread, a connection and a buffer)
USERS = ("live", "editor")  # who reads cameras, in the order a refusal names them
USER_TEXT = {"live": "Live: stop Live first", "editor": "the editor's test run: stop it first"}


class CameraHubError(RuntimeError):
    pass


class CameraClosed(CameraHubError):
    """The camera is not open, and the caller may not open it."""


class CameraBusy(CameraHubError):
    """In use (Close refused), or still closing (Open refused)."""


def valid_source(value: str) -> str:
    """A camera source as one text per device: a USB index ("0", never "00"), an
    rtsp:// or http(s):// stream, or video:<id>."""
    value = value.strip()
    if value.isdigit():
        return str(int(value))
    if value.startswith(("rtsp://", "rtsps://", "http://", "https://", "video:")):
        return value
    raise ValueError("use a camera index, an rtsp:// or http(s):// URL, or video:<id>")


def _frames_for(seconds: float) -> int:
    return int(seconds * MAX_BUFFER_FPS) + 10


@dataclass(eq=False, slots=True)
class _Lease:
    user: str
    seconds: float


@dataclass(eq=False)
class _Open:
    source: str  # as asked for: "0", an rtsp:// address, video:<id>
    camera: CameraSource
    buffer: FrameBuffer
    max_side: int | None
    opened_at: float  # wall time
    stop: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    leases: dict[int, _Lease] = field(default_factory=dict)
    closing: bool = False
    backend_errors: int = 0
    backend_error: str | None = None


class CameraView:
    """One user's reading of an open camera (a ``FrameReader``). Frames come out with this
    view's camera id and ``session_prefix`` in front of the camera's session; after
    ``clear`` only newer frames are seen. ``release`` ends the use (the camera stays open)."""

    def __init__(self, hub: "CameraHub", entry: _Open, lease_id: int, camera_id: str,
                 session_prefix: str) -> None:
        self._hub, self._entry, self._lease_id = hub, entry, lease_id
        self.camera_id = camera_id
        self._prefix = session_prefix
        self._floor: float | None = None
        self._start_frames = entry.buffer.frames_in
        self.opened_now = False  # this view's lease opened the camera

    @property
    def device(self) -> str:
        """The camera as the hub knows it: "0", an rtsp:// address, video:<id>."""
        return self._entry.source

    @property
    def source(self) -> str:
        """What is opened (a video's file path), as in camera events."""
        return self._entry.camera.source

    @property
    def max_seconds(self) -> float:
        return self._entry.buffer.max_seconds

    @property
    def status(self) -> CameraStatus:
        return self._entry.camera.status

    @property
    def nominal_fps(self) -> float:
        return self._entry.camera.nominal_fps

    @property
    def frames(self) -> int:
        """Frames the camera gave since this view started or was cleared."""
        return max(0, self._entry.buffer.frames_in - self._start_frames)

    @property
    def backend_errors(self) -> int:
        return self._entry.backend_errors

    @property
    def backend_error(self) -> str | None:
        return self._entry.backend_error

    def window(self, seconds: float, *, end_ts: float | None = None,
               sample_fps: float | None = None) -> Clip | None:
        clip = self._entry.buffer.window(seconds, end_ts=end_ts, sample_fps=sample_fps,
                                         after_ts=self._floor)
        if clip is None:
            return None
        return replace(clip, camera_id=self.camera_id, session=self._prefix + clip.session)

    def latest(self) -> Frame | None:
        frame = self._entry.buffer.latest()
        if frame is None or (self._floor is not None and frame.ts <= self._floor):
            return None
        return replace(frame, camera_id=self.camera_id, session=self._prefix + frame.session)

    def latest_ts(self) -> float | None:
        frame = self.latest()
        return None if frame is None else frame.ts

    def clear(self) -> None:
        """From now on, only frames newer than the newest one now."""
        self._floor = self._entry.buffer.latest_ts()
        self._start_frames = self._entry.buffer.frames_in

    def drain_changes(self) -> list[CameraChange]:
        """The camera's drops and returns since the last call (one reader should take them:
        Live, which stores them as events)."""
        return self._entry.camera.drain_changes()

    def release(self) -> None:
        self._hub._release(self._entry, self._lease_id)


class CameraHub:
    def __init__(self, video_path: Callable[[str], Path]) -> None:
        self._video_path = video_path  # video id -> file (raises LookupError when missing)
        self._lock = threading.Lock()
        self._open: dict[str, _Open] = {}
        self._ids = itertools.count(1)

    # --- open and close ------------------------------------------------------------------

    def open(self, source: str, *, max_side: int | None = 960) -> None:
        """Open a camera (nothing happens when it is open already: its size stays)."""
        source = valid_source(source)
        with self._lock:
            self._open_locked(source, max_side)

    def close(self, source: str) -> None:
        """Close a camera; refused (CameraBusy) while someone reads it."""
        source = valid_source(source)
        with self._lock:
            entry = self._open.get(source)
            if entry is None:
                return
            users = {lease.user for lease in entry.leases.values()}
            if users:
                named = [USER_TEXT.get(u, u) for u in sorted(users, key=_user_order)]
                raise CameraBusy(f"camera {source} is used by {'; '.join(named)}")
            entry.closing = True
        self._stop(entry)

    def close_all(self) -> None:
        """Server shutdown: close every camera, used or not."""
        with self._lock:
            entries = list(self._open.values())
            for entry in entries:
                entry.closing = True
        for entry in entries:
            self._stop(entry)

    def lease(self, source: str, *, camera_id: str, user: str, seconds: float,
              session_prefix: str = "", open_closed: bool = False,
              max_side: int | None = 960) -> CameraView:
        """Read an open camera as ``camera_id``, keeping at least ``seconds`` of frames.
        ``open_closed`` opens it when it is closed (Live; the view's ``opened_now`` says so);
        otherwise that is CameraClosed."""
        source = valid_source(source)
        with self._lock:
            entry = self._open.get(source)
            opened_now = entry is None or entry.closing
            if opened_now:
                if not open_closed:
                    raise CameraClosed(f"camera {source} is closed: open it in Cameras")
                entry = self._open_locked(source, max_side)
            assert entry is not None
            lease_id = next(self._ids)
            entry.leases[lease_id] = _Lease(user, seconds)
            self._fit(entry)
            view = CameraView(self, entry, lease_id, camera_id, session_prefix)
            view.opened_now = opened_now
            return view

    def _open_locked(self, source: str, max_side: int | None) -> _Open:
        entry = self._open.get(source)
        if entry is not None:
            if not entry.closing:
                return entry
            if entry.thread is not None and entry.thread.is_alive():
                raise CameraBusy(f"camera {source} is still closing; try again shortly")
            del self._open[source]
        if len(self._open) >= MAX_OPEN:
            raise CameraBusy(f"{MAX_OPEN} cameras are open already: close one first")
        target = source
        if source.startswith("video:"):
            try:
                target = str(self._video_path(source.removeprefix("video:")))
            except LookupError as exc:
                raise CameraHubError(f"camera {source}: {exc}") from exc
        n = next(self._ids)
        label = f"usb{source}" if source.isdigit() else f"cam{n}"
        camera = CameraSource(target, camera_id=label, max_side=max_side,
                              session_prefix=f"hub{n}:")
        buffer = FrameBuffer(label, max_seconds=DEFAULT_SECONDS,
                             max_frames=_frames_for(DEFAULT_SECONDS))
        entry = _Open(source, camera, buffer, max_side, time.time())
        camera.open()
        entry.thread = threading.Thread(target=self._acquire, args=(entry,),
                                        name=f"vi-camera-{label}", daemon=True)
        self._open[source] = entry
        entry.thread.start()  # the device itself opens in this thread, never here
        log.info("camera %s opened (%s)", label, source)
        return entry

    def _stop(self, entry: _Open) -> None:
        entry.stop.set()
        entry.camera.interrupt()
        if entry.thread is not None:
            entry.thread.join(STOP_TIMEOUT_S)
        with self._lock:
            stopped = entry.thread is None or not entry.thread.is_alive()
            if stopped and self._open.get(entry.source) is entry:
                del self._open[entry.source]
        if stopped:
            log.info("camera %s closed", entry.source)
        else:  # stuck in a read: it stays listed as closing until its thread ends
            log.warning("camera %s did not stop within %.0f s", entry.source, STOP_TIMEOUT_S)

    def _release(self, entry: _Open, lease_id: int) -> None:
        with self._lock:
            if entry.leases.pop(lease_id, None) is not None:
                self._fit(entry)

    @staticmethod
    def _fit(entry: _Open) -> None:
        seconds = max([DEFAULT_SECONDS, *(lease.seconds for lease in entry.leases.values())])
        entry.buffer.set_limits(seconds, _frames_for(seconds))

    # --- acquisition ---------------------------------------------------------------------

    def _acquire(self, entry: _Open) -> None:
        camera = entry.camera
        try:
            while not entry.stop.is_set():
                try:
                    frame = camera.read()
                except Exception as exc:  # the capture backend threw: close, read again
                    entry.backend_errors += 1
                    entry.backend_error = f"{type(exc).__name__}: {exc}"
                    log.exception("camera %s: capture failed", entry.source)
                    try:
                        camera.close()  # reopened by the next read
                    except Exception:
                        log.exception("camera %s: close failed", entry.source)
                    if entry.stop.wait(RETRY_S):
                        break
                    continue
                if frame is None:  # interrupted
                    break
                try:
                    entry.buffer.append(frame)
                except ValueError as exc:  # time went backwards: skip the frame
                    entry.backend_error = str(exc)
                    continue
                if entry.backend_error is not None:
                    entry.backend_error = None
        finally:
            try:
                camera.close()
            except Exception:
                log.exception("closing camera %s failed", entry.source)

    # --- reading -------------------------------------------------------------------------

    def sources(self) -> set[str]:
        """Sources open now (also those still closing: the device may still be held)."""
        with self._lock:
            return set(self._open)

    def holds(self, source: str) -> bool:
        """The hub has this camera (open, or still closing): nobody else may open it."""
        try:
            source = valid_source(source)
        except ValueError:
            return False
        with self._lock:
            return source in self._open

    def latest(self, source: str) -> Frame | None:
        try:
            source = valid_source(source)
        except ValueError:
            return None
        with self._lock:
            entry = self._open.get(source)
        return entry.buffer.latest() if entry is not None else None

    def status(self) -> list[dict[str, Any]]:
        """Every open camera: connection, users, frames, picture size, newest frame age."""
        with self._lock:
            entries = [(e, sorted({lease.user for lease in e.leases.values()}, key=_user_order))
                       for e in self._open.values()]
        now = time.time()
        out = []
        for entry, users in entries:
            latest = entry.buffer.latest()
            status = entry.camera.status
            out.append({
                "source": entry.source, "connected": bool(status.connected),
                "closing": entry.closing, "users": users, "frames": status.frames,
                "reconnects": status.reconnects,
                "error": entry.backend_error or status.last_error,
                "fps": round(entry.camera.nominal_fps, 2),
                "size": None if latest is None else [int(latest.image.shape[1]),
                                                     int(latest.image.shape[0])],
                "last_frame_age_s": None if latest is None
                else round(max(0.0, now - latest.ts), 3),
                "opened_at": entry.opened_at, "seconds": entry.buffer.max_seconds,
                "max_side": entry.max_side})
        return out


def _user_order(user: str) -> int:
    return USERS.index(user) if user in USERS else len(USERS)
