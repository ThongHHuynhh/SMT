"""Evidence clips: the last few seconds before an alert, saved as a small WebM video.

The event manager hands over the frames the camera buffer still holds when it raises a new
``alert``-level alert; encoding happens on this writer's own thread, so the tick never
waits. When the writer is busy, a clip is dropped (and logged) rather than queued without
bound. Only the newest ``keep`` clips are kept on disk. Clips stay on the machine that
recorded them; they are not pushed to the cloud.
"""

import logging
import queue
import re
import threading
from pathlib import Path

import cv2
import numpy as np

from app.platform.types import Clip

log = logging.getLogger(__name__)

SUFFIX = ".webm"
MAX_SIDE = 640
FPS = 6.0  # frames per second taken from the buffer and written
PENDING = 2  # clips waiting to be written; more are dropped
_ID = re.compile(r"^[0-9a-f]{32}$")


class EvidenceWriter:
    def __init__(self, root: Path, *, keep: int = 500) -> None:
        if keep < 1:
            raise ValueError("keep must be at least 1")
        self.root = root
        self.keep = keep
        self._queue: queue.Queue[tuple[str, Clip] | None] = queue.Queue(maxsize=PENDING)
        self._thread: threading.Thread | None = None
        self.written = 0
        self.dropped = 0

    def path(self, alert_id: str) -> Path | None:
        """Where the clip of ``alert_id`` is, or None when there is none (yet)."""
        if not _ID.match(alert_id):
            return None
        path = self.root / f"{alert_id}{SUFFIX}"
        return path if path.is_file() else None

    # -- the event manager's side (tick thread) -------------------------------------------

    def save(self, alert_id: str, clip: Clip) -> bool:
        """Queue a clip; False when it was dropped (writer busy or not started)."""
        if not _ID.match(alert_id):
            raise ValueError(f"not an alert id: {alert_id!r}")
        if self._thread is None:
            self.dropped += 1
            return False
        try:
            self._queue.put_nowait((alert_id, clip))
            return True
        except queue.Full:
            self.dropped += 1
            log.warning("evidence clip for alert %s dropped: writer busy", alert_id)
            return False

    # -- lifecycle ------------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, name="vi-evidence", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        thread, self._thread = self._thread, None
        if thread is None:
            return
        try:
            self._queue.put(None, timeout=timeout)
        except queue.Full:
            log.warning("evidence writer did not take the stop request")
        thread.join(timeout)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            alert_id, clip = item
            try:
                write_clip(self.root / f"{alert_id}{SUFFIX}", clip)
                self.written += 1
                self._prune()
            except Exception:  # the writer must survive a bad clip or a full disk
                log.exception("evidence clip for alert %s not written", alert_id)

    def _prune(self) -> None:
        clips = sorted(self.root.glob(f"*{SUFFIX}"), key=lambda p: p.stat().st_mtime)
        for old in clips[: max(0, len(clips) - self.keep)]:
            old.unlink(missing_ok=True)


def write_clip(path: Path, clip: Clip) -> None:
    """Write ``clip`` as VP8 WebM (plays in browsers), at most ``MAX_SIDE`` px, through a
    temporary file so a half-written clip is never served."""
    frames = clip.frames
    if len(frames) == 0:
        raise ValueError("no frames")
    height, width = frames.shape[1:3]
    scale = min(1.0, MAX_SIDE / max(height, width))
    size = (max(2, round(width * scale) // 2 * 2), max(2, round(height * scale) // 2 * 2))
    span = float(clip.timestamps[-1] - clip.timestamps[0]) if len(frames) > 1 else 0.0
    fps = (len(frames) - 1) / span if span > 0 else FPS
    path.parent.mkdir(parents=True, exist_ok=True)  # also when it was deleted while running
    tmp = path.with_name(f".{path.stem}.tmp{SUFFIX}")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter.fourcc(*"VP80"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("this OpenCV cannot write VP8 WebM")
    try:
        for frame in frames:
            image = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            writer.write(np.ascontiguousarray(cv2.resize(image, size,
                                                         interpolation=cv2.INTER_AREA)))
    finally:
        writer.release()
    tmp.replace(path)
