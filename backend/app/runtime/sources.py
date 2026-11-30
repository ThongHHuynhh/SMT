"""Frame sources: where frames come from. Live cameras arrive in F6."""

import math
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
