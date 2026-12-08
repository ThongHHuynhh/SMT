"""Video library: uploaded videos plus their probed properties.

Each video is ``<id><ext>`` with a ``<id>.json`` sidecar. A file that OpenCV
cannot decode, or that has no frame rate, is refused at upload.
"""

import re
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, TypedDict

import cv2
import numpy as np
from pydantic import BaseModel

from app.core.files import replace_atomic

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
# A still picture is stored as a short video of itself, so it plays wherever a video does.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_MAX_BYTES = 50 * 1024**2
STILL_FPS = 5.0
STILL_FRAMES = 10  # 2 s, played on a loop
_ID = re.compile(r"[0-9a-f]{12}")


class Video(BaseModel):
    id: str
    name: str
    size_bytes: int
    duration_s: float
    fps: float
    width: int
    height: int
    frames: int
    added_at: datetime


class VideoProps(TypedDict):
    fps: float
    frames: int
    width: int
    height: int
    duration_s: float


class VideoError(ValueError):
    pass


class VideoNotFound(LookupError):
    pass


class VideoTooLarge(ValueError):
    pass


class VideoLibrary:
    def __init__(self, root: Path, *, max_bytes: int = 4 * 1024**3) -> None:
        self.root = root
        self.max_bytes = max_bytes
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def add(self, stream: BinaryIO, filename: str) -> Video:
        ext = Path(filename).suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            return self._add_still(stream, filename)
        if ext not in VIDEO_EXTENSIONS:
            raise VideoError(f"unsupported file type {ext or '(none)'}; use one of "
                             f"{', '.join(sorted(VIDEO_EXTENSIONS | IMAGE_EXTENSIONS))}")
        video_id = uuid.uuid4().hex[:12]
        path = self.root / f"{video_id}{ext}"
        partial = path.with_suffix(ext + ".part")
        try:
            with partial.open("wb") as handle:
                written = 0
                while chunk := stream.read(1024 * 1024):
                    written += len(chunk)
                    if written > self.max_bytes:
                        raise VideoTooLarge(f"file is larger than {self.max_bytes // 1024**2} MB")
                    handle.write(chunk)
            props = probe(partial)
            partial.replace(path)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        video = Video(id=video_id, name=Path(filename).name, size_bytes=path.stat().st_size,
                      added_at=datetime.now(UTC), **props)
        replace_atomic(self.root / f"{video_id}.json", video.model_dump_json(indent=2))
        return video

    def _add_still(self, stream: BinaryIO, filename: str) -> Video:
        data = stream.read(IMAGE_MAX_BYTES + 1)
        if len(data) > IMAGE_MAX_BYTES:
            raise VideoTooLarge(f"picture is larger than {IMAGE_MAX_BYTES // 1024**2} MB")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise VideoError("file cannot be decoded as a picture")
        video_id = uuid.uuid4().hex[:12]
        path = self.root / f"{video_id}.avi"
        partial = self.root / f"{video_id}.part.avi"  # OpenCV picks the container by suffix
        try:
            h, w = image.shape[:2]
            writer = cv2.VideoWriter(str(partial), cv2.VideoWriter.fourcc(*"MJPG"), STILL_FPS,
                                     (w, h))
            try:
                if not writer.isOpened():
                    raise VideoError("cannot write the picture as a video")
                for _ in range(STILL_FRAMES):
                    writer.write(image)
            finally:
                writer.release()
            props = probe(partial)
            partial.replace(path)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        video = Video(id=video_id, name=Path(filename).name, size_bytes=path.stat().st_size,
                      added_at=datetime.now(UTC), **props)
        replace_atomic(self.root / f"{video_id}.json", video.model_dump_json(indent=2))
        return video

    def list(self) -> list[Video]:
        videos = []
        for meta in self.root.glob("*.json"):
            try:
                videos.append(Video.model_validate_json(meta.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return sorted(videos, key=lambda v: v.added_at, reverse=True)

    def get(self, video_id: str) -> Video:
        meta = self._meta_path(video_id)
        if not meta.is_file():
            raise VideoNotFound(f"video {video_id} not found")
        return Video.model_validate_json(meta.read_text(encoding="utf-8"))

    def path(self, video_id: str) -> Path:
        self.get(video_id)
        for candidate in self.root.glob(f"{video_id}.*"):
            if candidate.suffix.lower() in VIDEO_EXTENSIONS:
                return candidate
        raise VideoNotFound(f"video file for {video_id} is missing")

    def delete(self, video_id: str) -> None:
        with self._lock:
            path = self.path(video_id)
            path.unlink(missing_ok=True)
            self._meta_path(video_id).unlink(missing_ok=True)

    def _meta_path(self, video_id: str) -> Path:
        if not _ID.fullmatch(video_id):
            raise VideoNotFound(f"video {video_id} not found")
        return self.root / f"{video_id}.json"


def probe(path: Path) -> VideoProps:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoError("file cannot be decoded as video")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        readable = cap.read()[0] and cap.read()[0]  # a still image decodes one frame only
    finally:
        cap.release()
    if not readable or frames < 2 or fps <= 0 or fps != fps or width <= 0 or height <= 0:
        raise VideoError("file is not a video: needs at least two frames and a frame rate")
    return {"fps": fps, "frames": frames, "width": width, "height": height,
            "duration_s": frames / fps if frames > 0 else 0.0}
