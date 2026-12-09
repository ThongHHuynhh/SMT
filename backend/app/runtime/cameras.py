"""Cameras and stations of this edge PC (camera setup), and finding the cameras it can open.

A camera is a named source (USB index, rtsp:// or http(s):// stream, or video:<id>) with
its own picture size. A station is a named group of cameras; a camera belongs to at most
one station, which is why the station is a field of the camera. Stored as one JSON file;
nothing here starts or changes monitoring (Live keeps its own settings until a station
runs a workflow).

Finding cameras probes USB indices with OpenCV (a camera that is open is reported, never
probed) and lists library videos; streams are added by URL, never guessed. Opening and
closing cameras is the camera hub's (``app.runtime.camera_hub``).

Each camera has a small picture: a USB camera's comes from its last scan (never a new open,
so it cannot take the camera from another program between scans), a video's is read from
the file, a stream's is grabbed on request (at most every STREAM_PICTURE_S).
"""

import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from app.core.files import replace_atomic
from app.core.names import check_safe_name
from app.runtime.camera_hub import valid_source
from app.runtime.live import LiveConfig
from app.runtime.sources import OPEN_TIMEOUT_MS, READ_TIMEOUT_MS

USB_PROBE_MAX = 6  # indices 0..5
USB_MISSES_TO_STOP = 2  # consecutive absent indices end the probe
PICTURE_SIDE = 320  # longest side of a camera's small picture
PICTURE_QUALITY = 80
STREAM_PICTURE_S = 30.0  # a stream is opened for a new picture at most this often
VIDEO_PICTURE_AT_S = 1.0  # a video's picture: the frame this far in (black first frames)
STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://")


class CameraSetupError(ValueError):
    pass


class Camera(BaseModel):
    id: str = Field(description="Camera name, e.g. webcam or line1-top.")
    name: str = Field(default="", max_length=80, description="Display name.")
    source: str = Field(description="USB index, rtsp:// or http(s):// stream, or video:<id>.")
    max_side: int | None = Field(default=960, ge=64, le=4096,
                                 description="Downscale frames to this longest side.")
    station: str | None = Field(default=None, description="Station this camera belongs to.")

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return check_safe_name(value)

    @field_validator("source")
    @classmethod
    def _source(cls, value: str) -> str:
        return valid_source(value)


class Station(BaseModel):
    id: str = Field(description="Station name, e.g. line1-pack.")
    name: str = Field(default="", max_length=80, description="Display name.")

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return check_safe_name(value)


class CameraSetup(BaseModel):
    schema_version: Literal[1] = 1
    cameras: list[Camera] = Field(default_factory=list, max_length=64)
    stations: list[Station] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def _consistent(self) -> "CameraSetup":
        _unique((c.id for c in self.cameras), "camera")
        _unique((s.id for s in self.stations), "station")
        sources: dict[str, str] = {}
        for c in self.cameras:
            if c.source in sources:
                raise ValueError(f"{c.id} and {sources[c.source]} use the same source {c.source}")
            sources[c.source] = c.id
        stations = {s.id for s in self.stations}
        for c in self.cameras:
            if c.station is not None and c.station not in stations:
                raise ValueError(f"{c.id}: no station {c.station}")
        return self


def _unique(ids: Iterable[str], what: str) -> None:
    seen: set[str] = set()
    for i in ids:
        if i.lower() in seen:  # file names on Windows ignore case
            raise ValueError(f"two {what}s named {i}")
        seen.add(i.lower())


class Found(BaseModel):
    source: str
    kind: Literal["usb", "video"]
    label: str
    state: Literal["free", "in_use", "busy"]
    width: int | None = None
    height: int | None = None
    camera: str | None = None  # the camera already set up with this source


class ProviderReport(BaseModel):
    name: str
    status: Literal["ok", "error"]
    count: int
    duration_ms: int
    message: str = ""


class Discovery(BaseModel):
    scanned_at: str
    found: list[Found]
    providers: list[ProviderReport]


@dataclass(frozen=True, slots=True)
class Probed:
    """A USB index that opened; frame is None when it gave no picture (another program
    holds it)."""
    frame: np.ndarray | None


@dataclass(frozen=True, slots=True)
class Picture:
    jpeg: bytes
    taken_at: float  # wall time


Probe = Callable[[int], Probed | None]


def probe_usb(index: int) -> Probed | None:
    """None: no camera at this index."""
    cap = cv2.VideoCapture(index)
    try:
        if not cap.isOpened():
            return None
        ok, frame = cap.read()
        return Probed(frame if ok and frame is not None else None)
    finally:
        cap.release()


def small_picture(frame: np.ndarray) -> Picture | None:
    h, w = frame.shape[:2]
    scale = PICTURE_SIDE / max(h, w)
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, PICTURE_QUALITY])
    return Picture(data.tobytes(), time.time()) if ok else None


def _grab(target: str | int, *params: int, at_s: float = 0.0) -> np.ndarray | None:
    cap = (cv2.VideoCapture(target, cv2.CAP_FFMPEG, list(params)) if params
           else cv2.VideoCapture(target))
    try:
        if not cap.isOpened():
            return None
        if at_s:
            cap.set(cv2.CAP_PROP_POS_MSEC, at_s * 1000)
        ok, frame = cap.read()
        return frame if ok and frame is not None else None
    finally:
        cap.release()


class CameraStore:
    """The camera setup file. Every change is one locked read-check-write of the whole
    setup, so the one-station-per-camera and unique-source rules always hold on disk."""

    def __init__(self, root: Path, probe: Probe = probe_usb) -> None:
        self.path = root / "setup.json"
        self._probe = probe
        self._lock = threading.Lock()
        self._scan_lock = threading.Lock()  # one probe at a time: two would fight over a device
        self._last: Discovery | None = None
        self._pictures: dict[str, Picture] = {}  # source -> its small picture
        self._pictures_lock = threading.Lock()

    def get(self) -> CameraSetup:
        try:
            return CameraSetup.model_validate_json(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return CameraSetup()
        except (OSError, ValidationError, ValueError) as exc:
            raise CameraSetupError(f"camera setup unreadable: {exc}") from exc

    def _change(self, edit: Callable[[CameraSetup], CameraSetup]) -> CameraSetup:
        with self._lock:
            current = self.get()
            try:
                updated = CameraSetup.model_validate(edit(current).model_dump())
            except ValidationError as exc:
                raise CameraSetupError("; ".join(e["msg"].removeprefix("Value error, ")
                                                 for e in exc.errors())) from exc
            self.path.parent.mkdir(parents=True, exist_ok=True)
            replace_atomic(self.path, updated.model_dump_json(indent=2))
            return updated

    def put_camera(self, camera: Camera) -> CameraSetup:
        def edit(s: CameraSetup) -> CameraSetup:
            kept = [c for c in s.cameras if c.id != camera.id]
            at = next((i for i, c in enumerate(s.cameras) if c.id == camera.id), len(kept))
            return s.model_copy(update={"cameras": [*kept[:at], camera, *kept[at:]]})
        return self._change(edit)

    def delete_camera(self, camera_id: str) -> CameraSetup:
        return self._change(lambda s: s.model_copy(
            update={"cameras": [c for c in s.cameras if c.id != camera_id]}))

    def put_station(self, station: Station) -> CameraSetup:
        def edit(s: CameraSetup) -> CameraSetup:
            kept = [x for x in s.stations if x.id != station.id]
            at = next((i for i, x in enumerate(s.stations) if x.id == station.id), len(kept))
            return s.model_copy(update={"stations": [*kept[:at], station, *kept[at:]]})
        return self._change(edit)

    def delete_station(self, station_id: str) -> CameraSetup:
        """Its cameras stay set up, in no station."""
        return self._change(lambda s: s.model_copy(update={
            "stations": [x for x in s.stations if x.id != station_id],
            "cameras": [c.model_copy(update={"station": None}) if c.station == station_id else c
                        for c in s.cameras]}))

    # --- finding cameras ----------------------------------------------------------------

    def last_scan(self) -> Discovery | None:
        return self._last

    def scan(self, videos: Iterable[tuple[str, str]], in_use: set[str]) -> Discovery:
        """Probe USB cameras (skipping sources in ``in_use``) and list library videos given
        as (id, file name)."""
        with self._scan_lock:
            try:
                setup = self.get()
            except CameraSetupError:
                setup = CameraSetup()
            owner = {c.source: c.id for c in setup.cameras}
            found: list[Found] = []
            reports = [self._usb(found, in_use), self._videos(found, videos, in_use)]
            for f in found:
                f.camera = owner.get(f.source)
            self._last = Discovery(scanned_at=datetime.now(UTC).isoformat(), found=found,
                                   providers=reports)
            return self._last

    def _usb(self, found: list[Found], in_use: set[str]) -> ProviderReport:
        start, count, misses = time.monotonic(), 0, 0
        try:
            for index in range(USB_PROBE_MAX):
                source = str(index)
                if source in in_use:
                    found.append(Found(source=source, kind="usb", label=f"USB camera {index}",
                                       state="in_use"))
                    count, misses = count + 1, 0
                    continue
                result = self._probe(index)
                self._forget(source)
                if result is None:
                    misses += 1
                    if misses >= USB_MISSES_TO_STOP:
                        break
                    continue
                frame = result.frame
                found.append(Found(source=source, kind="usb", label=f"USB camera {index}",
                                   state="busy" if frame is None else "free",
                                   width=None if frame is None else int(frame.shape[1]),
                                   height=None if frame is None else int(frame.shape[0])))
                if frame is not None:
                    self._keep(source, small_picture(frame))
                count, misses = count + 1, 0
        except Exception as exc:  # a driver error must not hide the other providers
            return ProviderReport(name="USB", status="error", count=count,
                                  duration_ms=_ms(start), message=str(exc))
        return ProviderReport(name="USB", status="ok", count=count, duration_ms=_ms(start))

    @staticmethod
    def _videos(found: list[Found], videos: Iterable[tuple[str, str]],
                in_use: set[str]) -> ProviderReport:
        start, count = time.monotonic(), 0
        for video_id, filename in videos:
            source = f"video:{video_id}"
            found.append(Found(source=source, kind="video", label=filename,
                               state="in_use" if source in in_use else "free"))
            count += 1
        return ProviderReport(name="Library videos", status="ok", count=count,
                              duration_ms=_ms(start))


    # --- small pictures ---------------------------------------------------------------

    def _keep(self, source: str, picture: Picture | None) -> None:
        if picture is not None:
            with self._pictures_lock:
                self._pictures[source] = picture

    def _forget(self, source: str) -> None:
        with self._pictures_lock:
            self._pictures.pop(source, None)

    def picture(self, source: str, video_path: Callable[[str], Path]) -> Picture | None:
        """The camera's small picture: USB from the last scan (None before one), a video's
        from its file, a stream's grabbed now unless one is younger than STREAM_PICTURE_S.
        Only a stream set up as a camera here is opened: any other text (a file path, an
        address nobody set up) gets None, so the endpoint cannot be used to read them."""
        with self._pictures_lock:
            kept = self._pictures.get(source)
        if source.isdigit() or (kept and source.startswith("video:")):
            return kept
        if kept and time.time() - kept.taken_at < STREAM_PICTURE_S:
            return kept
        if not source.startswith("video:"):
            try:
                streams = {c.source for c in self.get().cameras}
            except CameraSetupError:
                streams = set()
            if source not in streams or not source.startswith(STREAM_SCHEMES):
                return None
        if source.startswith("video:"):
            try:
                path = video_path(source.removeprefix("video:"))
            except LookupError:  # the video was deleted
                return None
            frame = _grab(str(path), at_s=VIDEO_PICTURE_AT_S)
        else:
            with self._scan_lock:  # never two opens of one device at once
                frame = _grab(source, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                              cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS)
        picture = small_picture(frame) if frame is not None else None
        self._keep(source, picture)
        return picture if picture is not None else kept


def _ms(start: float) -> int:
    return round((time.monotonic() - start) * 1000)


def camera_for(camera_id: str, live: LiveConfig,
               setup: CameraStore) -> tuple[str, int | None] | None:
    """The source (and max side) of a workflow's camera id: a camera of Live's camera list,
    then a camera set up here under that name, then Live's one source (when Live has no
    camera list). None: nothing gives it a picture."""
    listed = next((c for c in live.cameras if c.id == camera_id), None)
    if listed is not None:
        return listed.source, listed.max_side
    try:
        named = next((c for c in setup.get().cameras if c.id == camera_id), None)
    except CameraSetupError:
        named = None
    if named is not None:
        return named.source, named.max_side
    return None if live.cameras else (live.source, live.max_side)
