"""Cameras and stations of this edge PC (camera setup), and finding the cameras it can open.

A camera is a named source (USB index, rtsp:// or http(s):// stream, or video:<id>) with
its own picture size. A station is a named group of cameras; a camera belongs to at most
one station, which is why the station is a field of the camera. Stored as one JSON file;
nothing here starts or changes monitoring (Live keeps its own settings until a station
runs a workflow).

Finding cameras probes USB indices with OpenCV (a camera Live is using is reported, never
opened) and lists library videos; streams are added by URL, never guessed.
"""

import threading
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cv2
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from app.core.files import replace_atomic
from app.core.names import check_safe_name
from app.runtime.live import valid_source

USB_PROBE_MAX = 6  # indices 0..5
USB_MISSES_TO_STOP = 2  # consecutive absent indices end the probe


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


Probe = Callable[[int], tuple[bool, int, int] | None]


def probe_usb(index: int) -> tuple[bool, int, int] | None:
    """None: no camera at this index. (False, 0, 0): it opens but gives no picture (another
    program holds it). (True, w, h): it works."""
    cap = cv2.VideoCapture(index)
    try:
        if not cap.isOpened():
            return None
        ok, frame = cap.read()
        if not ok or frame is None:
            return False, 0, 0
        return True, int(frame.shape[1]), int(frame.shape[0])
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
            reports = [self._usb(found, in_use), self._videos(found, videos)]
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
                if result is None:
                    misses += 1
                    if misses >= USB_MISSES_TO_STOP:
                        break
                    continue
                works, w, h = result
                found.append(Found(source=source, kind="usb", label=f"USB camera {index}",
                                   state="free" if works else "busy",
                                   width=w or None, height=h or None))
                count, misses = count + 1, 0
        except Exception as exc:  # a driver error must not hide the other providers
            return ProviderReport(name="USB", status="error", count=count,
                                  duration_ms=_ms(start), message=str(exc))
        return ProviderReport(name="USB", status="ok", count=count, duration_ms=_ms(start))

    @staticmethod
    def _videos(found: list[Found], videos: Iterable[tuple[str, str]]) -> ProviderReport:
        start, count = time.monotonic(), 0
        for video_id, filename in videos:
            found.append(Found(source=f"video:{video_id}", kind="video", label=filename,
                               state="free"))
            count += 1
        return ProviderReport(name="Library videos", status="ok", count=count,
                              duration_ms=_ms(start))


def _ms(start: float) -> int:
    return round((time.monotonic() - start) * 1000)


def live_sources(status: dict[str, Any]) -> set[str]:
    """Sources Live has open (from its status): its cameras, or its one source, while it runs."""
    if not status.get("running"):
        return set()
    config = status.get("config") or {}
    cameras = config.get("cameras") or []
    return {str(c["source"]) for c in cameras} if cameras else {str(config.get("source"))}
