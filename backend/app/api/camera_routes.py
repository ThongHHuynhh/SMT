"""HTTP API v1 for this edge PC's cameras and stations (camera setup), and opening and
closing cameras (camera hub). Edge only."""

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field, ValidationError

from app.runtime.camera_hub import CameraBusy, CameraHub, CameraHubError
from app.runtime.cameras import (
    Camera,
    CameraSetup,
    CameraSetupError,
    CameraStore,
    Picture,
    Station,
    small_picture,
)

router = APIRouter(prefix="/v1/camera-setup")


class CameraBody(BaseModel):
    name: str = Field(default="", max_length=80)
    source: str
    max_side: int | None = Field(default=960, ge=64, le=4096)
    station: str | None = None


class StationBody(BaseModel):
    name: str = Field(default="", max_length=80)


class OpenBody(BaseModel):
    source: str = Field(min_length=1, max_length=2048)
    max_side: int | None = Field(default=960, ge=64, le=4096)


class CloseBody(BaseModel):
    source: str = Field(min_length=1, max_length=2048)


def _problem(exc: ValidationError) -> str:
    def one(e: Any) -> str:
        msg = str(e["msg"]).removeprefix("Value error, ")
        return f"{e['loc'][-1]}: {msg}" if e["loc"] else msg
    return "; ".join(one(e) for e in exc.errors())


def _store(request: Request) -> CameraStore:
    store: CameraStore | None = getattr(request.app.state, "cameras", None)
    if store is None:
        raise HTTPException(409, detail="cameras are set up on an edge server (role edge or all)")
    return store


def _hub(request: Request) -> CameraHub:
    hub: CameraHub | None = getattr(request.app.state, "camera_hub", None)
    if hub is None:
        raise HTTPException(409, detail="cameras are opened on an edge server (role edge or all)")
    return hub


def _view(store: CameraStore, setup: CameraSetup) -> dict[str, Any]:
    last = store.last_scan()
    return {**setup.model_dump(mode="json"), "scan": last.model_dump(mode="json") if last else None}


def _run(store: CameraStore, change: Any) -> dict[str, Any]:
    try:
        return _view(store, change())
    except CameraSetupError as exc:
        raise HTTPException(422, detail=str(exc)) from exc


@router.get("")
def get_setup(request: Request) -> dict[str, Any]:
    store = _store(request)
    return _run(store, store.get)


@router.post("/scan")
def scan(request: Request) -> dict[str, Any]:
    """Probe USB cameras and list library videos; a camera that is open is not touched."""
    store = _store(request)
    videos = [(v.id, v.name) for v in request.app.state.videos.list()]
    store.scan(videos, _hub(request).sources())
    return _run(store, store.get)


@router.get("/open")
def open_cameras(request: Request) -> list[dict[str, Any]]:
    """Cameras open now, with who reads them (live, editor)."""
    return _hub(request).status()


@router.post("/open")
def open_camera(request: Request, body: OpenBody) -> list[dict[str, Any]]:
    """Open a camera (its device opens in the background; the status says when it gives
    frames). Opening one that is open changes nothing."""
    hub = _hub(request)
    try:
        hub.open(body.source, max_side=body.max_side)
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    except CameraHubError as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    return hub.status()


@router.post("/close")
def close_camera(request: Request, body: CloseBody) -> list[dict[str, Any]]:
    """Close a camera; refused (409) while Live or an editor run reads it."""
    hub = _hub(request)
    try:
        hub.close(body.source)
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    except CameraBusy as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    return hub.status()


@router.put("/cameras/{camera_id}")
def put_camera(request: Request, camera_id: str, body: CameraBody) -> dict[str, Any]:
    store = _store(request)
    try:
        camera = Camera(id=camera_id, **body.model_dump())
    except ValidationError as exc:
        raise HTTPException(422, detail=_problem(exc)) from exc
    return _run(store, lambda: store.put_camera(camera))


@router.delete("/cameras/{camera_id}")
def delete_camera(request: Request, camera_id: str) -> dict[str, Any]:
    store = _store(request)
    return _run(store, lambda: store.delete_camera(camera_id))


@router.put("/stations/{station_id}")
def put_station(request: Request, station_id: str, body: StationBody) -> dict[str, Any]:
    store = _store(request)
    try:
        station = Station(id=station_id, **body.model_dump())
    except ValidationError as exc:
        raise HTTPException(422, detail=_problem(exc)) from exc
    return _run(store, lambda: store.put_station(station))


@router.delete("/stations/{station_id}")
def delete_station(request: Request, station_id: str) -> dict[str, Any]:
    store = _store(request)
    return _run(store, lambda: store.delete_station(station_id))


@router.get("/picture")
def picture(request: Request,
            source: Annotated[str, Query(min_length=1, max_length=2048)]) -> Response:
    """A camera's small picture (JPEG). The newest frame while the camera is open; otherwise
    see CameraStore.picture. Header X-Picture says which: live, scan, video, stream."""
    store = _store(request)
    hub = _hub(request)
    if hub.holds(source):  # never a second open of a camera the hub holds
        frame = hub.latest(source)
        if frame is not None and (shot := small_picture(frame.image)) is not None:
            return _jpeg(shot, "live")
        raise HTTPException(404, detail="no picture yet")
    kind = "scan" if source.isdigit() else "video" if source.startswith("video:") else "stream"
    shot = store.picture(source, request.app.state.videos.path)
    if shot is None:
        raise HTTPException(404, detail="no picture: Scan for USB cameras" if kind == "scan"
                            else "no picture")
    return _jpeg(shot, kind)


def _jpeg(shot: Picture, kind: str) -> Response:
    return Response(shot.jpeg, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store", "X-Picture": kind,
                             "X-Picture-At": f"{shot.taken_at:.3f}"})
