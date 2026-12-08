"""HTTP API v1 for this edge PC's cameras and stations (camera setup). Edge only."""

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field, ValidationError

from app.runtime.cameras import (
    Camera,
    CameraSetup,
    CameraSetupError,
    CameraStore,
    Picture,
    Station,
    live_sources,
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
    """Probe USB cameras and list library videos; a camera Live has open is not touched."""
    store = _store(request)
    live = request.app.state.live
    videos = [(v.id, v.name) for v in request.app.state.videos.list()]
    store.scan(videos, set() if live is None else live_sources(live.status()))
    return _run(store, store.get)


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
    """A camera's small picture (JPEG). From Live's newest frame while Live uses the source;
    otherwise see CameraStore.picture. Header X-Picture says which: live, scan, video, stream."""
    store = _store(request)
    live = request.app.state.live
    status = live.status() if live is not None else {}
    if source in live_sources(status):
        cameras = status["config"].get("cameras") or []
        camera = next((c["id"] for c in cameras if c["source"] == source), None)
        frame = live.latest_frame(camera)
        if frame is not None and (shot := small_picture(frame.image)) is not None:
            return _jpeg(shot, "live")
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
