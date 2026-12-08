"""HTTP API v1 for live monitoring on the edge: settings, start/stop, status, the camera
view and recent ticks. Not available on a cloud-only server."""

import asyncio
from collections.abc import AsyncIterator
from typing import Annotated, Any

import cv2
from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse

from app.runtime.live import LiveConfig, LiveError, LiveManager

router = APIRouter(prefix="/v1/live")
JPEG_QUALITY = 80
STREAM_FPS = 10
STREAM_MAX_S = 120  # a viewer reconnects; an open response never delays shutdown for long


def _live(request: Request) -> LiveManager:
    live: LiveManager | None = getattr(request.app.state, "live", None)
    if live is None:
        raise HTTPException(409, detail="live monitoring runs on an edge server (role edge or all)")
    return live


def _jpeg(live: LiveManager, camera: str | None = None) -> bytes | None:
    frame = live.latest_frame(camera)
    if frame is None:
        return None
    ok, data = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return data.tobytes() if ok else None


@router.get("")
def status(request: Request) -> dict[str, Any]:
    return _live(request).status()


@router.put("/config")
def set_config(request: Request, config: LiveConfig) -> dict[str, Any]:
    return _live(request).set_config(config)


@router.post("/start")
def start(request: Request) -> dict[str, Any]:
    try:
        return _live(request).start()
    except LiveError as exc:
        raise HTTPException(409, detail=str(exc)) from exc


@router.post("/stop")
def stop(request: Request) -> dict[str, Any]:
    return _live(request).stop()


@router.get("/ticks")
def ticks(request: Request, after: Annotated[int, Query(ge=0)] = 0,
          limit: Annotated[int, Query(ge=1, le=600)] = 120) -> dict[str, Any]:
    page = _live(request).ticks_after(after, limit)
    return {**page, "last_seq": page["ticks"][-1]["seq"] if page["ticks"] else after}


Camera = Annotated[str | None, Query(max_length=64, description="Camera id (default: the first).")]


@router.get("/frame.jpg")
def frame(request: Request, camera: Camera = None) -> Response:
    data = _jpeg(_live(request), camera)
    if data is None:
        raise HTTPException(404, detail="no frame yet")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/stream")
async def stream(request: Request, camera: Camera = None) -> StreamingResponse:
    """The camera as MJPEG (multipart JPEG), about STREAM_FPS frames a second, for other
    viewers. It ends when monitoring stops, and after STREAM_MAX_S (viewers reconnect).
    The Live page polls frame.jpg instead, so no page holds a response open (an open
    response delays server shutdown)."""
    live = _live(request)

    async def frames() -> AsyncIterator[bytes]:
        loop = asyncio.get_running_loop()
        end = loop.time() + STREAM_MAX_S
        while live.running and loop.time() < end and not await request.is_disconnected():
            data = await asyncio.to_thread(_jpeg, live, camera)
            if data is not None:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
            await asyncio.sleep(1 / STREAM_FPS)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})
