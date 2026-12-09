"""HTTP API v1 for live monitoring on the edge: settings, start/stop, status, the camera
view and recent ticks. Not available on a cloud-only server."""

import asyncio
from collections.abc import AsyncIterator
from typing import Annotated, Any

import cv2
from fastapi import APIRouter, HTTPException, Path, Query, Request, Response
from fastapi.responses import StreamingResponse

from app.runtime.live import LiveConfig, LiveError, LiveManager
from app.runtime.node_trace import NodeTrace
from app.runtime.peek import jpeg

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
NO_STORE = {"Cache-Control": "no-store"}
NodeId = Annotated[str, Path(max_length=64)]


# --- Live → Workflow: what each node got and gave (memory only) ---------------------------


def _trace(request: Request) -> tuple[str, int | None, NodeTrace]:
    run_id, revision, trace = _live(request).trace()
    if trace is None:
        raise HTTPException(404, detail="no live run since the server started")
    return run_id, revision, trace


@router.get("/nodes")
def nodes(request: Request, response: Response) -> dict[str, Any]:
    """Every node's newest status, summary and whether it has a picture."""
    response.headers.update(NO_STORE)
    live = _live(request)
    run_id, revision, trace = live.trace()
    base = {"run_id": run_id or None, "revision": revision, "running": live.running}
    return {**base, **(trace.nodes() if trace is not None else {"seq": 0, "nodes": {}})}


@router.get("/nodes/{node_id}/history")
def node_history(request: Request, response: Response, node_id: NodeId,
                 after: Annotated[int, Query(ge=0)] = 0,
                 limit: Annotated[int, Query(ge=1, le=600)] = 60,
                 skipped: bool = False) -> dict[str, Any]:
    """The node's recent ticks (about 2 minutes), newest first: inputs, outputs, results."""
    response.headers.update(NO_STORE)
    run_id, revision, trace = _trace(request)
    history = trace.history(node_id, after=after, limit=limit, include_skipped=skipped)
    if history is None:
        raise HTTPException(404, detail=f"no node {node_id!r} in the running workflow")
    return {"run_id": run_id, "revision": revision, **history}


@router.get("/nodes/{node_id}/picture")
def node_picture(request: Request, node_id: NodeId,
                 side: Annotated[int, Query(ge=32, le=1280)] = 640) -> Response:
    image = _trace(request)[2].picture(node_id)
    data = None if image is None else jpeg(image, side)
    if data is None:
        raise HTTPException(404, detail="no picture from this node yet")
    return Response(data, media_type="image/jpeg", headers=NO_STORE)


@router.get("/results")
def results(request: Request, response: Response,
            node: Annotated[list[str], Query(max_length=64)],
            limit: Annotated[int, Query(ge=1, le=1000)] = 200) -> dict[str, Any]:
    """Result rows of these nodes (verdict, value, why, model calls), newest first."""
    response.headers.update(NO_STORE)
    run_id, revision, trace = _trace(request)
    return {"run_id": run_id, "revision": revision, "rows": trace.results(node, limit=limit)}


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
