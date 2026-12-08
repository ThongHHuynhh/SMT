"""HTTP API v1 for the editor's own run of the canvas: Play once, Continuous, Stop, and what
each node saw (status, summary, picture)."""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from app.runtime.editor import EditorError, EditorSession

router = APIRouter(prefix="/v1/editor")


def _session(request: Request) -> EditorSession:
    session: EditorSession = request.app.state.editor
    return session


class RunRequest(BaseModel):
    graph: dict[str, Any]
    mode: Literal["once", "continuous"] = "once"
    stride_s: float = Field(default=0.5, ge=0.1, le=10)


@router.post("/run")
def run(request: Request, body: RunRequest) -> dict[str, Any]:
    try:
        return _session(request).start(body.graph, body.mode, body.stride_s)
    except EditorError as exc:
        raise HTTPException(422, detail={"message": str(exc), "issues": exc.issues}
                            if exc.issues else str(exc)) from exc


@router.post("/stop")
def stop(request: Request) -> dict[str, Any]:
    return _session(request).stop()


@router.get("/run")
def status(request: Request) -> dict[str, Any]:
    return _session(request).status()


@router.get("/picture/{node_id}")
def picture(request: Request, node_id: str,
            side: Annotated[int, Query(ge=32, le=1280)] = 320) -> Response:
    data = _session(request).picture(node_id, side)
    if data is None:
        raise HTTPException(404, detail="no picture from this node yet")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
