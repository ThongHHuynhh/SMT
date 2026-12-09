"""HTTP API v1 for Results → Model calls: the recent vision-model calls of Live and editor runs
(pictures, prompt, answer, verdicts). Kept in memory only; responses are never cached."""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Path, Query, Request, Response

from app.runtime.call_log import ModelCallLog

router = APIRouter(prefix="/v1/model-calls")

NO_STORE = {"Cache-Control": "no-store"}
Name = Annotated[str | None, Query(max_length=128)]


def _log(request: Request) -> ModelCallLog:
    log: ModelCallLog = request.app.state.model_calls
    return log


@router.get("")
def calls(request: Request, response: Response,
          source: Literal["live", "editor"] | None = None, node_id: Name = None,
          camera_id: Name = None, run_id: Name = None,
          limit: Annotated[int, Query(ge=1, le=500)] = 100) -> dict[str, Any]:
    """Newest first, with what is kept (count, bytes, dropped as too old)."""
    response.headers.update(NO_STORE)
    log = _log(request)
    return {"calls": log.calls(source=source, node_id=node_id, camera_id=camera_id,
                               run_id=run_id, limit=limit),
            "stats": log.stats()}


@router.get("/{call_id}")
def call(request: Request, response: Response,
         call_id: Annotated[str, Path(max_length=64)]) -> dict[str, Any]:
    response.headers.update(NO_STORE)
    found = _log(request).get(call_id)
    if found is None:
        raise HTTPException(404, detail="no such call: it may be gone (too old)")
    return found


@router.get("/{call_id}/pictures/{index}")
def picture(request: Request, call_id: Annotated[str, Path(max_length=64)],
            index: Annotated[int, Path(ge=0, le=64)]) -> Response:
    data = _log(request).picture(call_id, index)
    if data is None:
        raise HTTPException(404, detail="no such picture: the call may be gone (too old)")
    return Response(data, media_type="image/jpeg", headers=NO_STORE)


@router.delete("")
def clear(request: Request, response: Response) -> dict[str, int]:
    response.headers.update(NO_STORE)
    return {"cleared": _log(request).clear()}
