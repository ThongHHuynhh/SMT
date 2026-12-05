"""HTTP API v1, edge side of the cloud link (F8): sync status and "sync now"."""

from typing import Any

from fastapi import APIRouter, Request

from app.edge.sync import EdgeSync

router = APIRouter(prefix="/v1")


def _sync(request: Request) -> EdgeSync:
    sync: EdgeSync = request.app.state.sync
    return sync


@router.get("/sync")
def sync_status(request: Request) -> dict[str, Any]:
    """Enrolled or not, cloud and local revision, events waiting to be pushed, last error."""
    return _sync(request).status()


@router.post("/sync/now", status_code=202)
def sync_now(request: Request) -> dict[str, Any]:
    """Pull and push now instead of at the next interval."""
    _sync(request).wake()
    return _sync(request).status()
