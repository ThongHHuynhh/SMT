"""HTTP API v1: alerts raised by the event manager (list, acknowledge, close, clip)."""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from app.runtime.evidence import EvidenceWriter
from app.storage.alerts import AlertNotFound, AlertStatus, AlertStore

alert_router = APIRouter(prefix="/v1/alerts")


def _alerts(request: Request) -> AlertStore:
    store: AlertStore = request.app.state.alerts
    return store


@alert_router.get("")
def list_alerts(request: Request,
                status: Annotated[list[AlertStatus] | None, Query()] = None,
                level: Annotated[list[Literal["warn", "alert"]] | None, Query()] = None,
                station_id: str | None = None,
                limit: Annotated[int, Query(ge=1, le=1000)] = 100) -> dict[str, Any]:
    """Newest first. ``status`` and ``level`` may repeat. ``clip``: an evidence clip is
    stored on this server."""
    found = _alerts(request).list(status=status, level=list(level) if level else None,
                                  station_id=station_id, limit=limit)
    evidence: EvidenceWriter | None = getattr(request.app.state, "evidence", None)
    return {"alerts": [{**alert, "clip": evidence is not None
                        and evidence.path(alert["alert_id"]) is not None} for alert in found]}


@alert_router.get("/{alert_id}/clip")
def clip(request: Request, alert_id: str) -> FileResponse:
    """The seconds before the alert as WebM video; 404 while it is being written, or when
    it was not recorded here (clips stay on the edge) or has been replaced by newer ones."""
    evidence: EvidenceWriter | None = getattr(request.app.state, "evidence", None)
    path = evidence.path(alert_id) if evidence is not None else None
    if path is None:
        raise HTTPException(404, f"no clip for alert {alert_id!r}")
    return FileResponse(path, media_type="video/webm")


def _set(request: Request, alert_id: str, status: AlertStatus) -> dict[str, Any]:
    try:
        return _alerts(request).set_status(alert_id, status)
    except AlertNotFound as exc:
        raise HTTPException(404, f"no alert {alert_id!r}") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@alert_router.post("/{alert_id}/acknowledge")
def acknowledge(request: Request, alert_id: str) -> dict[str, Any]:
    return _set(request, alert_id, AlertStatus.ACKNOWLEDGED)


@alert_router.post("/{alert_id}/close")
def close(request: Request, alert_id: str) -> dict[str, Any]:
    return _set(request, alert_id, AlertStatus.CLOSED)
