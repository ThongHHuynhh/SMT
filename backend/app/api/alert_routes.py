"""HTTP API v1: alerts raised by the event manager (list, acknowledge, close)."""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request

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
    """Newest first. ``status`` and ``level`` may repeat."""
    return {"alerts": _alerts(request).list(status=status, level=list(level) if level else None,
                                            station_id=station_id, limit=limit)}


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
