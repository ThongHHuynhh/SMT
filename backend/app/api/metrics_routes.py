"""HTTP API v1 for metrics: saved definitions and their values over a time range."""

from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.metrics.calendar import Calendar, CalendarError
from app.metrics.compute import MetricSpec, compute, probe
from app.metrics.library import MetricInvalid, MetricLibrary, MetricNotFound
from app.storage.events import EventStore
from app.storage.records import RecordStore

router = APIRouter(prefix="/v1/metrics")
MAX_RANGE = timedelta(days=93)
MAX_EVENTS = 1_000_000


def _library(request: Request) -> MetricLibrary:
    library: MetricLibrary = request.app.state.metrics
    return library


def _calendar(request: Request) -> Calendar:
    calendar: Calendar | None = getattr(request.app.state, "calendar", None)
    if calendar is None:
        raise HTTPException(500, detail=f"site calendar is invalid: "
                                        f"{request.app.state.calendar_error}")
    return calendar


def _range(start: datetime | None, end: datetime | None) -> tuple[datetime, datetime]:
    end = end or datetime.now(UTC)
    start = start or end - timedelta(days=1)
    start = start if start.tzinfo else start.replace(tzinfo=UTC)
    end = end if end.tzinfo else end.replace(tzinfo=UTC)
    if end <= start:
        raise HTTPException(422, detail="'to' must be after 'from'")
    if end - start > MAX_RANGE:
        raise HTTPException(422, detail=f"at most {MAX_RANGE.days} days at once")
    return start, end


def _values(request: Request, spec: MetricSpec, start: datetime | None,
            end: datetime | None, station_id: str | None) -> dict[str, Any]:
    calendar = _calendar(request)
    begin, finish = _range(start, end)
    if spec.source in ("inspections", "occurrences"):  # current (corrected) results
        records: RecordStore = request.app.state.records
        between = (records.inspections_between if spec.source == "inspections"
                   else records.occurrences_between)
        found, truncated = between(begin, finish, station_id=station_id, limit=MAX_EVENTS)
        rows = [r for r in found if (e := probe(r)) is not None and spec.where.matches(e)]
    else:
        events: EventStore = request.app.state.events
        rows, truncated = events.between(begin, finish, where=spec.where,
                                         station_id=station_id, limit=MAX_EVENTS)
    try:
        result = compute(spec, rows, begin, finish, calendar)
    except CalendarError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    return {**result, "from": begin.isoformat(), "to": finish.isoformat(),
            "truncated": truncated, "timezone": str(calendar.zone or "local")}


@router.get("")
def list_metrics(request: Request) -> list[dict[str, Any]]:
    return [spec.model_dump(mode="json") for spec in _library(request).list()]


@router.get("/{name}")
def get_metric(request: Request, name: str) -> dict[str, Any]:
    try:
        return _library(request).get(name).model_dump(mode="json")
    except MetricNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except MetricInvalid as exc:
        raise HTTPException(422, detail=str(exc)) from exc


@router.put("/{name}")
def put_metric(request: Request, name: str, spec: MetricSpec) -> dict[str, Any]:
    if spec.name != name:
        raise HTTPException(422, detail="the name in the body must match the URL")
    return _library(request).put(spec).model_dump(mode="json")


@router.delete("/{name}", status_code=204)
def delete_metric(request: Request, name: str) -> None:
    try:
        _library(request).delete(name)
    except MetricNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc


@router.get("/{name}/values")
def metric_values(request: Request, name: str,
                  start: Annotated[datetime | None, Query(alias="from")] = None,
                  end: Annotated[datetime | None, Query(alias="to")] = None,
                  station_id: str | None = None) -> dict[str, Any]:
    try:
        spec = _library(request).get(name)
    except MetricNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except MetricInvalid as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    return _values(request, spec, start, end, station_id)


class MetricQuery(BaseModel):
    spec: MetricSpec
    start: datetime | None = Field(default=None, alias="from")
    end: datetime | None = Field(default=None, alias="to")
    station_id: str | None = None


@router.post("/query")
def query_metric(request: Request, body: MetricQuery) -> dict[str, Any]:
    """Values of an unsaved definition, e.g. while editing it."""
    return _values(request, body.spec, body.start, body.end, body.station_id)
