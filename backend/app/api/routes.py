"""HTTP API v1: node catalogue, model catalogue, graph validation, deployments, events."""

from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException, Query, Request, Response
from pydantic import AfterValidator, BaseModel, Field, ValidationError

from app.core.names import check_safe_name
from app.models.catalog import default_catalog
from app.platform.deployments import DeploymentNotFound, DeploymentStore
from app.platform.filters import EventFilter
from app.platform.graph import GraphError, compile_graph, parse_graph
from app.platform.registry import Registry
from app.platform.types import EventCategory
from app.storage.events import EventStore

router = APIRouter(prefix="/v1")


def _registry(request: Request) -> Registry:
    registry: Registry = request.app.state.registry
    return registry


def _deployments(request: Request) -> DeploymentStore:
    store: DeploymentStore = request.app.state.deployments
    return store


def _events(request: Request) -> EventStore:
    store: EventStore = request.app.state.events
    return store


def _issues(exc: GraphError) -> list[dict[str, Any]]:
    return [issue.to_dict() for issue in exc.issues]


@router.get("/nodes")
def nodes(request: Request) -> dict[str, Any]:
    return _registry(request).catalog()


@router.get("/models")
def models() -> dict[str, Any]:
    """Models each function block can run: licence, source, install extra, installed."""
    return default_catalog.to_dict()


@router.post("/graphs/validate")
def validate(request: Request, graph: Annotated[dict[str, Any], Body()]) -> dict[str, Any]:
    try:
        compiled = compile_graph(parse_graph(graph), _registry(request))
    except GraphError as exc:
        return {"valid": False, "issues": _issues(exc), "hash": None}
    return {"valid": True, "issues": [i.to_dict() for i in compiled.warnings],
            "hash": compiled.hash}


class DeployRequest(BaseModel):
    graph: dict[str, Any]
    note: str = ""
    workflow: Annotated[str, AfterValidator(check_safe_name)] | None = Field(
        default=None, description="The saved workflow it comes from (graph library name).")


@router.post("/deployments", status_code=201,
             responses={200: {"description": "Graph equals the active one; nothing changed."}})
def deploy(request: Request, response: Response, body: DeployRequest) -> dict[str, Any]:
    try:
        deployment, created = _deployments(request).deploy(
            parse_graph(body.graph), note=body.note, workflow=body.workflow)
    except GraphError as exc:
        raise HTTPException(422, detail={"issues": _issues(exc)}) from exc
    if not created:
        response.status_code = 200
    return deployment.model_dump(mode="json")


@router.get("/deployments")
def history(request: Request) -> dict[str, Any]:
    store = _deployments(request)
    active = store.active()
    return {"active_revision": active.revision if active else None, "revisions": store.history()}


@router.get("/deployments/active")
def active(request: Request) -> dict[str, Any]:
    deployment = _deployments(request).active()
    if deployment is None:
        raise HTTPException(404, detail="nothing is deployed")
    return deployment.model_dump(mode="json")


@router.get("/deployments/{revision}")
def revision(request: Request, revision: int) -> dict[str, Any]:
    try:
        return _deployments(request).get(revision).model_dump(mode="json")
    except DeploymentNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc


class RollbackRequest(BaseModel):
    revision: int | None = None


@router.post("/deployments/rollback", status_code=201)
def rollback(request: Request, body: RollbackRequest) -> dict[str, Any]:
    try:
        deployment = _deployments(request).rollback(body.revision)
    except DeploymentNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except GraphError as exc:
        raise HTTPException(422, detail={"issues": _issues(exc)}) from exc
    return deployment.model_dump(mode="json")


@router.get("/events")
def events(request: Request, limit: Annotated[int, Query(ge=1, le=1000)] = 100,
           category: Annotated[list[EventCategory] | None, Query()] = None,
           subject: str | None = None, track_id: str | None = None,
           zone_id: str | None = None, action: str | None = None,
           camera_id: str | None = None, station_id: str | None = None
           ) -> list[dict[str, Any]]:
    """Newest first. ``category`` may repeat (any of them); text filters take * and ?."""
    try:
        where = EventFilter(categories=category or [], subject=subject or None,
                            track_id=track_id or None, zone_id=zone_id or None,
                            action=action or None, camera_id=camera_id or None)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
    return _events(request).recent(limit=limit, where=where, station_id=station_id)
