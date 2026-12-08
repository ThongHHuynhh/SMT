"""HTTP API v1 for dashboards: what can be shown (tree), saved layouts, widget data."""

from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.dashboard.layout import Layout, Level, Widget
from app.dashboard.query import Scope, Stores, widget_data
from app.dashboard.store import LayoutError, LayoutStore
from app.platform.deployments import DeploymentStore
from app.platform.registry import Registry

router = APIRouter(prefix="/v1/dashboard")
MAX_BATCH = 40
Key = Annotated[str, Query(min_length=1, max_length=200)]


def _layouts(request: Request) -> LayoutStore:
    store: LayoutStore = request.app.state.layouts
    return store


def _stores(request: Request) -> Stores:
    calendar = getattr(request.app.state, "calendar", None)
    if calendar is None:
        raise HTTPException(500, detail=f"site calendar is invalid: "
                                        f"{request.app.state.calendar_error}")
    return Stores(events=request.app.state.events, records=request.app.state.records,
                  deployments=request.app.state.deployments, calendar=calendar)


@router.get("/tree")
def tree(request: Request) -> dict[str, Any]:
    """The station this PC runs, its cameras (as results name them, with the device set up
    for each source) and every deployed workflow with its revisions and latest nodes."""
    deployments: DeploymentStore = request.app.state.deployments
    registry: Registry = request.app.state.registry
    active = deployments.active()
    workflows: dict[str, dict[str, Any]] = {}
    for s in sorted((s for s in deployments.history() if "error" not in s),
                    key=lambda s: int(s["revision"])):
        key = s.get("workflow") or s.get("graph_name") or f"revision {s['revision']}"
        entry = workflows.setdefault(key, {"key": key, "revisions": []})
        entry["revisions"].append(int(s["revision"]))
        entry["title"] = s.get("graph_name") or key
        entry["latest"] = int(s["revision"])
        entry["deployed_at"] = s.get("deployed_at")
    for entry in workflows.values():
        entry["active"] = active is not None and active.revision in entry["revisions"]
        graph = deployments.get(entry["latest"]).graph
        entry["nodes"] = [{"id": n.id, "type": n.type,
                           "title": (spec.title if (spec := registry.get(n.type)) else n.type)}
                          for n in graph.nodes]
    ordered = sorted(workflows.values(),
                     key=lambda w: (not w["active"], -int(w["latest"])))
    return {"station": {"id": deployments.station_id}, "cameras": _cameras(request, active),
            "workflows": ordered, "active_revision": active.revision if active else None}


def _cameras(request: Request, active: Any) -> list[dict[str, Any]]:
    live = request.app.state.live
    if live is None:
        return []
    config = live.config()
    if config.cameras:
        pairs = [(c.id, c.source) for c in config.cameras]
    else:
        roles = sorted({str(n.params.get("camera_id", "cam0")) for n in active.graph.nodes
                        if n.type == "input.window"}) if active else []
        pairs = [(roles[0] if roles else "cam0", config.source)]
    setup = request.app.state.cameras.get() if request.app.state.cameras is not None else None
    devices = {c.source: c for c in setup.cameras} if setup else {}
    out = []
    for camera_id, source in pairs:
        device = devices.get(source)
        out.append({"id": camera_id, "source": source,
                    "device": device.id if device else None,
                    "name": (device.name or device.id) if device else source})
    return out


@router.get("/layout")
def get_layout(request: Request, level: Level, key: Key) -> dict[str, Any]:
    return _layouts(request).get(level, key)


@router.put("/layout")
def put_layout(request: Request, level: Level, key: Key, layout: Layout) -> dict[str, Any]:
    try:
        return _layouts(request).put(level, key, layout.model_dump(mode="json"))
    except LayoutError as exc:
        raise HTTPException(422, detail=str(exc)) from exc


@router.delete("/layout")
def reset_layout(request: Request, level: Level, key: Key) -> dict[str, Any]:
    return _layouts(request).reset(level, key)


class DataRequest(BaseModel):
    scope: Scope = Field(default_factory=Scope)
    widgets: list[Widget] = Field(max_length=MAX_BATCH)


@router.post("/data")
def data(request: Request, body: DataRequest) -> dict[str, Any]:
    """Every widget's data in one call, keyed by widget id; a widget that fails says why
    without hiding the others."""
    stores = _stores(request)
    now = datetime.now(UTC)
    out: dict[str, Any] = {}
    for widget in body.widgets:
        try:
            out[widget.id] = widget_data(widget, body.scope, stores, now)
        except Exception as exc:  # one broken widget must not blank the dashboard
            out[widget.id] = {"error": f"{type(exc).__name__}: {exc}"}
    return {"at": now.isoformat(), "widgets": out}
