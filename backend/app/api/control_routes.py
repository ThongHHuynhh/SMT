"""HTTP API v1, cloud control plane (F8): devices, deployments per station, and the
endpoints edge PCs call with their device token (``/v1/edge/...``).

Served when ``VI_ROLE`` is ``cloud`` or ``all``. The device and station endpoints have no
login, like the rest of this API: keep the cloud behind a VPN or an authenticating proxy
until user accounts exist. Edge endpoints need ``Authorization: Bearer <device token>``.
"""

import hashlib
import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.exc import DataError, IntegrityError

from app.control.devices import Device, DeviceNotFound, DeviceStore, EnrollError
from app.control.stations import StationDeployments
from app.core.names import is_safe_name
from app.learning.prototypes import PrototypeError, PrototypeSet, set_version, to_bundle
from app.learning.service import prototype_names
from app.platform.deployments import DeploymentNotFound, DeploymentStore
from app.platform.graph import GraphError, parse_graph
from app.storage.alerts import AlertIn, AlertStore
from app.storage.events import EventIn, EventStore

router = APIRouter(prefix="/v1")
MAX_PUSH = 1000  # events per push


def _devices(request: Request) -> DeviceStore:
    store: DeviceStore = request.app.state.devices
    return store


def _stations(request: Request) -> StationDeployments:
    stations: StationDeployments = request.app.state.stations
    return stations


def _station(request: Request, station_id: str) -> DeploymentStore:
    if not is_safe_name(station_id):
        raise HTTPException(422, detail="station ids use 1-64 letters, digits, - or _")
    return _stations(request).store(station_id)


# -- devices -------------------------------------------------------------------

class AddDevice(BaseModel):
    station_id: str = Field(min_length=1, max_length=64)
    name: str = Field(default="", max_length=120)


@router.post("/devices", status_code=201)
def add_device(request: Request, body: AddDevice) -> dict[str, Any]:
    """A device waiting to enroll and its one-time code (shown only here)."""
    try:
        device, code = _devices(request).add(body.station_id, body.name)
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    return {**device, "code": code}


@router.get("/devices")
def list_devices(request: Request, station_id: str | None = None) -> list[dict[str, Any]]:
    return _devices(request).list(station_id)


@router.post("/devices/{device_id}/revoke")
def revoke_device(request: Request, device_id: str) -> dict[str, Any]:
    try:
        return _devices(request).revoke(device_id)
    except DeviceNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc


# -- deployments per station ---------------------------------------------------

@router.get("/stations")
def list_stations(request: Request) -> list[dict[str, Any]]:
    """Stations with deployments or devices, with the active revision."""
    rows = {s["station_id"]: s for s in _stations(request).stations()}
    for device in _devices(request).list():
        rows.setdefault(device["station_id"], {"station_id": device["station_id"],
                                               "active_revision": None, "graph_name": None})
    return [rows[k] for k in sorted(rows)]


class StationDeploy(BaseModel):
    graph: dict[str, Any]
    note: str = Field(default="", max_length=500)


@router.post("/stations/{station_id}/deployments", status_code=201,
             responses={200: {"description": "Graph equals the active one; nothing changed."}})
def deploy_to_station(request: Request, response: Response, station_id: str,
                      body: StationDeploy) -> dict[str, Any]:
    """Deploy a graph to a station; its edge PC pulls it within its sync interval."""
    store = _station(request, station_id)
    try:
        deployment, created = store.deploy(parse_graph(body.graph), note=body.note)
    except GraphError as exc:
        raise HTTPException(422, detail={"issues": [i.to_dict() for i in exc.issues]}) from exc
    if not created:
        response.status_code = 200
    return deployment.model_dump(mode="json")


@router.get("/stations/{station_id}/deployments")
def station_history(request: Request, station_id: str) -> dict[str, Any]:
    store = _station(request, station_id)
    active = store.active()
    return {"active_revision": active.revision if active else None, "revisions": store.history()}


class StationRollback(BaseModel):
    revision: int | None = None


@router.post("/stations/{station_id}/deployments/rollback", status_code=201)
def station_rollback(request: Request, station_id: str, body: StationRollback) -> dict[str, Any]:
    try:
        return _station(request, station_id).rollback(body.revision).model_dump(mode="json")
    except DeploymentNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except GraphError as exc:
        raise HTTPException(422, detail={"issues": [i.to_dict() for i in exc.issues]}) from exc


# -- edge endpoints --------------------------------------------------------------

def device(request: Request,
           authorization: Annotated[str | None, Header()] = None) -> Device:
    scheme, _, token = (authorization or "").partition(" ")
    found = _devices(request).authenticate(token.strip()) if scheme.lower() == "bearer" else None
    if found is None:
        raise HTTPException(401, detail="unknown or revoked device token",
                            headers={"WWW-Authenticate": "Bearer"})
    return found


DeviceDep = Annotated[Device, Depends(device)]


class Enroll(BaseModel):
    code: str = Field(min_length=1, max_length=64)
    station_id: str = Field(min_length=1, max_length=64)


@router.post("/edge/enroll")
def enroll(request: Request, body: Enroll) -> dict[str, Any]:
    """Trade a one-time code for this device's token (sent only here)."""
    try:
        found, token = _devices(request).enroll(body.code, body.station_id)
    except EnrollError as exc:
        raise HTTPException(403, detail=str(exc)) from exc
    return {"device_id": found.device_id, "station_id": found.station_id, "name": found.name,
            "token": token}


@router.get("/edge/whoami")
def whoami(found: DeviceDep) -> dict[str, Any]:
    return {"device_id": found.device_id, "station_id": found.station_id, "name": found.name}


@router.get("/edge/deployment", responses={204: {"description": "Nothing new."}})
def edge_deployment(request: Request, found: DeviceDep, after: int | None = None) -> Any:
    """The station's active deployment, or 204 when nothing is deployed or ``after`` is
    already the active revision."""
    stations = _stations(request)
    active = stations.store(found.station_id).active() if stations.has(found.station_id) \
        else None
    if active is None or active.revision == after:
        return Response(status_code=204)
    body = active.model_dump_json().encode("utf-8")
    # The edge checks what it received against this before it deploys.
    return Response(body, media_type="application/json",
                    headers={"X-Content-SHA256": hashlib.sha256(body).hexdigest()})


@router.get("/edge/prototypes/{name}", responses={204: {"description": "Edge has it."}})
def edge_prototypes(request: Request, found: DeviceDep, name: str,
                    have: str | None = None) -> Any:
    """A taught set the station's active deployment uses, as one JSON bundle (with header
    X-Content-SHA256); 204 when ``have`` is already its version. Sets the station's graph
    does not use are not served."""
    stations = _stations(request)
    active = stations.store(found.station_id).active() if stations.has(found.station_id) \
        else None
    if active is None or name not in prototype_names(active.graph):
        raise HTTPException(404, detail=f"the station's deployment does not use set {name!r}")
    try:
        prototypes = PrototypeSet.load(request.app.state.learning.library.prototypes_dir, name)
    except (PrototypeError, OSError, ValueError, KeyError) as exc:
        raise HTTPException(404, detail=f"taught set {name!r} cannot be read: {exc}") from exc
    if have is not None and have == set_version(prototypes):
        return Response(status_code=204)
    body = json.dumps(to_bundle(prototypes)).encode("utf-8")
    return Response(body, media_type="application/json",
                    headers={"X-Content-SHA256": hashlib.sha256(body).hexdigest()})


class Push(BaseModel):
    events: list[dict[str, Any]] = Field(max_length=MAX_PUSH)


@router.post("/edge/events")
def push_events(request: Request, found: DeviceDep, body: Push) -> dict[str, Any]:
    """Store events from the edge; ids already stored are skipped (a resend is harmless).
    Events are filed under the device's station, whatever station they name. Events that
    do not fit are listed in ``rejected`` and the rest are stored, so one bad event never
    blocks the edge's outbox."""
    good: list[EventIn] = []
    rejected: list[dict[str, Any]] = []
    for row in body.events:
        try:
            good.append(EventIn.model_validate(row))
        except ValidationError as exc:
            rejected.append({"event_id": str(row.get("event_id", ""))[:64],
                             "error": "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
                                                for e in exc.errors()[:3])})
    events: EventStore = request.app.state.events
    # A row the database refuses for its content (DataError, IntegrityError) is rejected and
    # the others stored one by one. Any other database error (down, timeout) fails the
    # request, so the edge keeps the batch and sends it again.
    try:
        inserted = events.import_rows(good, station_id=found.station_id)
    except (DataError, IntegrityError):
        inserted = 0
        for event in good:
            try:
                inserted += events.import_rows([event], station_id=found.station_id)
            except (DataError, IntegrityError) as exc:
                cause = getattr(exc, "orig", None) or exc
                rejected.append({"event_id": event.event_id,
                                 "error": f"database: {type(cause).__name__}"})
    return {"received": len(body.events), "inserted": inserted, "rejected": rejected}


class AlertPush(BaseModel):
    alerts: list[dict[str, Any]] = Field(max_length=MAX_PUSH)


@router.post("/edge/alerts")
def push_alerts(request: Request, found: DeviceDep, body: AlertPush) -> dict[str, Any]:
    """Store alerts from the edge under the device's station. A known alert takes the sent
    copy only when it changed later than the stored one, so resends and old copies change
    nothing. Alerts that do not fit are listed in ``rejected``; the rest are stored."""
    good: list[AlertIn] = []
    rejected: list[dict[str, Any]] = []
    for row in body.alerts:
        try:
            good.append(AlertIn.model_validate(row))
        except ValidationError as exc:
            rejected.append({"alert_id": str(row.get("alert_id", ""))[:32],
                             "error": "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
                                                for e in exc.errors()[:3])})
    alerts: AlertStore = request.app.state.alerts
    stored = 0
    try:
        stored = alerts.import_rows(good, station_id=found.station_id)
    except (DataError, IntegrityError):
        for alert in good:  # one by one, so one bad row never blocks the rest
            try:
                stored += alerts.import_rows([alert], station_id=found.station_id)
            except (DataError, IntegrityError) as exc:
                cause = getattr(exc, "orig", None) or exc
                rejected.append({"alert_id": alert.alert_id,
                                 "error": f"database: {type(cause).__name__}"})
    return {"received": len(body.alerts), "stored": stored, "rejected": rejected}
