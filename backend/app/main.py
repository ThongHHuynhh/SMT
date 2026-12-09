"""FastAPI entry point: ``uvicorn app.main:create_app --factory``."""

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

import app.nodes  # noqa: F401 - registers built-in nodes
from app import __version__
from app.api.alert_routes import alert_router
from app.api.assist_routes import router as assist_router
from app.api.camera_routes import router as camera_router
from app.api.control_routes import router as control_router
from app.api.dashboard_routes import router as dashboard_router
from app.api.editor_routes import router as editor_router
from app.api.inspection_routes import inspection_router, occurrence_router
from app.api.learning_routes import router as learning_router
from app.api.library_routes import router as library_router
from app.api.live_routes import router as live_router
from app.api.metrics_routes import router as metrics_router
from app.api.model_call_routes import router as model_call_router
from app.api.pack_routes import pack_router
from app.api.routes import router
from app.api.sync_routes import router as sync_router
from app.assist.config import AssistStore
from app.assist.draft import Drafter
from app.assist.prompt import system_prompt_with_examples
from app.control.devices import DeviceStore
from app.control.stations import StationDeployments
from app.core.settings import Role, Settings, get_settings
from app.dashboard.store import LayoutStore
from app.edge.sync import EdgeSync
from app.learning.jobs import LearningJobs
from app.learning.service import Library
from app.library.annotations import LabelStore, ProcedureStore
from app.library.graphs import GraphLibrary
from app.library.videos import VideoLibrary
from app.metrics.calendar import Calendar, CalendarError, parse_shifts, site_zone
from app.metrics.library import MetricLibrary
from app.platform.deployments import DeploymentStore
from app.platform.packs import load_packs
from app.platform.registry import default_registry
from app.runtime.call_log import ModelCallLog
from app.runtime.camera_hub import CameraHub
from app.runtime.cameras import CameraStore, camera_for
from app.runtime.editor import EditorSession
from app.runtime.evidence import EvidenceWriter
from app.runtime.jobs import RunManager
from app.runtime.live import LiveManager
from app.runtime.notify import AlertWebhook
from app.storage.alerts import AlertStore
from app.storage.db import make_engine, upgrade_database
from app.storage.events import EventStore
from app.storage.queue import open_job_queue
from app.storage.records import RecordPruner, RecordStore

REPO_ROOT = Path(__file__).resolve().parents[2]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    engine = make_engine(settings.resolved_database_url)
    upgrade_database(engine)
    data = settings.data_dir
    events = EventStore(engine)
    alerts = AlertStore(engine)
    records = RecordStore(engine, keep_observations_days=settings.keep_observations_days,
                          keep_results_days=settings.keep_results_days)
    evidence = (EvidenceWriter(data / "evidence" / "alerts", keep=settings.evidence_keep)
                if settings.evidence_keep else None)
    webhook = (AlertWebhook(settings.alert_webhook, alerts, data / "alerts" / "webhook.json",
                            levels=list(settings.alert_webhook_levels))
               if settings.alert_webhook else None)
    videos = VideoLibrary(data / "videos", max_bytes=settings.max_upload_mb * 1024**2)
    gpu_lock = threading.Lock()  # one GPU job at a time: a background run or a teach job
    runs = RunManager(data / "runs", videos=videos, registry=default_registry, events=events,
                      station_id=settings.station_id, prototypes_dir=data / "prototypes",
                      examples_dir=data / "examples", gpu_lock=gpu_lock, alerts=alerts,
                      evidence=evidence, records=records)
    labels = LabelStore(data / "labels")
    procedures = ProcedureStore(data / "procedures")
    graphs = GraphLibrary(data / "graphs", seed_dir=REPO_ROOT / "configs" / "graphs")
    if settings.teach_worker == "queue" and settings.queue_backend == "memory":
        raise RuntimeError("VI_TEACH_WORKER=queue needs VI_QUEUE_BACKEND=sqs: a vi worker in "
                           "another process cannot see this process's in-memory queue")
    learning = LearningJobs(data / "learning", registry=default_registry,
                            library=Library(videos, labels, data / "prototypes", procedures),
                            load_graph=graphs.get, gpu_lock=gpu_lock,
                            mode="remote" if settings.teach_worker == "queue" else "local",
                            job_queue=open_job_queue(settings)
                            if settings.teach_worker == "queue" else None)
    deployments = DeploymentStore(settings.deployments_dir, default_registry,
                                  station_id=settings.station_id)
    model_calls = ModelCallLog()  # recent vision-model calls, in memory only
    # Cameras and Live monitoring belong to the edge; a cloud-only server has none. The hub
    # opens and closes cameras (Cameras page); Live and the editor's run only read them.
    hub = None if settings.role is Role.CLOUD else CameraHub(videos.path)
    camera_setup = None if hub is None else CameraStore(data / "cameras")
    live = None if hub is None else LiveManager(
        data / "live", deployments=deployments, registry=default_registry, events=events,
        videos=videos, station_id=settings.station_id, prototypes_dir=data / "prototypes",
        examples_dir=data / "examples", alerts=alerts, evidence=evidence, records=records,
        model_calls=model_calls, hub=hub)
    # The edge's link to the cloud: idle until `vi edge enroll` has run.
    sync = None if settings.role is Role.CLOUD else EdgeSync(
        data / "edge", deployments=deployments, events=events, registry=default_registry,
        station_id=settings.station_id, interval_s=settings.sync_s,
        prototypes_dir=data / "prototypes",
        on_sets_changed=live.reload if live is not None else None, alerts=alerts)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        pruner = RecordPruner(records)
        pruner.start()
        if evidence is not None:
            evidence.start()
        if webhook is not None:
            webhook.start()
        runs.start()
        learning.start()
        if live is not None:
            live.open()
        if sync is not None:
            sync.start()
        yield
        if sync is not None:
            sync.stop()
        editor.close()
        if live is not None:
            live.close()
        if hub is not None:
            hub.close_all()  # after its readers
        learning.stop()
        runs.stop()
        if webhook is not None:
            webhook.stop()
        if evidence is not None:
            evidence.stop()
        pruner.stop()

    api = FastAPI(title="Visual Intelligence", version=__version__, lifespan=lifespan)
    api.state.registry = default_registry
    api.state.events = events
    api.state.alerts = alerts
    api.state.records = records
    api.state.evidence = evidence
    api.state.deployments = deployments
    api.state.live = live
    api.state.cameras = camera_setup
    api.state.camera_hub = hub
    api.state.layouts = LayoutStore(data / "dashboards")
    api.state.editor = editor = EditorSession(
        default_registry, video_path=videos.path, hub=hub,
        resolve=None if live is None or camera_setup is None
        else lambda camera_id: camera_for(camera_id, live.config(), camera_setup),
        station_id=settings.station_id,
        prototypes_dir=data / "prototypes", examples_dir=data / "examples",
        model_calls=model_calls)
    api.state.model_calls = model_calls
    api.state.sync = sync
    api.state.videos = videos
    api.state.procedures = procedures
    api.state.labels = labels
    api.state.graphs = graphs
    api.state.packs = load_packs(REPO_ROOT / "configs" / "packs")
    api.state.runs = runs
    api.state.learning = learning
    api.state.metrics = MetricLibrary(data / "metrics", seed_dir=REPO_ROOT / "configs" / "metrics")
    assist = AssistStore(data / "assist")
    api.state.assist = assist
    api.state.drafter = Drafter(
        default_registry, system_prompt_with_examples(default_registry, REPO_ROOT / "configs"),
        assist.drafts_dir)
    try:  # a bad calendar setting disables metrics with a clear error, not the whole server
        api.state.calendar = Calendar(site_zone(settings.timezone), parse_shifts(settings.shifts))
    except CalendarError as exc:
        api.state.calendar, api.state.calendar_error = None, str(exc)
    api.include_router(router)
    api.include_router(alert_router)
    api.include_router(inspection_router)
    api.include_router(occurrence_router)
    api.include_router(pack_router)
    api.include_router(library_router)
    api.include_router(live_router)
    api.include_router(camera_router)
    api.include_router(dashboard_router)
    api.include_router(editor_router)
    api.include_router(model_call_router)
    api.include_router(metrics_router)
    api.include_router(assist_router)
    api.include_router(learning_router)
    if sync is not None:
        api.include_router(sync_router)
    if settings.role is not Role.EDGE:  # the cloud control plane
        api.state.devices = DeviceStore(engine)
        api.state.stations = StationDeployments(data / "stations", default_registry)
        api.include_router(control_router)
    api.add_exception_handler(RequestValidationError, _validation_error)

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "role": settings.role.value, "version": __version__}

    ui = REPO_ROOT / "frontend" / "dist"
    if ui.is_dir():
        api.mount("/", StaticFiles(directory=ui, html=True), name="ui")

    return api


async def _validation_error(request: Request, exc: Exception) -> Response:
    """FastAPI's 422, except that assistant requests never echo what was sent: the body
    may hold an API key."""
    assert isinstance(exc, RequestValidationError)
    if not request.url.path.startswith("/v1/assist"):
        return await request_validation_exception_handler(request, exc)
    detail = [{"loc": e.get("loc"), "msg": e.get("msg"), "type": e.get("type")}
              for e in exc.errors()]
    return JSONResponse({"detail": detail}, status_code=422)
