"""FastAPI entry point: ``uvicorn app.main:create_app --factory``."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

import app.nodes  # noqa: F401 - registers built-in nodes
from app import __version__
from app.api.library_routes import router as library_router
from app.api.routes import router
from app.core.settings import Settings, get_settings
from app.library.annotations import LabelStore, ProcedureStore
from app.library.graphs import GraphLibrary
from app.library.videos import VideoLibrary
from app.platform.deployments import DeploymentStore
from app.platform.registry import default_registry
from app.runtime.jobs import RunManager
from app.storage.db import make_engine, upgrade_database
from app.storage.events import EventStore

REPO_ROOT = Path(__file__).resolve().parents[2]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    engine = make_engine(settings.resolved_database_url)
    upgrade_database(engine)
    data = settings.data_dir
    events = EventStore(engine)
    videos = VideoLibrary(data / "videos", max_bytes=settings.max_upload_mb * 1024**2)
    runs = RunManager(data / "runs", videos=videos, registry=default_registry, events=events,
                      station_id=settings.station_id, prototypes_dir=data / "prototypes")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        runs.start()
        yield
        runs.stop()

    api = FastAPI(title="Visual Intelligence", version=__version__, lifespan=lifespan)
    api.state.registry = default_registry
    api.state.events = events
    api.state.deployments = DeploymentStore(settings.deployments_dir, default_registry,
                                            station_id=settings.station_id)
    api.state.videos = videos
    api.state.procedures = ProcedureStore(data / "procedures")
    api.state.labels = LabelStore(data / "labels")
    api.state.graphs = GraphLibrary(data / "graphs", seed_dir=REPO_ROOT / "configs" / "graphs")
    api.state.runs = runs
    api.include_router(router)
    api.include_router(library_router)

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "role": settings.role.value, "version": __version__}

    ui = REPO_ROOT / "frontend" / "dist"
    if ui.is_dir():
        api.mount("/", StaticFiles(directory=ui, html=True), name="ui")

    return api
