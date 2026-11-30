"""FastAPI entry point: ``uvicorn app.main:create_app --factory``."""

from fastapi import FastAPI

import app.nodes  # noqa: F401 - registers built-in nodes
from app import __version__
from app.api.routes import router
from app.core.settings import Settings, get_settings
from app.platform.deployments import DeploymentStore
from app.platform.registry import default_registry
from app.storage.db import make_engine, upgrade_database
from app.storage.events import EventStore


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    engine = make_engine(settings.resolved_database_url)
    upgrade_database(engine)

    api = FastAPI(title="Visual Intelligence", version=__version__)
    api.state.registry = default_registry
    api.state.events = EventStore(engine)
    api.state.deployments = DeploymentStore(settings.deployments_dir, default_registry,
                                            station_id=settings.station_id)
    api.include_router(router)

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "role": settings.role.value, "version": __version__}

    return api

