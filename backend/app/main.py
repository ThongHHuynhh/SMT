"""FastAPI entry point: ``uvicorn app.main:app``."""

from fastapi import FastAPI

from app import __version__
from app.core.settings import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Visual Intelligence", version=__version__)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "role": settings.role.value, "version": __version__}

    return app


app = create_app()
