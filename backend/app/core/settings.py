"""Process settings, read once from environment variables prefixed ``VI_``."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Role(StrEnum):
    """Which part of the system this process runs.

    ``edge`` runs cameras and live inference next to the line, ``cloud`` runs the
    control plane on AWS, ``all`` runs both in one process (development and
    offline-only sites).
    """

    EDGE = "edge"
    CLOUD = "cloud"
    ALL = "all"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VI_", env_file=".env", extra="ignore")

    role: Role = Role.ALL
    data_dir: Path = Path("data")
    database_url: str | None = None
    station_id: str = "station-1"
    max_upload_mb: int = 4096
    # Downloaded model weights; default <data_dir>/models. Process-wide like the
    # Hugging Face cache: model loaders read it from get_settings() (VI_MODEL_DIR).
    model_dir: Path | None = None

    @property
    def models_dir(self) -> Path:
        return self.model_dir or self.data_dir / "models"

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.data_dir / 'vi.db').as_posix()}"

    @property
    def deployments_dir(self) -> Path:
        return self.data_dir / "deployments"


@lru_cache
def get_settings() -> Settings:
    return Settings()
