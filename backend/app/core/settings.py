"""Process settings, read once from environment variables prefixed ``VI_``."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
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
    # Site calendar for metrics. timezone: IANA name ("Europe/London"); empty = this
    # machine's zone. shifts: JSON list of "HH:MM-HH:MM" covering the day exactly once.
    timezone: str = ""
    shifts: list[str] = ["06:00-14:00", "14:00-22:00", "22:00-06:00"]
    # Downloaded model weights; default <data_dir>/models. Process-wide like the
    # Hugging Face cache: model loaders read it from get_settings() (VI_MODEL_DIR).
    model_dir: Path | None = None
    # OpenAI-compatible server for vision models that run outside this process (the
    # "via Ollama" choices of Ask about picture). Set by the operator, never by a graph,
    # so a graph cannot send camera pictures elsewhere (VI_VLM_URL).
    vlm_url: str = "http://127.0.0.1:11434/v1"
    # The model the "on a server" choice asks there (VI_VLM_MODEL), e.g. "qwen3-vl:8b" on
    # Ollama or "Qwen/Qwen3-VL-8B-Instruct" on vLLM. The "via Ollama" choice stays qwen3-vl:2b.
    vlm_model: str = Field(default="qwen3-vl:2b", min_length=1, max_length=200)
    # F8 storage. Blobs: "local" (<data_dir>/blobs) or "s3" (VI_S3_BUCKET, VI_S3_PREFIX).
    # Job queue: "memory" (in this process) or "sqs" (VI_SQS_QUEUE_URL). AWS needs the aws
    # extra; credentials come from the usual AWS variables or instance role.
    # VI_AWS_ENDPOINT_URL points both at a stand-in (moto, LocalStack) instead of AWS.
    blob_backend: Literal["local", "s3"] = "local"
    s3_bucket: str = ""
    s3_prefix: str = ""
    queue_backend: Literal["memory", "sqs"] = "memory"
    sqs_queue_url: str = ""
    aws_region: str = ""
    aws_endpoint_url: str = ""
    # Teach, benchmark and draft jobs: "local" (this server's own worker thread) or "queue"
    # (sent to the job queue, run by `vi worker` on a GPU machine sharing the data folder;
    # needs VI_QUEUE_BACKEND=sqs).
    teach_worker: Literal["local", "queue"] = "local"
    # Edge: seconds between pulls of the deployment and pushes of events (once enrolled).
    sync_s: float = Field(default=10.0, ge=1.0, le=3600.0)
    # Alerts: POST each new alert of these levels to this URL (empty: no webhook), and keep
    # this many evidence clips (the seconds before each new "alert"-level alert; 0: none).
    alert_webhook: str = ""
    alert_webhook_levels: list[Literal["warn", "alert"]] = ["alert"]
    evidence_keep: int = Field(default=500, ge=0, le=100_000)
    # Observations are kept this many days; state transitions and inspections this many.
    keep_observations_days: int = Field(default=30, ge=1, le=3650)
    keep_results_days: int = Field(default=365, ge=1, le=3650)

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

    @property
    def blobs_dir(self) -> Path:
        return self.data_dir / "blobs"


@lru_cache
def get_settings() -> Settings:
    return Settings()
