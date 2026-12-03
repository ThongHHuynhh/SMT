"""What a node handler can see while it runs."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from app.platform.types import Clip, Event


class ExecutionMode(StrEnum):
    """``preview`` runs a graph for the editor; nodes with external effects are skipped."""

    PREVIEW = "preview"
    DEPLOYED = "deployed"


class FrameReader(Protocol):
    max_seconds: float

    def window(self, seconds: float, *, end_ts: float | None = None,
               sample_fps: float | None = None) -> Clip | None: ...


class EventWriter(Protocol):
    def write(self, events: Sequence[Event], *, station_id: str,
              deployment_revision: int | None) -> int: ...


@dataclass(frozen=True, slots=True)
class Services:
    """Runtime services handed to nodes. Kept as protocols so nodes never import runtime code."""

    station_id: str = "station-1"
    deployment_revision: int | None = None
    frames: dict[str, FrameReader] = field(default_factory=dict)
    events: EventWriter | None = None
    prototypes_dir: Path | None = None  # where taught prototype sets live
    examples_dir: Path | None = None  # example picture sets (Match examples)


@dataclass(slots=True)
class NodeContext:
    node_id: str
    tick_ts: float
    mode: ExecutionMode
    services: Services
    state: Any = None


class NodeSkip(Exception):  # noqa: N818 - a control signal, not an error
    """Raised by a handler that has nothing to do this tick. Downstream nodes are skipped too."""
