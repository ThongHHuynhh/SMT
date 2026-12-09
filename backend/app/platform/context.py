"""What a node handler can see while it runs."""

from collections.abc import Callable, Sequence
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


class EvidenceSink(Protocol):
    def save(self, alert_id: str, clip: Clip) -> bool: ...


class ObservationReader(Protocol):
    """Recorded observations for a replay: those that became available by ``until_ts`` and
    were not given to ``reader_id`` before (``Observation`` records, oldest first)."""

    def due(self, reader_id: str, until_ts: float) -> Sequence[Any]: ...


class RecordWriter(Protocol):
    """Stores observations, state transitions and inspections (``app.storage.records``)."""

    def write_observations(self, observations: Sequence[Any], *, station_id: str,
                           deployment_revision: int | None) -> int: ...

    def write_transitions(self, updates: Sequence[Any], *,
                          deployment_revision: int | None) -> int: ...

    def write_inspection_events(self, events: Sequence[Event], *, station_id: str,
                                deployment_revision: int | None) -> int: ...

    def write_occurrences(self, updates: Sequence[Any], *, station_id: str,
                          deployment_revision: int | None) -> int: ...

    def write_raw_results(self, results: Sequence[Any], *, station_id: str) -> int: ...


class AlertWriter(Protocol):
    def raise_alerts(self, ops: Sequence["AlertOp"]) -> list[str]: ...


@dataclass(frozen=True, slots=True)
class AlertDraft:
    """An alert the event manager raises for one event (see ``app.storage.alerts``)."""

    rule: str
    level: str
    message: str
    event: Event
    station_id: str
    deployment_revision: int | None


@dataclass(frozen=True, slots=True)
class AlertOp:
    """A new alert with this id, or (``merge``) a repeat to add to alert ``alert_id``."""

    draft: AlertDraft
    alert_id: str
    merge: bool
    cooldown_s: float = 0.0  # the rule's: how near a repeat must be to join an alert


@dataclass(frozen=True, slots=True)
class Services:
    """Runtime services handed to nodes. Kept as protocols so nodes never import runtime code."""

    station_id: str = "station-1"
    deployment_revision: int | None = None
    frames: dict[str, FrameReader] = field(default_factory=dict)
    events: EventWriter | None = None
    prototypes_dir: Path | None = None  # where taught prototype sets live
    examples_dir: Path | None = None  # example picture sets (Match examples)
    alerts: AlertWriter | None = None  # alert records (event manager)
    evidence: EvidenceSink | None = None  # alert clips; new fields go last: positional callers
    observations: ObservationReader | None = None  # recorded observations (replay only)
    graph_hash: str | None = None  # of the running graph; the engine fills it in
    records: RecordWriter | None = None  # observations, transitions, inspections
    # node id -> pack id@version that added it (from the graph's ui; the engine fills it in)
    node_packs: dict[str, str] = field(default_factory=dict)
    # Jobs waiting or running on the engine's async worker (the engine fills it in), so a
    # source can hold back instead of overflowing the model queue.
    async_load: Callable[[], int] | None = None
    # Vision-model calls kept in memory for Results → Model calls
    # (``app.platform.model_calls.ModelCallSink``); None: not kept.
    model_calls: Any = None


@dataclass(slots=True)
class NodeContext:
    node_id: str
    tick_ts: float
    mode: ExecutionMode
    services: Services
    state: Any = None


class NodeSkip(Exception):  # noqa: N818 - a control signal, not an error
    """Raised by a handler that has nothing to do this tick. Downstream nodes are skipped too."""
