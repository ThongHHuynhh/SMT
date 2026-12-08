"""How each node of a deployed workflow behaved, one row per node per minute (dashboard).

The live run adds every tick to a ``NodeStatsRollup`` in memory; finished minutes go to the
``node_stats`` table (migration 0007). A minute written twice (a restart inside it) adds up;
its p95 is the larger of the two, an upper bound rather than a recomputation.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.platform.engine import NodeRun, NodeStatus
from app.platform.types import Event
from app.storage.events import Base

ERROR_LIMIT = 512


class NodeStatsRow(Base):
    """Mirrors migration 0007."""

    __tablename__ = "node_stats"

    station_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    deployment_revision: Mapped[int] = mapped_column(Integer, primary_key=True)
    node_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    minute: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    runs: Mapped[int] = mapped_column(Integer)
    ok: Mapped[int] = mapped_column(Integer)
    failed: Mapped[int] = mapped_column(Integer)
    skipped: Mapped[int] = mapped_column(Integer)
    ms_sum: Mapped[float] = mapped_column(Float)
    ms_p95: Mapped[float] = mapped_column(Float)
    ms_max: Mapped[float] = mapped_column(Float)
    events: Mapped[int] = mapped_column(Integer)
    last_error: Mapped[str | None] = mapped_column(String(ERROR_LIMIT))


@dataclass(slots=True)
class _Minute:
    runs: int = 0
    ok: int = 0
    failed: int = 0
    skipped: int = 0
    ms: list[float] = field(default_factory=list)  # at most one per tick: bounded by tick rate
    events: int = 0
    last_error: str | None = None


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


class NodeStatsRollup:
    """Per node per wall-clock minute: runs by status, run time, events emitted. Not
    thread-safe: the caller holds its own lock."""

    def __init__(self, station_id: str, revision: int) -> None:
        self.station_id, self.revision = station_id, revision
        self._open: dict[tuple[int, str], _Minute] = {}

    def add(self, wall: float, runs: Mapping[str, NodeRun],
            outputs: Mapping[str, Mapping[str, Any]]) -> None:
        minute = int(wall // 60) * 60
        for node_id, run in runs.items():
            acc = self._open.setdefault((minute, node_id), _Minute())
            acc.runs += 1
            if run.status is NodeStatus.OK:
                acc.ok += 1
            elif run.status is NodeStatus.FAILED:
                acc.failed += 1
                acc.last_error = run.message[:ERROR_LIMIT] or "failed"
            else:
                acc.skipped += 1
            acc.ms.append(run.duration_ms)
            acc.events += sum(1 for value in outputs.get(node_id, {}).values()
                              if isinstance(value, list)
                              for e in value if isinstance(e, Event) and e.node_id == node_id)

    def take(self, now: float | None = None) -> list[dict[str, Any]]:
        """Rows of the minutes before ``now``'s minute (all of them when ``now`` is None)."""
        current = None if now is None else int(now // 60) * 60
        done = [key for key in self._open if current is None or key[0] < current]
        rows = []
        for key in sorted(done):
            minute, node_id = key
            acc = self._open.pop(key)
            rows.append({
                "station_id": self.station_id, "deployment_revision": self.revision,
                "node_id": node_id, "minute": datetime.fromtimestamp(minute, UTC),
                "runs": acc.runs, "ok": acc.ok, "failed": acc.failed, "skipped": acc.skipped,
                "ms_sum": round(sum(acc.ms), 3), "ms_p95": round(p95(acc.ms), 3),
                "ms_max": round(max(acc.ms, default=0.0), 3), "events": acc.events,
                "last_error": acc.last_error})
        return rows
