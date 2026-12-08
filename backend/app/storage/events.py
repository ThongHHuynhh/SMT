"""Event table and store. Writes are idempotent on ``event_id``.

With ``outbox`` on (an edge enrolled with the cloud), every write also queues the event
ids in ``event_outbox`` in the same transaction; the edge sync pushes them in batches and
removes them once the cloud has them. The cloud stores pushed rows with ``import_rows``,
skipping ids it already has, so a resend after a lost reply is harmless.
"""

import json
import math
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator
from sqlalchemy import (
    JSON,
    ColumnElement,
    DateTime,
    Engine,
    Float,
    Index,
    Integer,
    String,
    delete,
    func,
    select,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from app.platform.filters import EventFilter
from app.platform.types import Event


class ReviewStatus(StrEnum):
    UNREVIEWED = "unreviewed"
    CONFIRMED = "confirmed"
    CORRECTED = "corrected"


class Base(DeclarativeBase):
    pass


class EventRow(Base):
    """Mirrors migrations 0001-0002 and 0007. Change both together, through a new migration."""

    __tablename__ = "events"
    __table_args__ = (
        Index("ix_events_recorded_at", "recorded_at"),
        Index("ix_events_station_category", "station_id", "category"),
        Index("ix_events_station_zone", "station_id", "zone_id"),
        Index("ix_events_node", "deployment_revision", "node_id"),
    )

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    category: Mapped[str] = mapped_column(String(64))
    ts: Mapped[float] = mapped_column(Float)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    station_id: Mapped[str] = mapped_column(String(64))
    camera_id: Mapped[str] = mapped_column(String(64))
    deployment_revision: Mapped[int | None] = mapped_column(Integer)
    verification: Mapped[str] = mapped_column(String(32))
    review_status: Mapped[str] = mapped_column(String(32))
    score: Mapped[float | None] = mapped_column(Float)
    recipe_id: Mapped[str | None] = mapped_column(String(128))
    recipe_version: Mapped[int | None] = mapped_column(Integer)
    cycle_id: Mapped[str | None] = mapped_column(String(64))
    product_id: Mapped[str | None] = mapped_column(String(64))
    observed_action: Mapped[str | None] = mapped_column(String(256))
    expected_action: Mapped[str | None] = mapped_column(String(256))
    model_version: Mapped[str | None] = mapped_column(String(128))
    clip_path: Mapped[str | None] = mapped_column(String(512))
    evidence: Mapped[dict[str, Any]] = mapped_column(JSON)
    subject: Mapped[str | None] = mapped_column(String(128))
    track_id: Mapped[str | None] = mapped_column(String(64))
    zone_id: Mapped[str | None] = mapped_column(String(64))
    node_id: Mapped[str | None] = mapped_column(String(64))  # the node that emitted it


class OutboxRow(Base):
    """Mirrors migration 0003: events stored here and not yet pushed to the cloud."""

    __tablename__ = "event_outbox"
    __table_args__ = (Index("ix_event_outbox_queued_at", "queued_at"),)

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    queued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class EventIn(BaseModel):
    """One stored event as an edge pushes it (the columns of ``events``)."""

    event_id: str = Field(min_length=1, max_length=64)
    category: str = Field(min_length=1, max_length=64)
    ts: float
    recorded_at: datetime
    station_id: str = Field(max_length=64)
    camera_id: str = Field(max_length=64)
    deployment_revision: int | None = None
    verification: str = Field(max_length=32)
    review_status: str = Field(max_length=32)
    score: float | None = None
    recipe_id: str | None = Field(default=None, max_length=128)
    recipe_version: int | None = None
    cycle_id: str | None = Field(default=None, max_length=64)
    product_id: str | None = Field(default=None, max_length=64)
    observed_action: str | None = Field(default=None, max_length=256)
    expected_action: str | None = Field(default=None, max_length=256)
    model_version: str | None = Field(default=None, max_length=128)
    clip_path: str | None = Field(default=None, max_length=512)
    evidence: dict[str, Any] = Field(default_factory=dict)
    subject: str | None = Field(default=None, max_length=128)
    track_id: str | None = Field(default=None, max_length=64)
    zone_id: str | None = Field(default=None, max_length=64)
    node_id: str | None = Field(default=None, max_length=64)

    @field_validator("deployment_revision", "recipe_version")
    @classmethod
    def _int32(cls, value: int | None) -> int | None:
        if value is not None and not -2**31 <= value < 2**31:
            raise ValueError("does not fit a 32-bit integer column")
        return value

    @field_validator("ts", "score")
    @classmethod
    def _finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("must be a finite number")
        return value

    @field_validator("*", mode="after")
    @classmethod
    def _no_nul(cls, value: Any) -> Any:
        if isinstance(value, str) and "\x00" in value:
            raise ValueError("holds a NUL character")  # PostgreSQL text refuses it
        return value

    @field_validator("evidence")
    @classmethod
    def _plain_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        json.dumps(value, allow_nan=False)  # ValueError on NaN or infinity
        if _has_nul(value):
            raise ValueError("holds a NUL character")
        return value


def _has_nul(value: Any) -> bool:
    if isinstance(value, str):
        return "\x00" in value
    if isinstance(value, dict):
        return any(_has_nul(k) or _has_nul(v) for k, v in value.items())
    if isinstance(value, list):
        return any(_has_nul(v) for v in value)
    return False


_COLUMNS = [column.name for column in EventRow.__table__.columns]
# SQLite allows 32,766 bound variables per statement; 22 columns x 500 rows stays well under.
_CHUNK = 500


class EventStore:
    def __init__(self, engine: Engine, *, outbox: bool | Callable[[], bool] = False) -> None:
        self._engine = engine
        # Queue writes for the cloud; the edge sync sets a check of its enrollment.
        self.outbox: bool | Callable[[], bool] = outbox
        dialect = engine.dialect.name
        if dialect not in ("sqlite", "postgresql"):
            raise ValueError(f"unsupported database {dialect!r}")
        self._insert = sqlite_insert if dialect == "sqlite" else pg_insert

    def write(self, events: Sequence[Event], *, station_id: str,
              deployment_revision: int | None) -> int:
        """Insert events; an event_id already stored is skipped. Returns rows inserted."""
        if not events:
            return 0
        now = datetime.now(UTC)
        rows = [{
            "event_id": e.event_id, "category": e.category.value, "ts": e.ts,
            "recorded_at": now, "station_id": station_id, "camera_id": e.camera_id,
            "deployment_revision": deployment_revision, "verification": e.verification.value,
            "review_status": ReviewStatus.UNREVIEWED.value, "score": e.score,
            "recipe_id": e.recipe_id, "recipe_version": e.recipe_version, "cycle_id": e.cycle_id,
            "product_id": e.product_id, "observed_action": e.observed_action,
            "expected_action": e.expected_action, "model_version": e.model_version,
            "clip_path": e.clip_path, "evidence": e.evidence, "subject": e.subject,
            "track_id": e.track_id, "zone_id": e.zone_id, "node_id": e.node_id,
        } for e in events]
        queue = self.outbox() if callable(self.outbox) else self.outbox
        return self._insert_rows(rows, queue=queue)

    def _insert_rows(self, rows: list[dict[str, Any]], *, queue: bool) -> int:
        inserted = 0
        now = datetime.now(UTC)
        with self._engine.begin() as connection:
            for start in range(0, len(rows), _CHUNK):
                chunk = rows[start:start + _CHUNK]
                statement = self._insert(EventRow).values(chunk)
                result = connection.execute(
                    statement.on_conflict_do_nothing(index_elements=["event_id"]))
                inserted += max(result.rowcount, 0)
                if queue:  # a resent id is queued again: the cloud skips it
                    connection.execute(self._insert(OutboxRow).values(
                        [{"event_id": r["event_id"], "queued_at": now} for r in chunk])
                        .on_conflict_do_nothing(index_elements=["event_id"]))
        return inserted

    def import_rows(self, rows: Sequence[EventIn], *, station_id: str) -> int:
        """Store events pushed by an edge as they were recorded there, under the station the
        device is enrolled for (whatever the rows say). Known ids are skipped."""
        return self._insert_rows([{**r.model_dump(), "station_id": station_id} for r in rows],
                                 queue=False)

    def outbox_batch(self, limit: int = 500) -> list[dict[str, Any]]:
        """The oldest queued events, as rows to push."""
        query = (select(EventRow).join(OutboxRow, OutboxRow.event_id == EventRow.event_id)
                 .order_by(OutboxRow.queued_at, OutboxRow.event_id).limit(limit))
        with Session(self._engine) as session:
            return [{name: _json_value(getattr(row, name)) for name in _COLUMNS}
                    for row in session.scalars(query)]

    def outbox_done(self, event_ids: Sequence[str]) -> None:
        with self._engine.begin() as connection:
            for start in range(0, len(event_ids), _CHUNK):
                connection.execute(delete(OutboxRow).where(
                    OutboxRow.event_id.in_(list(event_ids[start:start + _CHUNK]))))

    def outbox_pending(self) -> int:
        with Session(self._engine) as session:
            return int(session.scalar(select(func.count()).select_from(OutboxRow)) or 0)

    def recent(self, *, limit: int = 100, where: EventFilter | None = None,
               station_id: str | None = None) -> list[dict[str, Any]]:
        """Newest first. ``where`` selects events exactly as ``EventFilter.matches`` does."""
        query = select(EventRow).order_by(EventRow.recorded_at.desc(), EventRow.ts.desc(),
                                          EventRow.event_id)
        if where is not None:
            query = query.where(*self.conditions(where))
        if station_id:
            query = query.where(EventRow.station_id == station_id)
        with Session(self._engine) as session:
            rows = session.scalars(query.limit(limit)).all()
            return [{name: _json_value(getattr(row, name)) for name in _COLUMNS} for row in rows]


    def between(self, start: datetime, end: datetime, *, where: EventFilter | None = None,
                station_id: str | None = None, limit: int = 1_000_000,
                revisions: Sequence[int] | None = None, node_id: str | None = None
                ) -> tuple[list[dict[str, Any]], bool]:
        """Events recorded in [start, end), oldest first, and whether ``limit`` cut it.
        ``revisions``: only these deployment revisions; ``node_id``: only this node's."""
        query = (select(EventRow)
                 .where(EventRow.recorded_at >= start.astimezone(UTC),
                        EventRow.recorded_at < end.astimezone(UTC))
                 .order_by(EventRow.recorded_at, EventRow.ts, EventRow.event_id))
        if where is not None:
            query = query.where(*self.conditions(where))
        if station_id:
            query = query.where(EventRow.station_id == station_id)
        if revisions is not None:
            query = query.where(EventRow.deployment_revision.in_(list(revisions)))
        if node_id:
            query = query.where(EventRow.node_id == node_id)
        with Session(self._engine) as session:
            rows = session.scalars(query.limit(limit + 1)).all()
            out = [{name: _json_value(getattr(row, name)) for name in _COLUMNS}
                   for row in rows[:limit]]
        return out, len(rows) > limit

    def conditions(self, where: EventFilter) -> list[ColumnElement[bool]]:
        """SQL conditions for a filter, with the same meaning as ``EventFilter.matches``."""
        out: list[ColumnElement[bool]] = []
        if where.categories:
            out.append(EventRow.category.in_([c.value for c in where.categories]))
        if where.verification:
            out.append(EventRow.verification.in_([v.value for v in where.verification]))
        postgres = self._engine.dialect.name == "postgresql"
        for attribute, pattern in where.patterns().items():
            column = getattr(EventRow, attribute)
            if postgres:
                column = column.collate("C")  # case-sensitive whatever the database default
            if "*" not in pattern and "?" not in pattern:
                out.append(column == pattern)
            elif not postgres:
                out.append(column.op("GLOB")(pattern))  # case-sensitive, unlike LIKE in SQLite
            else:
                out.append(column.like(glob_to_like(pattern), escape="\\"))
        return out


def glob_to_like(pattern: str) -> str:
    """``*``/``?`` pattern as SQL LIKE with ``\\`` as escape (filters forbid ``\\`` itself)."""
    return (pattern.replace("%", r"\%").replace("_", r"\_")
            .replace("*", "%").replace("?", "_"))


def _json_value(value: Any) -> Any:
    if isinstance(value, datetime):
        # SQLite drops the timezone; every stored time is UTC.
        return (value if value.tzinfo else value.replace(tzinfo=UTC)).isoformat()
    return value


# Every table on Base, so the schema check and migrations see them all.
from app.storage import alerts, device_table  # noqa: E402,F401
