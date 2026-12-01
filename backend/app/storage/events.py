"""Event table and store. Writes are idempotent on ``event_id``."""

from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import JSON, ColumnElement, DateTime, Engine, Float, Index, Integer, String, select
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
    """Mirrors migrations 0001-0002. Change both together, through a new migration."""

    __tablename__ = "events"
    __table_args__ = (
        Index("ix_events_recorded_at", "recorded_at"),
        Index("ix_events_station_category", "station_id", "category"),
        Index("ix_events_station_zone", "station_id", "zone_id"),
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


_COLUMNS = [column.name for column in EventRow.__table__.columns]
# SQLite allows 32,766 bound variables per statement; 22 columns x 500 rows stays well under.
_CHUNK = 500


class EventStore:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine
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
            "track_id": e.track_id, "zone_id": e.zone_id,
        } for e in events]
        inserted = 0
        with self._engine.begin() as connection:
            for start in range(0, len(rows), _CHUNK):
                statement = self._insert(EventRow).values(rows[start:start + _CHUNK])
                result = connection.execute(
                    statement.on_conflict_do_nothing(index_elements=["event_id"]))
                inserted += max(result.rowcount, 0)
        return inserted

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
                station_id: str | None = None, limit: int = 1_000_000
                ) -> tuple[list[dict[str, Any]], bool]:
        """Events recorded in [start, end), oldest first, and whether ``limit`` cut it."""
        query = (select(EventRow)
                 .where(EventRow.recorded_at >= start.astimezone(UTC),
                        EventRow.recorded_at < end.astimezone(UTC))
                 .order_by(EventRow.recorded_at, EventRow.ts, EventRow.event_id))
        if where is not None:
            query = query.where(*self.conditions(where))
        if station_id:
            query = query.where(EventRow.station_id == station_id)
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
