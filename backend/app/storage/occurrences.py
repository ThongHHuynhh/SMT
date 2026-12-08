"""Decided action occurrences and raw-prompt answers (plan Part 2, C6).

Occurrences are written once per id (a resend changes nothing); a person's correction is a
numbered revision (confirmed, rejected or uncertain, with reason and reviewer) and the
current status is what metrics count. Raw-prompt answers are stored for review and replay.
Both follow the results retention (``keep_results_days``).
"""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Engine, Float, Index, Integer, String, select
from sqlalchemy import insert as sa_insert
from sqlalchemy import update as sa_update
from sqlalchemy.orm import Mapped, Session, mapped_column

from app.platform.observations import FUSED_CAMERA, OccurrenceUpdate, RawResult
from app.storage.events import Base

CORRECTIONS = ("confirmed", "rejected", "uncertain")


class OccurrenceRow(Base):
    """Mirrors migration 0006. ``status`` is the current one (latest revision)."""

    __tablename__ = "occurrences"
    __table_args__ = (Index("ix_occurrences_station_status", "station_id", "status"),
                      Index("ix_occurrences_recorded_at", "recorded_at"))

    occurrence_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    station_id: Mapped[str] = mapped_column(String(64))
    deployment_revision: Mapped[int | None] = mapped_column(Integer)
    monitor_id: Mapped[str] = mapped_column(String(64))
    entity_id: Mapped[str] = mapped_column(String(128))
    action: Mapped[str] = mapped_column(String(64))
    camera_id: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16))
    machine_status: Mapped[str] = mapped_column(String(16))
    first_ts: Mapped[float] = mapped_column(Float)
    last_ts: Mapped[float] = mapped_column(Float)
    completed_ts: Mapped[float | None] = mapped_column(Float)
    reason: Mapped[str] = mapped_column(String(512))
    record: Mapped[dict[str, Any]] = mapped_column(JSON)
    revision: Mapped[int] = mapped_column(Integer)
    synthetic: Mapped[bool] = mapped_column(Boolean)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class OccurrenceRevisionRow(Base):
    """Mirrors migration 0006: one row per correction, never changed."""

    __tablename__ = "occurrence_revisions"

    occurrence_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    revision: Mapped[int] = mapped_column(Integer, primary_key=True)
    status: Mapped[str] = mapped_column(String(16))
    previous_status: Mapped[str] = mapped_column(String(16))
    reason: Mapped[str] = mapped_column(String(512))
    reviewer: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class RawResultRow(Base):
    """Mirrors migration 0006."""

    __tablename__ = "raw_results"
    __table_args__ = (Index("ix_raw_results_recorded_at", "recorded_at"),)

    request_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    station_id: Mapped[str] = mapped_column(String(64))
    monitor_id: Mapped[str] = mapped_column(String(64))
    camera_id: Mapped[str] = mapped_column(String(64))
    mode: Mapped[str] = mapped_column(String(8))
    status: Mapped[str] = mapped_column(String(16))
    validity: Mapped[str] = mapped_column(String(16))
    t_start: Mapped[float] = mapped_column(Float)
    t_end: Mapped[float] = mapped_column(Float)
    record: Mapped[dict[str, Any]] = mapped_column(JSON)
    synthetic: Mapped[bool] = mapped_column(Boolean)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class OccurrenceNotFound(KeyError):
    pass


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return (value if value.tzinfo else value.replace(tzinfo=UTC)).astimezone(UTC).isoformat()


def _row(row: Any) -> dict[str, Any]:
    out = {c.name: getattr(row, c.name) for c in row.__table__.columns}
    return {k: _iso(v) if isinstance(v, datetime) else v for k, v in out.items()}


def occurrence_rows(updates: Sequence[OccurrenceUpdate], station_id: str,
                    deployment_revision: int | None) -> list[dict[str, Any]]:
    now = datetime.now(UTC)
    rows = []
    for u in updates:
        cameras = [c for c in u.cameras if c != FUSED_CAMERA]
        rows.append({"occurrence_id": u.occurrence_id[:64], "station_id": station_id,
                     "deployment_revision": deployment_revision,
                     "monitor_id": u.monitor_id[:64], "entity_id": u.entity_id[:128],
                     "action": u.action[:64],
                     "camera_id": cameras[0] if len(cameras) == 1 else FUSED_CAMERA,
                     "status": u.status.value, "machine_status": u.status.value,
                     "first_ts": u.first_ts, "last_ts": u.last_ts,
                     "completed_ts": u.completed_ts, "reason": u.reason[:512],
                     "record": u.to_dict(), "revision": 0, "synthetic": u.synthetic,
                     "recorded_at": now})
    return rows


def raw_rows(results: Sequence[RawResult], station_id: str) -> list[dict[str, Any]]:
    now = datetime.now(UTC)
    return [{"request_id": r.request_id[:64], "station_id": station_id,
             "monitor_id": r.evidence.monitor_id[:64], "camera_id": r.evidence.camera_id[:64],
             "mode": r.mode, "status": r.status, "validity": r.validity.value,
             "t_start": r.evidence.t_start, "t_end": r.evidence.t_end, "record": r.to_dict(),
             "synthetic": r.synthetic, "recorded_at": now} for r in results]


def correct_occurrence(engine: Engine, occurrence_id: str, *, status: str, reason: str,
                       reviewer: str, base_revision: int) -> bool:
    """Store a correction as revision ``base_revision + 1``. Returns False when this exact
    correction is already stored there (a retry); raises ``ValueError`` (conflict) when the
    occurrence moved on, ``OccurrenceNotFound`` when unknown."""
    if status not in CORRECTIONS:
        raise ValueError(f"status must be one of {', '.join(CORRECTIONS)}")
    with engine.begin() as connection:
        row = connection.execute(select(OccurrenceRow.__table__).where(
            OccurrenceRow.occurrence_id == occurrence_id)).mappings().first()
        if row is None:
            raise OccurrenceNotFound(occurrence_id)
        if row["revision"] != base_revision:
            stored = connection.execute(select(OccurrenceRevisionRow.__table__).where(
                OccurrenceRevisionRow.occurrence_id == occurrence_id,
                OccurrenceRevisionRow.revision == base_revision + 1)).mappings().first()
            if stored is not None and (stored["status"], stored["reason"], stored["reviewer"]) \
                    == (status, reason[:512], reviewer[:128]):
                return False
            raise ValueError(f"occurrence is at revision {row['revision']}, not {base_revision}")
        connection.execute(sa_insert(OccurrenceRevisionRow).values(
            occurrence_id=occurrence_id, revision=base_revision + 1, status=status,
            previous_status=row["status"], reason=reason[:512], reviewer=reviewer[:128],
            created_at=datetime.now(UTC)))
        connection.execute(sa_update(OccurrenceRow)
                           .where(OccurrenceRow.occurrence_id == occurrence_id)
                           .values(status=status, revision=base_revision + 1))
    return True


def get_occurrence(engine: Engine, occurrence_id: str, observations: Any) -> dict[str, Any]:
    with Session(engine) as session:
        row = session.get(OccurrenceRow, occurrence_id)
        if row is None:
            raise OccurrenceNotFound(occurrence_id)
        out = _row(row)
        out["revisions"] = [_row(r) for r in session.scalars(
            select(OccurrenceRevisionRow).where(
                OccurrenceRevisionRow.occurrence_id == occurrence_id)
            .order_by(OccurrenceRevisionRow.revision))]
        ids = list((row.record or {}).get("observation_ids") or [])[:50]
        out["observations"] = observations(ids)
        return out


def list_occurrences(engine: Engine, *, station_id: str | None, status: str | None,
                     action: str | None, limit: int) -> list[dict[str, Any]]:
    query = select(OccurrenceRow).order_by(OccurrenceRow.recorded_at.desc(),
                                           OccurrenceRow.occurrence_id)
    if station_id:
        query = query.where(OccurrenceRow.station_id == station_id)
    if status:
        query = query.where(OccurrenceRow.status == status)
    if action:
        query = query.where(OccurrenceRow.action == action)
    with Session(engine) as session:
        return [_row(r) for r in session.scalars(query.limit(limit))]


METRIC_STATUS = {"confirmed": ("occurrence_confirmed", "verified"),
                 "rejected": ("occurrence_uncertain", "deviation"),
                 "uncertain": ("occurrence_uncertain", "unknown"),
                 "expired": ("occurrence_uncertain", "unknown"),
                 "interrupted": ("occurrence_uncertain", "unknown")}


def occurrences_between(engine: Engine, start: datetime, end: datetime, *,
                        station_id: str | None, limit: int
                        ) -> tuple[list[dict[str, Any]], bool]:
    """Occurrences recorded in [start, end) as event-like rows with their current
    (corrected) status: only currently confirmed ones are ``occurrence_confirmed``."""
    query = (select(OccurrenceRow)
             .where(OccurrenceRow.recorded_at >= start.astimezone(UTC),
                    OccurrenceRow.recorded_at < end.astimezone(UTC))
             .order_by(OccurrenceRow.recorded_at, OccurrenceRow.occurrence_id))
    if station_id:
        query = query.where(OccurrenceRow.station_id == station_id)
    with Session(engine) as session:
        rows = session.scalars(query.limit(limit + 1)).all()
        out = []
        for r in rows[:limit]:
            category, verification = METRIC_STATUS.get(r.status, ("occurrence_uncertain",
                                                                   "unknown"))
            out.append({"event_id": r.occurrence_id, "category": category,
                        "ts": r.completed_ts if r.completed_ts is not None else r.first_ts,
                        "recorded_at": _iso(r.recorded_at), "station_id": r.station_id,
                        "deployment_revision": r.deployment_revision,
                        "camera_id": r.camera_id, "verification": verification,
                        "observed_action": r.action, "subject": f"action:{r.action}",
                        "track_id": r.entity_id[:64], "zone_id": None, "score": None,
                        "cycle_id": None, "evidence": {**(r.record or {}), "status": r.status,
                                                       "revision": r.revision}})
    return out, len(rows) > limit
