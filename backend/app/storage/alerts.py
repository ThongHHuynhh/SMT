"""Alert records: what the event manager raised at ``warn`` or ``alert`` level.

Events are facts and never change; an alert has a life: ``open`` → ``acknowledged`` →
``closed``, set by a person. A repeat of the same rule and group within its cooldown
bumps the open alert (``count``, ``last_ts``, ``last_event_id``) instead of adding one;
a closed alert is never bumped, so the repeat opens a new alert.
"""

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    Connection,
    DateTime,
    Engine,
    Float,
    Index,
    Integer,
    String,
    case,
    insert,
    select,
    update,
)
from sqlalchemy.orm import Mapped, Session, mapped_column

from app.platform.context import AlertOp
from app.storage.events import Base, _json_value


class AlertStatus(StrEnum):
    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    CLOSED = "closed"


MESSAGE_MAX = 512


class AlertRow(Base):
    """Mirrors migration 0004. Change both together, through a new migration."""

    __tablename__ = "alerts"
    __table_args__ = (
        Index("ix_alerts_station_status", "station_id", "status"),
        Index("ix_alerts_created_at", "created_at"),
    )

    alert_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    station_id: Mapped[str] = mapped_column(String(64))
    camera_id: Mapped[str] = mapped_column(String(64))
    deployment_revision: Mapped[int | None] = mapped_column(Integer)
    rule: Mapped[str] = mapped_column(String(64))
    level: Mapped[str] = mapped_column(String(16))
    message: Mapped[str] = mapped_column(String(MESSAGE_MAX))
    status: Mapped[str] = mapped_column(String(16))
    category: Mapped[str] = mapped_column(String(64))
    subject: Mapped[str | None] = mapped_column(String(128))
    track_id: Mapped[str | None] = mapped_column(String(64))
    zone_id: Mapped[str | None] = mapped_column(String(64))
    observed_action: Mapped[str | None] = mapped_column(String(256))
    first_ts: Mapped[float] = mapped_column(Float)
    last_ts: Mapped[float] = mapped_column(Float)
    count: Mapped[int] = mapped_column(Integer)
    first_event_id: Mapped[str] = mapped_column(String(64))
    last_event_id: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


_COLUMNS = [column.name for column in AlertRow.__table__.columns]


class AlertNotFound(LookupError):
    pass


class AlertStore:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def raise_alerts(self, ops: Sequence[AlertOp]) -> list[str]:
        """Apply one tick's alerts (oldest first) in one transaction; returns the final
        alert id per op.

        A merge bumps its alert when it exists and is not closed. Otherwise it becomes a new
        alert, and later merges of the batch aimed at the same closed alert join that new
        one only within their cooldown of the times it covers, else start another. A person
        closing an alert at the same moment either sees the bump or makes it a new alert.
        """
        now = datetime.now(UTC)
        out: list[str] = []
        # closed or missing merge target -> (its replacement, first ts, last ts)
        replaced: dict[str, tuple[str, float, float]] = {}
        with self._engine.begin() as connection:
            for op in ops:
                ts = op.draft.event.ts
                if op.merge and op.alert_id in replaced:
                    new, first, last = replaced[op.alert_id]
                    if first - op.cooldown_s <= ts <= last + op.cooldown_s:
                        self._bump(connection, new, op, now)
                        replaced[op.alert_id] = (new, min(first, ts), max(last, ts))
                        out.append(new)
                        continue
                    other = uuid.uuid4().hex
                    self._insert(connection, other, op, now)
                    if ts >= last:  # the latest replacement takes later repeats
                        replaced[op.alert_id] = (other, ts, ts)
                    out.append(other)
                    continue
                if op.merge:
                    if self._bump(connection, op.alert_id, op, now):
                        out.append(op.alert_id)
                        continue
                    new = uuid.uuid4().hex
                    self._insert(connection, new, op, now)
                    replaced[op.alert_id] = (new, ts, ts)
                    out.append(new)
                    continue
                self._insert(connection, op.alert_id, op, now)
                out.append(op.alert_id)
        return out

    @staticmethod
    def _bump(connection: Connection, alert_id: str, op: AlertOp, now: datetime) -> bool:
        event = op.draft.event
        newer = AlertRow.last_ts <= event.ts  # a late repeat keeps the latest one
        older = AlertRow.first_ts > event.ts  # ... and may be the earliest
        bumped = connection.execute(
            update(AlertRow)
            .where(AlertRow.alert_id == alert_id, AlertRow.status != AlertStatus.CLOSED.value)
            .values(count=AlertRow.count + 1, updated_at=now,
                    last_ts=case((newer, event.ts), else_=AlertRow.last_ts),
                    last_event_id=case((newer, event.event_id), else_=AlertRow.last_event_id),
                    first_ts=case((older, event.ts), else_=AlertRow.first_ts),
                    first_event_id=case((older, event.event_id),
                                        else_=AlertRow.first_event_id)))
        return bool(bumped.rowcount)

    @staticmethod
    def _insert(connection: Connection, alert_id: str, op: AlertOp, now: datetime) -> None:
        draft, event = op.draft, op.draft.event
        connection.execute(insert(AlertRow).values(
            alert_id=alert_id, station_id=draft.station_id, camera_id=event.camera_id,
            deployment_revision=draft.deployment_revision, rule=draft.rule, level=draft.level,
            message=draft.message[:MESSAGE_MAX], status=AlertStatus.OPEN.value,
            category=event.category.value, subject=event.subject, track_id=event.track_id,
            zone_id=event.zone_id, observed_action=event.observed_action, first_ts=event.ts,
            last_ts=event.ts, count=1, first_event_id=event.event_id,
            last_event_id=event.event_id, created_at=now, updated_at=now))

    def list(self, *, status: list[AlertStatus] | None = None, level: list[str] | None = None,
             station_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """Newest first (by when the alert was raised)."""
        query = select(AlertRow).order_by(AlertRow.created_at.desc(), AlertRow.alert_id)
        if status:
            query = query.where(AlertRow.status.in_([s.value for s in status]))
        if level:
            query = query.where(AlertRow.level.in_(level))
        if station_id:
            query = query.where(AlertRow.station_id == station_id)
        with Session(self._engine) as session:
            return [_row(row) for row in session.scalars(query.limit(limit))]

    def get(self, alert_id: str) -> dict[str, Any]:
        with Session(self._engine) as session:
            row = session.get(AlertRow, alert_id)
            if row is None:
                raise AlertNotFound(alert_id)
            return _row(row)

    def set_status(self, alert_id: str, status: AlertStatus) -> dict[str, Any]:
        """Acknowledge or close. Closed is final; acknowledging an acknowledged alert, or
        closing a closed one, changes nothing."""
        if status is AlertStatus.OPEN:
            raise ValueError("an alert cannot be opened again")
        now = datetime.now(UTC)
        # Only from an earlier state, in one statement, so two people never undo each other.
        before = ([AlertStatus.OPEN.value] if status is AlertStatus.ACKNOWLEDGED
                  else [AlertStatus.OPEN.value, AlertStatus.ACKNOWLEDGED.value])
        stamp = "acknowledged_at" if status is AlertStatus.ACKNOWLEDGED else "closed_at"
        with self._engine.begin() as connection:
            connection.execute(update(AlertRow)
                               .where(AlertRow.alert_id == alert_id,
                                      AlertRow.status.in_(before))
                               .values(status=status.value, updated_at=now, **{stamp: now}))
        alert = self.get(alert_id)  # AlertNotFound when there is none
        if alert["status"] == AlertStatus.CLOSED.value and status is AlertStatus.ACKNOWLEDGED:
            raise ValueError("the alert is closed")
        return alert


def _row(row: AlertRow) -> dict[str, Any]:
    return {name: _json_value(getattr(row, name)) for name in _COLUMNS}
