"""Observations, state transitions and inspections (plan: docs/vlm-fusion-plan.md).

Writes are idempotent: observations on ``observation_id``, transitions on a stable id from
their content, inspections on ``inspection_id``. A machine result never overwrites a
person's correction; corrections are numbered revisions (who, why, when, what it was), and
a repeated correction with the same base revision and content returns the stored one.

Retention: observations are kept ``keep_observations_days``, transitions and inspections
(with their revisions) ``keep_results_days``; ``prune`` deletes older rows by when they
were recorded. Events and alerts are not touched here.
"""

import logging
import math
import threading
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Engine,
    Float,
    Index,
    Integer,
    String,
    delete,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Mapped, Session, mapped_column

from app.platform.observations import (
    Observation,
    OccurrenceUpdate,
    RawResult,
    StateUpdate,
    Transition,
    short_hash,
    value_text,
)
from app.platform.types import Event, EventCategory
from app.storage.events import Base
from app.storage.node_stats import NodeStatsRow
from app.storage.occurrences import (
    OccurrenceRevisionRow,
    OccurrenceRow,
    RawResultRow,
    correct_occurrence,
    get_occurrence,
    list_occurrences,
    occurrence_rows,
    occurrences_between,
    raw_rows,
)

log = logging.getLogger(__name__)

OPEN = "open"
STATUSES = ("open", "passed", "failed", "unknown", "missed")
_CHUNK = 200


class ObservationRow(Base):
    """Mirrors migration 0005."""

    __tablename__ = "observations"
    __table_args__ = (Index("ix_observations_recorded_at", "recorded_at"),
                      Index("ix_observations_station_monitor", "station_id", "monitor_id",
                            "entity_id"))

    observation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    station_id: Mapped[str] = mapped_column(String(64))
    deployment_revision: Mapped[int | None] = mapped_column(Integer)
    monitor_id: Mapped[str] = mapped_column(String(64))
    entity_id: Mapped[str] = mapped_column(String(128))
    camera_id: Mapped[str] = mapped_column(String(64))
    source_session: Mapped[str] = mapped_column(String(128))
    predicate: Mapped[str] = mapped_column(String(64))
    value: Mapped[Any] = mapped_column(JSON, nullable=True)
    value_type: Mapped[str] = mapped_column(String(16))
    validity: Mapped[str] = mapped_column(String(16))
    reason: Mapped[str] = mapped_column(String(512))
    t_start: Mapped[float] = mapped_column(Float)
    t_end: Mapped[float] = mapped_column(Float)
    completed_ts: Mapped[float] = mapped_column(Float)
    clock: Mapped[str] = mapped_column(String(16))
    uncertainty_s: Mapped[float] = mapped_column(Float)
    cycle_id: Mapped[str | None] = mapped_column(String(64))
    inspection_id: Mapped[str | None] = mapped_column(String(64))
    trigger_event_id: Mapped[str | None] = mapped_column(String(64))
    outcome: Mapped[str | None] = mapped_column(String(16))
    record: Mapped[dict[str, Any]] = mapped_column(JSON)  # the full observation
    synthetic: Mapped[bool] = mapped_column(Boolean)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class TransitionRow(Base):
    """Mirrors migration 0005."""

    __tablename__ = "state_transitions"
    __table_args__ = (Index("ix_state_transitions_recorded_at", "recorded_at"),
                      Index("ix_state_transitions_key", "station_id", "monitor_id", "entity_id"))

    transition_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    station_id: Mapped[str] = mapped_column(String(64))
    deployment_revision: Mapped[int | None] = mapped_column(Integer)
    monitor_id: Mapped[str] = mapped_column(String(64))
    entity_id: Mapped[str] = mapped_column(String(128))
    predicate: Mapped[str] = mapped_column(String(64))
    transition: Mapped[str] = mapped_column(String(16))
    from_value: Mapped[Any] = mapped_column(JSON, nullable=True)
    to_value: Mapped[Any] = mapped_column(JSON, nullable=True)
    ts: Mapped[float] = mapped_column(Float)
    effective_ts: Mapped[float | None] = mapped_column(Float)
    confirmed_ts: Mapped[float | None] = mapped_column(Float)
    record: Mapped[dict[str, Any]] = mapped_column(JSON)
    synthetic: Mapped[bool] = mapped_column(Boolean)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class InspectionRow(Base):
    """Mirrors migration 0005. ``status`` is the current one (latest revision)."""

    __tablename__ = "inspections"
    __table_args__ = (Index("ix_inspections_station_status", "station_id", "status"),
                      Index("ix_inspections_opened_at", "opened_at"))

    inspection_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    station_id: Mapped[str] = mapped_column(String(64))
    deployment_revision: Mapped[int | None] = mapped_column(Integer)
    monitor_id: Mapped[str] = mapped_column(String(64))
    entity_id: Mapped[str] = mapped_column(String(128))
    predicate: Mapped[str] = mapped_column(String(64))
    action: Mapped[str | None] = mapped_column(String(256))
    camera_id: Mapped[str] = mapped_column(String(64))
    trigger_event_id: Mapped[str] = mapped_column(String(64))
    cycle_id: Mapped[str | None] = mapped_column(String(64))
    trigger_ts: Mapped[float] = mapped_column(Float)
    deadline_ts: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(16))
    machine_status: Mapped[str] = mapped_column(String(16))  # as the monitor resolved it
    expected: Mapped[Any] = mapped_column(JSON, nullable=True)
    observed: Mapped[Any] = mapped_column(JSON, nullable=True)
    reason: Mapped[str] = mapped_column(String(512))
    evidence: Mapped[dict[str, Any]] = mapped_column(JSON)
    revision: Mapped[int] = mapped_column(Integer)  # 0: the monitor's result, n: n-th correction
    synthetic: Mapped[bool] = mapped_column(Boolean)
    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class InspectionRevisionRow(Base):
    """Mirrors migration 0005: one row per correction, never changed."""

    __tablename__ = "inspection_revisions"

    inspection_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    revision: Mapped[int] = mapped_column(Integer, primary_key=True)
    status: Mapped[str] = mapped_column(String(16))
    previous_status: Mapped[str] = mapped_column(String(16))
    reason: Mapped[str] = mapped_column(String(512))
    reviewer: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class RevisionConflict(ValueError):
    """The inspection has moved on since the revision the correction was based on."""


class InspectionNotFound(KeyError):
    pass


def _row_dict(row: Any) -> dict[str, Any]:
    out = {c.name: getattr(row, c.name) for c in row.__table__.columns}
    for key, value in out.items():
        if isinstance(value, datetime):
            out[key] = value.astimezone(UTC).isoformat() if value.tzinfo else \
                value.replace(tzinfo=UTC).isoformat()
    return out


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def transition_id(u: StateUpdate) -> str:
    return short_hash([u.station_id, u.monitor_id, u.entity_id, u.predicate, u.transition.value,
                       value_text(u.state), round(u.confirmed_ts or u.ts, 6)], 32)


class RecordStore:
    def __init__(self, engine: Engine, *, keep_observations_days: int = 30,
                 keep_results_days: int = 365) -> None:
        self._engine = engine
        dialect = engine.dialect.name
        if dialect not in ("sqlite", "postgresql"):
            raise ValueError(f"unsupported database {dialect!r}")
        self._insert = sqlite_insert if dialect == "sqlite" else pg_insert
        self.keep_observations_days = keep_observations_days
        self.keep_results_days = keep_results_days

    # -- writes (from the store-records node) -----------------------------------------------

    def write_observations(self, observations: Sequence[Observation], *, station_id: str,
                           deployment_revision: int | None) -> int:
        now = datetime.now(UTC)
        rows = [{"observation_id": o.observation_id[:64], "station_id": station_id,
                 "deployment_revision": deployment_revision, "monitor_id": o.monitor_id[:64],
                 "entity_id": o.entity_id[:128], "camera_id": o.camera_id[:64],
                 "source_session": o.source_session[:128], "predicate": o.predicate[:64],
                 "value": _json_safe(o.value), "value_type": o.value_type.value,
                 "validity": o.validity.value, "reason": o.reason[:512], "t_start": o.t_start,
                 "t_end": o.t_end, "completed_ts": o.completed_ts, "clock": o.clock.value,
                 "uncertainty_s": o.uncertainty_s, "cycle_id": o.cycle_id,
                 "inspection_id": o.inspection_id, "trigger_event_id": o.trigger_event_id,
                 "outcome": o.outcome.value if o.outcome else None, "record": o.to_dict(),
                 "synthetic": o.synthetic, "recorded_at": now} for o in observations]
        return self._insert_ignore(ObservationRow, rows, "observation_id")

    def write_transitions(self, updates: Sequence[StateUpdate], *, deployment_revision: int | None
                          ) -> int:
        now = datetime.now(UTC)
        rows = [{"transition_id": transition_id(u), "station_id": u.station_id[:64],
                 "deployment_revision": deployment_revision, "monitor_id": u.monitor_id[:64],
                 "entity_id": u.entity_id[:128], "predicate": u.predicate[:64],
                 "transition": u.transition.value, "from_value": _json_safe(u.previous),
                 "to_value": _json_safe(u.state), "ts": u.ts, "effective_ts": u.effective_ts,
                 "confirmed_ts": u.confirmed_ts, "record": u.to_dict(), "synthetic": u.synthetic,
                 "recorded_at": now}
                for u in updates if u.transition is not Transition.NONE]
        return self._insert_ignore(TransitionRow, rows, "transition_id")

    def write_inspection_events(self, events: Sequence[Event], *, station_id: str,
                                deployment_revision: int | None) -> int:
        """Open inspections from ``inspection_started``; resolve them from
        ``inspection_resolved`` (only while open and uncorrected). Returns rows changed."""
        changed = 0
        now = datetime.now(UTC)
        started = [e for e in events if e.category is EventCategory.INSPECTION_STARTED]
        resolved = [e for e in events if e.category is EventCategory.INSPECTION_RESOLVED]
        rows = [self._inspection_row(e, station_id, deployment_revision, now) for e in started]
        changed += self._insert_ignore(InspectionRow, rows, "inspection_id")
        for e in resolved:
            ev = e.evidence
            inspection_id = str(ev.get("inspection_id", ""))[:64]
            outcome = str(ev.get("outcome", "unknown"))
            if not inspection_id or outcome not in STATUSES[1:]:
                continue
            with self._engine.begin() as connection:
                # a resolution that arrives without its start (e.g. a restart) opens it here
                connection.execute(self._insert(InspectionRow).values(
                    [self._inspection_row(e, station_id, deployment_revision, now)])
                    .on_conflict_do_nothing(index_elements=["inspection_id"]))
                result = connection.execute(
                    update(InspectionRow)
                    .where(InspectionRow.inspection_id == inspection_id,
                           InspectionRow.status == OPEN, InspectionRow.revision == 0)
                    .values(status=outcome, machine_status=outcome,
                            observed=_json_safe(ev.get("observed")),
                            reason=str(ev.get("reason", ""))[:512], evidence=dict(ev),
                            synthetic=bool(ev.get("synthetic")), resolved_at=now))
                changed += max(result.rowcount, 0)
        return changed

    def _inspection_row(self, e: Event, station_id: str, deployment_revision: int | None,
                        now: datetime) -> dict[str, Any]:
        ev = e.evidence
        return {"inspection_id": str(ev.get("inspection_id", ""))[:64], "station_id": station_id,
                "deployment_revision": deployment_revision,
                "monitor_id": str(ev.get("monitor_id", ""))[:64],
                "entity_id": str(ev.get("entity_id", ""))[:128],
                "predicate": str(ev.get("predicate", ""))[:64],
                "action": e.observed_action, "camera_id": e.camera_id,
                "trigger_event_id": str(ev.get("trigger_event_id", ""))[:64],
                "cycle_id": e.cycle_id, "trigger_ts": e.ts,
                "deadline_ts": ev.get("deadline_ts"), "status": OPEN, "machine_status": OPEN,
                "expected": ev.get("expected"), "observed": None, "reason": "",
                "evidence": dict(ev), "revision": 0, "synthetic": bool(ev.get("synthetic")),
                "opened_at": now, "resolved_at": None}

    def _insert_ignore(self, table: Any, rows: list[dict[str, Any]], key: str) -> int:
        inserted = 0
        if not rows:
            return 0
        with self._engine.begin() as connection:
            for start in range(0, len(rows), _CHUNK):
                result = connection.execute(self._insert(table).values(rows[start:start + _CHUNK])
                                            .on_conflict_do_nothing(index_elements=[key]))
                inserted += max(result.rowcount, 0)
        return inserted

    # -- restart -----------------------------------------------------------------------------

    def close_open(self, station_id: str, reason: str) -> int:
        """Mark every open inspection of the station missed (monitoring restarted: the work
        they waited for can no longer be judged). Returns how many."""
        now = datetime.now(UTC)
        with self._engine.begin() as connection:
            result = connection.execute(
                update(InspectionRow)
                .where(InspectionRow.station_id == station_id, InspectionRow.status == OPEN)
                .values(status="missed", machine_status="missed", reason=reason[:512],
                        resolved_at=now))
            return max(result.rowcount, 0)

    # -- corrections -------------------------------------------------------------------------

    def correct(self, inspection_id: str, *, status: str, reason: str, reviewer: str,
                base_revision: int) -> dict[str, Any]:
        """A person's correction as revision ``base_revision + 1``. Raises
        ``RevisionConflict`` when the inspection is no longer at ``base_revision`` (unless
        this exact correction is the one stored there: a retry)."""
        if status not in STATUSES[1:]:
            raise ValueError(f"status must be one of {', '.join(STATUSES[1:])}")
        now = datetime.now(UTC)
        with self._engine.begin() as connection:
            row = connection.execute(select(InspectionRow.__table__).where(
                InspectionRow.inspection_id == inspection_id)).mappings().first()
            if row is None:
                raise InspectionNotFound(inspection_id)
            if row["revision"] != base_revision:
                stored = connection.execute(select(InspectionRevisionRow.__table__).where(
                    InspectionRevisionRow.inspection_id == inspection_id,
                    InspectionRevisionRow.revision == base_revision + 1)).mappings().first()
                if stored is not None and (stored["status"], stored["reason"],
                                           stored["reviewer"]) == (status, reason[:512],
                                                                   reviewer[:128]):
                    return self.get(inspection_id)  # the same correction again: done already
                raise RevisionConflict(f"inspection is at revision {row['revision']}, not "
                                       f"{base_revision}")
            connection.execute(insert(InspectionRevisionRow).values(
                inspection_id=inspection_id, revision=base_revision + 1, status=status,
                previous_status=row["status"], reason=reason[:512], reviewer=reviewer[:128],
                created_at=now))
            connection.execute(update(InspectionRow)
                               .where(InspectionRow.inspection_id == inspection_id)
                               .values(status=status, revision=base_revision + 1))
        return self.get(inspection_id)

    # -- reads -------------------------------------------------------------------------------

    def get(self, inspection_id: str) -> dict[str, Any]:
        with Session(self._engine) as session:
            row = session.get(InspectionRow, inspection_id)
            if row is None:
                raise InspectionNotFound(inspection_id)
            revisions = session.scalars(select(InspectionRevisionRow).where(
                InspectionRevisionRow.inspection_id == inspection_id)
                .order_by(InspectionRevisionRow.revision)).all()
            out = _row_dict(row)
            out["revisions"] = [_row_dict(r) for r in revisions]
            observations = session.scalars(select(ObservationRow).where(
                ObservationRow.inspection_id == inspection_id)
                .order_by(ObservationRow.t_end).limit(50)).all()
            out["observations"] = [o.record for o in observations]
            return out

    def inspections(self, *, station_id: str | None = None, status: str | None = None,
                    limit: int = 100) -> list[dict[str, Any]]:
        query = select(InspectionRow).order_by(InspectionRow.opened_at.desc(),
                                               InspectionRow.inspection_id)
        if station_id:
            query = query.where(InspectionRow.station_id == station_id)
        if status:
            query = query.where(InspectionRow.status == status)
        with Session(self._engine) as session:
            return [_row_dict(r) for r in session.scalars(query.limit(limit))]

    def inspections_between(self, start: datetime, end: datetime, *,
                            station_id: str | None = None, limit: int = 1_000_000
                            ) -> tuple[list[dict[str, Any]], bool]:
        """Resolved inspections (by resolution time) as event-like rows for metrics, with the
        current (corrected) status as their verification."""
        query = (select(InspectionRow)
                 .where(InspectionRow.resolved_at >= start.astimezone(UTC),
                        InspectionRow.resolved_at < end.astimezone(UTC),
                        InspectionRow.status != OPEN)
                 .order_by(InspectionRow.resolved_at, InspectionRow.inspection_id))
        if station_id:
            query = query.where(InspectionRow.station_id == station_id)
        verification = {"passed": "verified", "failed": "deviation", "unknown": "unknown",
                        "missed": "missed"}
        with Session(self._engine) as session:
            rows = session.scalars(query.limit(limit + 1)).all()
            out = [{"event_id": r.inspection_id, "category": "inspection_resolved",
                    "ts": r.trigger_ts, "recorded_at": _row_dict(r)["resolved_at"],
                    "station_id": r.station_id, "camera_id": r.camera_id,
                    "deployment_revision": r.deployment_revision,
                    "verification": verification.get(r.status, "unknown"),
                    "observed_action": r.action, "subject": f"state:{r.predicate}",
                    "track_id": r.entity_id[:64], "zone_id": None, "score": None,
                    "cycle_id": r.cycle_id, "evidence": {**(r.evidence or {}),
                                                         "status": r.status,
                                                         "revision": r.revision}}
                   for r in rows[:limit]]
        return out, len(rows) > limit

    # -- retention ---------------------------------------------------------------------------

    def prune(self, now: datetime | None = None) -> dict[str, int]:
        now = now or datetime.now(UTC)
        observations_before = now - timedelta(days=self.keep_observations_days)
        results_before = now - timedelta(days=self.keep_results_days)
        with self._engine.begin() as connection:
            obs = connection.execute(delete(ObservationRow).where(
                ObservationRow.recorded_at < observations_before)).rowcount
            trans = connection.execute(delete(TransitionRow).where(
                TransitionRow.recorded_at < results_before)).rowcount
            old = select(InspectionRow.inspection_id).where(
                InspectionRow.opened_at < results_before, InspectionRow.status != OPEN)
            revs = connection.execute(delete(InspectionRevisionRow).where(
                InspectionRevisionRow.inspection_id.in_(old))).rowcount
            insp = connection.execute(delete(InspectionRow).where(
                InspectionRow.opened_at < results_before, InspectionRow.status != OPEN)).rowcount
            done = select(OccurrenceRow.occurrence_id).where(
                OccurrenceRow.recorded_at < results_before)
            occ_revs = connection.execute(delete(OccurrenceRevisionRow).where(
                OccurrenceRevisionRow.occurrence_id.in_(done))).rowcount
            occ = connection.execute(delete(OccurrenceRow).where(
                OccurrenceRow.recorded_at < results_before)).rowcount
            raws = connection.execute(delete(RawResultRow).where(
                RawResultRow.recorded_at < observations_before)).rowcount
            stats = connection.execute(delete(NodeStatsRow).where(
                NodeStatsRow.minute < observations_before)).rowcount
        return {"observations": max(obs, 0), "state_transitions": max(trans, 0),
                "inspections": max(insp, 0), "inspection_revisions": max(revs, 0),
                "occurrences": max(occ, 0), "occurrence_revisions": max(occ_revs, 0),
                "raw_results": max(raws, 0), "node_stats": max(stats, 0)}

    # -- node behaviour per minute (dashboard) -------------------------------------------------

    def write_node_stats(self, rows: Sequence[dict[str, Any]]) -> None:
        """Finished minutes of a NodeStatsRollup. A minute already stored adds up."""
        if not rows:
            return
        larger = func.max if self._engine.dialect.name == "sqlite" else func.greatest
        with self._engine.begin() as connection:
            for start in range(0, len(rows), _CHUNK):
                statement = self._insert(NodeStatsRow).values(list(rows[start:start + _CHUNK]))
                new = statement.excluded
                connection.execute(statement.on_conflict_do_update(
                    index_elements=["station_id", "deployment_revision", "node_id", "minute"],
                    set_={"runs": NodeStatsRow.runs + new.runs,
                          "ok": NodeStatsRow.ok + new.ok,
                          "failed": NodeStatsRow.failed + new.failed,
                          "skipped": NodeStatsRow.skipped + new.skipped,
                          "ms_sum": NodeStatsRow.ms_sum + new.ms_sum,
                          "ms_p95": larger(NodeStatsRow.ms_p95, new.ms_p95),
                          "ms_max": larger(NodeStatsRow.ms_max, new.ms_max),
                          "events": NodeStatsRow.events + new.events,
                          "last_error": func.coalesce(new.last_error, NodeStatsRow.last_error)}))

    def node_stats_between(self, start: datetime, end: datetime, *, station_id: str | None = None,
                           revisions: Sequence[int] | None = None,
                           limit: int = 200_000) -> list[dict[str, Any]]:
        """Minute rows in [start, end), oldest first."""
        query = (select(NodeStatsRow)
                 .where(NodeStatsRow.minute >= start.astimezone(UTC),
                        NodeStatsRow.minute < end.astimezone(UTC))
                 .order_by(NodeStatsRow.minute, NodeStatsRow.node_id))
        if station_id:
            query = query.where(NodeStatsRow.station_id == station_id)
        if revisions is not None:
            query = query.where(NodeStatsRow.deployment_revision.in_(list(revisions)))
        with Session(self._engine) as session:
            return [_row_dict(r) for r in session.scalars(query.limit(limit)).all()]

    # -- occurrences and raw answers (plan Part 2, C6) ----------------------------------------

    def write_occurrences(self, updates: Sequence[OccurrenceUpdate], *, station_id: str,
                          deployment_revision: int | None) -> int:
        """Decided occurrences, once per id: a resend (or a later decision of the same id)
        never overwrites what is stored or a person's correction."""
        return self._insert_ignore(OccurrenceRow,
                                   occurrence_rows(updates, station_id, deployment_revision),
                                   "occurrence_id")

    def write_raw_results(self, results: Sequence[RawResult], *, station_id: str) -> int:
        return self._insert_ignore(RawResultRow, raw_rows(results, station_id), "request_id")

    def occurrences(self, *, station_id: str | None = None, status: str | None = None,
                    action: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return list_occurrences(self._engine, station_id=station_id, status=status,
                                action=action, limit=limit)

    def occurrence(self, occurrence_id: str) -> dict[str, Any]:
        return get_occurrence(self._engine, occurrence_id, self._observation_records)

    def correct_occurrence(self, occurrence_id: str, *, status: str, reason: str,
                           reviewer: str, base_revision: int) -> dict[str, Any]:
        try:
            correct_occurrence(self._engine, occurrence_id, status=status, reason=reason,
                               reviewer=reviewer, base_revision=base_revision)
        except ValueError as exc:
            if "revision" in str(exc):
                raise RevisionConflict(str(exc)) from exc
            raise
        return self.occurrence(occurrence_id)

    def occurrences_between(self, start: datetime, end: datetime, *,
                            station_id: str | None = None, limit: int = 1_000_000
                            ) -> tuple[list[dict[str, Any]], bool]:
        return occurrences_between(self._engine, start, end, station_id=station_id,
                                   limit=limit)

    def _observation_records(self, ids: list[str]) -> list[dict[str, Any]]:
        if not ids:
            return []
        with Session(self._engine) as session:
            rows = session.scalars(select(ObservationRow).where(
                ObservationRow.observation_id.in_(ids)).order_by(ObservationRow.t_end)).all()
            return [r.record for r in rows]


class RecordPruner:
    """Prunes old records once at start and then every ``every_s`` (a daemon thread)."""

    def __init__(self, store: RecordStore, *, every_s: float = 86400.0) -> None:
        self.store, self.every_s = store, every_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="vi-prune", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5.0)

    def _loop(self) -> None:
        while True:
            try:
                removed = self.store.prune()
                if any(removed.values()):
                    log.info("pruned old records: %s", removed)
            except Exception:
                log.exception("pruning records failed")
            if self._stop.wait(self.every_s):
                return
