"""Occurrences: one physical action across windows, decided once (plan Part 2, C5).

``logic.track_occurrences`` follows each action through overlapping windows (shared frames,
overlapping spans, phases; see ``app.logic.occurrence``) and reports analysed time, skipped
time, answer outcomes and delay every reporting period. ``logic.finalize_occurrences``
decides each occurrence once: ``occurrence_confirmed`` (one counted action, e.g. one
release) or ``occurrence_uncertain`` (seen but not confirmed, ambiguous, never completed or
interrupted). Counts are distinct confirmed occurrence ids, never window counts.
"""

from typing import Any

from pydantic import BaseModel, Field

from app.logic.occurrence import (
    CoverageMeter,
    FinalizerPolicy,
    OccurrenceFinalizer,
    OccurrenceTracker,
    TrackerPolicy,
)
from app.nodes.logic import SafeName
from app.platform.context import NodeContext
from app.platform.observations import (
    FUSED_CAMERA,
    ObservationBatch,
    OccurrenceBatch,
    OccurrenceStatus,
    ValueType,
    short_hash,
)
from app.platform.registry import Port, Stage, node
from app.platform.types import Event, EventCategory, PortType


class TrackParams(BaseModel):
    actions: list[SafeName] = Field(default_factory=list, max_length=16,
                                    json_schema_extra={"x-widget": "list"},
                                    description="Only these actions. Empty: all.")
    join_s: float = Field(default=0.5, ge=0, le=10, description=(
        "Spans this close count as overlapping (without shared frames)."))
    expire_s: float = Field(default=20.0, gt=0, le=600, description=(
        "An action not completed and not seen for this long ends as never completed."))
    memory_s: float = Field(default=60.0, gt=0, le=3600, description=(
        "A completed action is remembered this long, so repeats never count again."))
    report_s: float = Field(default=60.0, ge=5, le=3600, description=(
        "Seconds between coverage reports (analysed and skipped time, failures, delay)."))


class _TrackState:
    def __init__(self, params: TrackParams) -> None:
        self.tracker = OccurrenceTracker(TrackerPolicy(
            join_s=params.join_s, expire_s=params.expire_s, memory_s=params.memory_s,
            actions=frozenset(params.actions)))
        self.coverage = CoverageMeter(report_s=params.report_s)


def _track_view(state: _TrackState, params: BaseModel) -> Any:
    return {"kind": "occurrences", "live": [o.update(o.last_tick).to_dict()
                                            for o in state.tracker.live][-20:],
            "fenced": state.tracker.fenced}


@node("logic.track_occurrences", stage=Stage.LOGIC, title="Track actions",
      params=TrackParams, state=_TrackState, view=_track_view,
      inputs=(Port("observations", PortType.OBSERVATIONS, required=False,
                   accepts=frozenset({ValueType.ACTION}), description=(
          "Action observations (from Vision task with Type Actions).")),
              Port("events", PortType.EVENTS, required=False, description=(
                  "coverage_gap events of the windows, for the coverage report."))),
      outputs=(Port("occurrences", PortType.OCCURRENCES, description=(
          "Every occurrence that changed this tick.")),
               Port("events", PortType.EVENTS, description="coverage_report per period.")))
def track_occurrences(ctx: NodeContext, inputs: dict, params: TrackParams) -> dict:
    """Follows each action through overlapping windows, so one action is one occurrence.

    The same frames in several windows, overlapping spans with fitting phases (time alone
    never), give one occurrence; two entries of one answer are two actions; an observation
    that fits two occurrences makes both ambiguous. A camera restart interrupts open ones and
    fences off old observations. Runs every tick so stale ones expire on time.
    """
    state: _TrackState = ctx.state
    state.tracker.node_id = ctx.node_id
    batch: ObservationBatch | None = inputs.get("observations")
    observations = list(batch.items) if batch else []
    gaps = [e for e in inputs.get("events") or [] if e.category is EventCategory.COVERAGE_GAP]
    updates = state.tracker.feed(ctx.tick_ts, observations)
    state.coverage.add(ctx.tick_ts, observations,
                       [float(e.evidence.get("seconds") or 0.0) for e in gaps])
    events = []
    if state.coverage.due(ctx.tick_ts):
        monitor = next((o.monitor_id for o in observations), None) or \
            next((str(e.observed_action) for e in gaps if e.observed_action), "monitor")
        report = state.coverage.report(ctx.tick_ts)
        events.append(Event(EventCategory.COVERAGE_REPORT, ctx.tick_ts, FUSED_CAMERA,
                            event_id=short_hash([ctx.node_id, round(ctx.tick_ts, 6)], 32),
                            observed_action=monitor, subject="coverage", evidence=report))
    return {"occurrences": OccurrenceBatch(tuple(updates)), "events": events}


class FinalizeParams(BaseModel):
    confirm_n: int = Field(default=2, ge=1, le=10, description=(
        "Distinct confirmations of the completion needed (different frames or windows). "
        "1: one window is enough."))
    confirm_cameras: int = Field(default=1, ge=1, le=8, description=(
        "Different cameras that must have seen it."))
    settle_s: float = Field(default=6.0, ge=0, le=600, description=(
        "No new evidence this long: decide with what came (uncertain if not enough)."))
    report_incomplete: bool = Field(default=True, description=(
        "Report actions that started but never completed as uncertain."))
    name: SafeName | None = Field(default=None, description=(
        "Action name on the events. Empty: the action's own name."))


def _finalize_view(state: OccurrenceFinalizer, params: BaseModel) -> Any:
    return {"kind": "finalizer", "pending": len(state.pending), "late": state.late}


@node("logic.finalize_occurrences", stage=Stage.LOGIC, title="Confirm actions",
      params=FinalizeParams,
      state=lambda p: OccurrenceFinalizer(FinalizerPolicy(
          confirm_n=p.confirm_n, confirm_cameras=p.confirm_cameras, settle_s=p.settle_s,
          report_incomplete=p.report_incomplete)),
      view=_finalize_view,
      inputs=(Port("occurrences", PortType.OCCURRENCES, required=False),),
      outputs=(Port("events", PortType.EVENTS, description=(
          "occurrence_confirmed (counted) or occurrence_uncertain, once per occurrence.")),
               Port("occurrences", PortType.OCCURRENCES,
                    description="The decided occurrences, for storage.")))
def finalize_occurrences(ctx: NodeContext, inputs: dict, params: FinalizeParams) -> dict:
    """Decides each action once: confirmed when its completion is seen by enough distinct
    evidence (and cameras), otherwise uncertain when evidence stops. One event per
    occurrence id, so counting events counts actions; a later repeat changes nothing."""
    finalizer: OccurrenceFinalizer = ctx.state
    batch: OccurrenceBatch | None = inputs.get("occurrences")
    finals = finalizer.feed(ctx.tick_ts, list(batch.items) if batch else [])
    events = []
    for f in finals:
        u = f.update
        confirmed = u.status is OccurrenceStatus.CONFIRMED
        cameras = [c for c in u.cameras if c != FUSED_CAMERA]
        evidence = {"occurrence_id": u.occurrence_id, "monitor_id": u.monitor_id,
                    "entity_id": u.entity_id, "action": u.action, "status": u.status.value,
                    "reason": f.reason, "first_ts": u.first_ts, "last_ts": u.last_ts,
                    "completed_ts": u.completed_ts, "phases": list(u.phases),
                    "confirmations": u.completed_windows, "windows": len(u.evidence_ids),
                    "cameras": cameras, "frame_ids": list(u.frame_ids)[:20],
                    "observation_ids": list(u.observation_ids), "ambiguous": u.ambiguous,
                    "reporting_delay_s": round(ctx.tick_ts - u.completed_ts, 3)
                    if u.completed_ts is not None else None,
                    "task_version": u.provenance.task_version, "model": u.provenance.model_id,
                    "synthetic": u.synthetic}
        events.append(Event(
            EventCategory.OCCURRENCE_CONFIRMED if confirmed else EventCategory.OCCURRENCE_UNCERTAIN,
            u.completed_ts if u.completed_ts is not None else u.first_ts,
            cameras[0] if len(cameras) == 1 else FUSED_CAMERA,
            event_id=short_hash([ctx.node_id, u.occurrence_id], 32),
            observed_action=(params.name or u.action)[:256], cycle_id=u.cycle_id,
            model_version=(u.provenance.model_id or "")[:64] or None, evidence=evidence,
            subject=f"action:{u.action}"[:128], track_id=u.entity_id[:64]))
    return {"events": events, "occurrences": OccurrenceBatch(tuple(f.update for f in finals))}
