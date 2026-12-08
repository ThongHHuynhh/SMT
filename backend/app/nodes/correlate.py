"""Correlate events (plan: docs/vlm-fusion-plan.md): one station event per occurrence, and
inspections that always resolve (see ``app.logic.correlate``); and Store observations, the
sink for observations, state transitions and inspections."""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.logic.correlate import Deduper, InspectionPolicy, Inspector
from app.nodes.logic import FILTER_WIDGET, SafeName
from app.platform.context import NodeContext
from app.platform.filters import EventFilter
from app.platform.observations import (
    ObservationBatch,
    OccurrenceBatch,
    RawResultBatch,
    StateBatch,
)
from app.platform.registry import Port, SideEffect, Stage, node
from app.platform.types import Event, EventCategory, PortType


class CorrelateParams(BaseModel):
    mode: Literal["dedupe", "inspect"] = Field(default="dedupe", description=(
        "dedupe: several detections of one occurrence (e.g. two cameras) become one station "
        "event. inspect: a trigger opens an inspection that resolves passed, failed, unknown "
        "or missed by its deadline."))
    where: EventFilter = Field(default=EventFilter(), json_schema_extra=FILTER_WIDGET,
                               description="dedupe: events to merge. inspect: trigger events.")
    key: Literal["entity", "track", "zone", "subject", "cycle"] = Field(
        default="entity", description=(
            "dedupe: what must be the same (entity = the event's track id or entity)."))
    window_s: float = Field(default=2.0, ge=0, le=60, description=(
        "dedupe: detections whose event times lie this close are one occurrence."))
    wait_s: float = Field(default=3.0, ge=0, le=120, description=(
        "dedupe: wait this long after the first detection for the others, then emit."))
    name: SafeName = Field(default="station", description="Action name in its events.")
    resolve: Literal["state", "observation"] = Field(default="state", description=(
        "inspect: state = the confirmed state at the trigger time (wire states); "
        "observation = an answer to evidence taken for this trigger (wire observations)."))
    monitor_id: SafeName = Field(default="monitor", description="inspect: the monitor.")
    predicate: SafeName = Field(default="state", description="inspect: what is checked.")
    expected: str = Field(default="true", min_length=1, max_length=40,
                          description="inspect: the value that passes (true, false, a choice).")
    deadline_s: float = Field(default=10.0, gt=0, le=600, description=(
        "inspect: resolve by then; without evidence: missed."))
    entity: Literal["fixed", "track", "zone"] = Field(default="fixed", description=(
        "inspect: which item the trigger is about, named as Evidence window names it."))
    entity_id: SafeName = Field(default="item", description="inspect: fixed name or prefix.")

    @model_validator(mode="after")
    def _wait_covers_window(self) -> "CorrelateParams":
        if self.mode == "dedupe" and self.wait_s < self.window_s:
            raise ValueError("wait_s must be at least window_s, or late detections split")
        return self

    def wiring_problem(self, wired: set[str]) -> str | None:
        if "events" not in wired:
            return "wire the events input"
        if self.mode == "inspect" and self.resolve == "state" and "states" not in wired:
            return "inspect by state needs the states input wired (from Confirm state)"
        if self.mode == "inspect" and self.resolve == "observation" and \
                "observations" not in wired:
            return "inspect by observation needs the observations input wired"
        return None


def _make(params: CorrelateParams) -> Deduper | Inspector:
    if params.mode == "dedupe":
        return Deduper(where=params.where, key=params.key, window_s=params.window_s,
                       wait_s=params.wait_s, name=params.name)
    return Inspector(InspectionPolicy(
        where=params.where, monitor_id=params.monitor_id, predicate=params.predicate,
        expected=params.expected, resolve=params.resolve, deadline_s=params.deadline_s,
        entity=params.entity, entity_id=params.entity_id, name=params.name))


def _view(state: Deduper | Inspector, params: BaseModel) -> Any:
    if isinstance(state, Inspector):
        return {"kind": "inspections", "open": [
            {"inspection_id": i.inspection_id, "entity_id": i.entity_id,
             "trigger_ts": i.trigger.ts, "deadline_ts": i.deadline}
            for i in state.open.values()], "late": state.late}
    return {"kind": "occurrences", "open": len(state.open), "unkeyed": state.unkeyed}


@node("logic.correlate_events", stage=Stage.LOGIC, title="Correlate events",
      params=CorrelateParams, state=_make,
      inputs=(Port("events", PortType.EVENTS, required=False,
                   description="dedupe: detections. inspect: triggers."),
              Port("states", PortType.STATES, required=False,
                   description="inspect by state: from Confirm state."),
              Port("observations", PortType.OBSERVATIONS, required=False,
                   description="inspect by observation: answers about the trigger.")),
      outputs=(Port("events", PortType.EVENTS, description=(
          "dedupe: one event per occurrence with every source. inspect: inspection_started "
          "and inspection_resolved.")),),
      view=_view)
def correlate_events(ctx: NodeContext, inputs: dict, params: CorrelateParams) -> dict:
    """One station event per occurrence, or inspections that always resolve.

    dedupe matches detections by the same item (or track, zone, subject) and event time,
    never by time alone, and a camera seeing two in a row keeps them two. inspect opens an
    inspection at each trigger (its id goes with the evidence through the vision model)
    and resolves it by the deadline: passed / failed from the confirmed state at the trigger
    time or from the answer, unknown when evidence came but decided nothing, missed when
    none came. A late answer never changes a resolved inspection or another cycle's. Runs
    every tick so deadlines fire.
    """
    events = inputs.get("events") or []
    if params.mode == "dedupe":
        deduper: Deduper = ctx.state
        return {"events": deduper.feed(ctx.tick_ts, events, ctx.node_id)}
    inspector: Inspector = ctx.state
    states: StateBatch | None = inputs.get("states")
    observations: ObservationBatch | None = inputs.get("observations")
    return {"events": inspector.feed(ctx.tick_ts, events, list(states.items) if states else [],
                                     list(observations.items) if observations else [],
                                     ctx.node_id)}


# --- storage --------------------------------------------------------------------------------


class StoreRecordsParams(BaseModel):
    observations: bool = Field(default=True, description="Store the observations wired in.")
    transitions: bool = Field(default=True, description="Store state transitions (not every "
                                                        "update).")
    inspections: bool = Field(default=True, description=(
        "Store inspections from inspection_started / inspection_resolved events."))
    occurrences: bool = Field(default=True, description="Store decided actions.")
    raw_results: bool = Field(default=True, description="Store raw-prompt answers.")


@node("result.store_records", stage=Stage.RESULT, title="Store observations",
      params=StoreRecordsParams, side_effect=SideEffect.EXTERNAL,
      inputs=(Port("observations", PortType.OBSERVATIONS, required=False),
              Port("states", PortType.STATES, required=False),
              Port("events", PortType.EVENTS, required=False,
                   description="Inspection events (others are ignored)."),
              Port("occurrences", PortType.OCCURRENCES, required=False,
                   description="Decided actions (from Confirm actions)."),
              Port("raw_results", PortType.RAW_RESULTS, required=False,
                   description="Raw-prompt answers, for review and replay.")))
def store_records(ctx: NodeContext, inputs: dict, params: StoreRecordsParams) -> dict:
    """Stores observations, state transitions and inspections with their provenance, for
    review, corrections and metrics. Skipped in preview. Writing the same record twice keeps
    one; a monitor's result never overwrites a person's correction."""
    records = ctx.services.records
    observations: ObservationBatch | None = inputs.get("observations")
    states: StateBatch | None = inputs.get("states")
    events: list[Event] = [e for e in inputs.get("events") or []
                           if e.category in (EventCategory.INSPECTION_STARTED,
                                             EventCategory.INSPECTION_RESOLVED)]
    occurrences: OccurrenceBatch | None = inputs.get("occurrences")
    raws: RawResultBatch | None = inputs.get("raw_results")
    if not ((observations and observations.items) or (states and states.items) or events
            or (occurrences and occurrences.items) or (raws and raws.items)):
        return {}
    if records is None:
        raise RuntimeError("no record store in this runtime")
    revision = ctx.services.deployment_revision
    if params.observations and observations:
        records.write_observations(observations.items, station_id=ctx.services.station_id,
                                   deployment_revision=revision)
    if params.transitions and states:
        records.write_transitions(states.items, deployment_revision=revision)
    if params.inspections and events:
        records.write_inspection_events(events, station_id=ctx.services.station_id,
                                        deployment_revision=revision)
    if params.occurrences and occurrences and occurrences.items:
        records.write_occurrences(occurrences.items, station_id=ctx.services.station_id,
                                  deployment_revision=revision)
    if params.raw_results and raws and raws.items:
        records.write_raw_results(raws.items, station_id=ctx.services.station_id)
    return {}
