"""Confirmed state over time and its events (plan: docs/vlm-fusion-plan.md).

``logic.stabilize_state`` confirms a value per monitor + entity + predicate from
observations (n of m, hold time, gaps, expiry, clearing, distinct evidence; see
``app.logic.state``). ``logic.state_events`` turns its transitions into events: a supported
change is ``state_changed``; the first state after a start or reconnect is
``state_established`` (not an action); losing the state is ``state_unknown``.
"""

from dataclasses import dataclass, field, replace
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.logic.state import MAX_TRACKERS, Policy, StateMachine
from app.nodes.logic import SafeName
from app.platform.context import NodeContext
from app.platform.observations import (
    FUSED_CAMERA,
    ObservationBatch,
    StateBatch,
    StateUpdate,
    Transition,
    ValueType,
    policy_version,
    short_hash,
    value_text,
)
from app.platform.registry import Port, Stage, node
from app.platform.types import Event, EventCategory, PortType


class StabilizeParams(BaseModel):
    n: int = Field(default=2, ge=1, le=20, description="Agreeing observations needed.")
    m: int = Field(default=3, ge=1, le=20, description="... out of the last this many.")
    change_n: int = Field(default=2, ge=1, le=20, description=(
        "To leave a confirmed value for another: agreeing observations needed."))
    change_m: int = Field(default=3, ge=1, le=20, description="... out of the last this many.")
    min_hold_s: float = Field(default=0.0, ge=0, le=600, description=(
        "The agreeing observations must span at least this many seconds."))
    max_gap_s: float = Field(default=10.0, ge=0, le=3600, description=(
        "Observations further apart than this do not add up."))
    expire_s: float = Field(default=30.0, gt=0, le=86400, description=(
        "Without support for this long the state becomes unknown."))
    clear_n: int = Field(default=0, ge=0, le=20, description=(
        "Unusable answers (invalid, unobservable, failed) that make the state unknown. "
        "0: never."))
    clear_m: int = Field(default=3, ge=1, le=20, description="... out of the last this many.")
    bridge_s: float = Field(default=0.0, ge=0, le=600, description=(
        "A different value confirmed within this long after the state became unknown "
        "counts as a change. 0: always 'established'."))
    monitors: list[SafeName] = Field(default_factory=list, max_length=16,
                                     json_schema_extra={"x-widget": "list"},
                                     description="Only these monitors. Empty: all.")
    predicates: list[SafeName] = Field(default_factory=list, max_length=16,
                                       json_schema_extra={"x-widget": "list"},
                                       description="Only these predicates. Empty: all.")

    @model_validator(mode="after")
    def _consistent(self) -> "StabilizeParams":
        self.policy()  # raises with the reason
        return self

    def policy(self) -> Policy:
        return Policy(n=self.n, m=self.m, change_n=self.change_n, change_m=self.change_m,
                      min_hold_s=self.min_hold_s, max_gap_s=self.max_gap_s,
                      expire_s=self.expire_s, clear_n=self.clear_n, clear_m=self.clear_m,
                      bridge_s=self.bridge_s, version=policy_version(self))


def _view(state: StateMachine, params: BaseModel) -> Any:
    return {"kind": "states", "states": state.view()}


@node("logic.stabilize_state", stage=Stage.LOGIC, title="Confirm state",
      params=StabilizeParams, state=lambda params: StateMachine(params.policy()),
      inputs=(Port("observations", PortType.OBSERVATIONS, required=False,
                   accepts=frozenset({ValueType.BOOL, ValueType.CHOICE, ValueType.NUMBER}),
                   description=(
          "Observations (one camera, several, or fused). Runs every tick so expiry fires "
          "without new ones.")),),
      outputs=(Port("states", PortType.STATES, description=(
          "An update per entity that got evidence or changed this tick.")),),
      view=_view)
def stabilize_state(ctx: NodeContext, inputs: dict, params: StabilizeParams) -> dict:
    """Confirms a state per monitor, entity and predicate before anyone acts on it.

    A value is confirmed when N of the last M valid observations agree (distinct evidence
    only: the same frames twice count once) and span the hold time. Invalid, unobservable
    and failed answers never vote. Without support for Expire seconds, after a clearing
    rule, or when a camera reconnects, the state becomes unknown. The first state after
    unknown is 'established', so a start never looks like an action.
    """
    machine: StateMachine = ctx.state
    batch: ObservationBatch | None = inputs.get("observations")
    items = [o for o in (batch.items if batch else ())
             if (not params.monitors or o.monitor_id in params.monitors)
             and (not params.predicates or o.predicate in params.predicates)]
    updates = machine.feed(ctx.tick_ts, items)
    stamped = tuple(replace(u, provenance=replace(u.provenance, node_id=ctx.node_id,
                                                  policy_version=machine.policy.version))
                    for u in updates)
    return {"states": StateBatch(stamped)}


# --- events ---------------------------------------------------------------------------------

EmitKind = Literal["changed", "established", "unknown"]
EMIT_ALL: tuple[EmitKind, ...] = ("changed", "established", "unknown")


class StateEventsParams(BaseModel):
    name: SafeName = Field(default="state", description="Action name in its events.")
    emit: list[EmitKind] = Field(default_factory=lambda: list(EMIT_ALL),
                                 json_schema_extra={"x-widget": "multi"},
                                 description=(
                                     "changed: a supported change (an action). established: "
                                     "first state after start or reconnect. unknown: lost."))
    changed_to: list[str] = Field(default_factory=list, max_length=16,
                                  json_schema_extra={"x-widget": "list"}, description=(
        "changed / established: only when the new value is one of these (true, false, a "
        "choice, a number). Empty: any."))


@dataclass(slots=True)
class StateEventsState:
    cameras: dict[tuple[str, str, str], tuple[str, ...]] = field(default_factory=dict)


def _camera(update: StateUpdate, state: StateEventsState) -> str:
    key = (update.monitor_id, update.entity_id, update.predicate)
    cameras = update.cameras or state.cameras.get(key, ())
    if update.cameras:
        state.cameras.pop(key, None)
        state.cameras[key] = update.cameras
        while len(state.cameras) > MAX_TRACKERS:
            del state.cameras[next(iter(state.cameras))]
    return cameras[0] if len(cameras) == 1 else FUSED_CAMERA


def _entity_ref(entity: str) -> str:
    return entity if len(entity) <= 64 else f"{entity[:47]}~{short_hash(entity)}"


@node("logic.state_events", stage=Stage.LOGIC, title="State events",
      params=StateEventsParams, state=lambda params: StateEventsState(),
      inputs=(Port("states", PortType.STATES),),
      outputs=(Port("events", PortType.EVENTS, description=(
          "state_changed, state_established or state_unknown per transition.")),))
def state_events(ctx: NodeContext, inputs: dict, params: StateEventsParams) -> dict:
    """Events for confirmed state transitions, at the time the evidence shows them.

    state_changed (a supported change, e.g. open to closed: the action) and
    state_established (first state after a start or reconnect, never an action) are stamped
    at the start of their supporting evidence; state_unknown at the tick it was lost. The
    entity is the event's track id, the predicate its subject (state:<predicate>); from, to,
    confirmation delay, cameras and evidence ids are in its evidence. Ids are stable, so
    storing the same transition twice keeps one event.
    """
    state: StateEventsState = ctx.state
    batch: StateBatch = inputs["states"]
    wanted = {value.lower() for value in params.changed_to}
    events = []
    for u in batch.items:
        camera = _camera(u, state)
        if u.transition is Transition.CHANGED:
            kind, category = "changed", EventCategory.STATE_CHANGED
        elif u.transition is Transition.ESTABLISHED:
            kind, category = "established", EventCategory.STATE_ESTABLISHED
        elif u.transition in (Transition.EXPIRED, Transition.CLEARED, Transition.RESET):
            kind, category = "unknown", EventCategory.STATE_UNKNOWN
        else:
            continue
        if kind not in params.emit:
            continue
        if kind != "unknown" and wanted and value_text(u.state).lower() not in wanted:
            continue
        ts = u.effective_ts if kind != "unknown" and u.effective_ts is not None else u.ts
        delay = (round(u.confirmed_ts - u.effective_ts, 3)
                 if u.confirmed_ts is not None and u.effective_ts is not None else None)
        evidence: dict[str, Any] = {
            "monitor_id": u.monitor_id, "entity_id": u.entity_id, "predicate": u.predicate,
            "transition": u.transition.value, "from": u.previous, "to": u.state,
            "effective_ts": u.effective_ts, "confirmed_ts": u.confirmed_ts,
            "last_supported_ts": u.last_supported_ts,
            "confirmation_delay_s": delay, "unknown_for_s": u.gap_s,
            "cameras": list(u.cameras), "supporting": list(u.supporting),
            "evidence_ids": list(u.evidence_ids), "reason": u.reason,
            "policy_version": u.provenance.policy_version, "model": u.provenance.model_id,
            "prompt_version": u.provenance.prompt_version, "synthetic": u.synthetic}
        event_id = short_hash([u.monitor_id, u.entity_id, u.predicate, u.transition.value,
                               value_text(u.state), round(u.confirmed_ts or u.ts, 6),
                               ctx.node_id], 32)
        events.append(Event(category, ts, camera, event_id=event_id,
                            observed_action=params.name, cycle_id=u.cycle_id,
                            model_version=(u.provenance.model_id or "")[:64] or None,
                            evidence=evidence, subject=f"state:{u.predicate}"[:128],
                            track_id=_entity_ref(u.entity_id)))
    return {"events": events}
