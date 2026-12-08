"""Flow nodes: link monitors in sequence and combine conditions.

Gate (run a branch only while a window is open), Rule (an event while one window is open
and another is not), Schedule (an event every N seconds, to ask a model regularly).
Window logic lives in ``app.logic.rules.Window``.
"""

import math
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.logic.rules import Pair, Window
from app.nodes.logic import FILTER_WIDGET, SafeName, _events
from app.platform.context import NodeContext, NodeSkip
from app.platform.filters import EventFilter
from app.platform.registry import Port, Stage, node
from app.platform.types import Event, EventCategory, PortType


class WindowSpec(BaseModel):
    """From a start event to the next end event, or max_s after the start."""

    model_config = ConfigDict(extra="forbid")

    start: EventFilter = Field(description="Event that opens it.", json_schema_extra=FILTER_WIDGET)
    end: EventFilter | None = Field(default=None, description="Event that closes it. Empty: "
                                                              "open max_s after each start.",
                                    json_schema_extra=FILTER_WIDGET)
    max_s: float | None = Field(default=None, gt=0, le=86400,
                                description="Close at the latest this long after the start.")
    pair: Pair = Field(default="any", description="any: one window for everything; track, "
                                                  "subject or zone: one window each, and only "
                                                  "events of the same one count.")

    @model_validator(mode="after")
    def _closes(self) -> "WindowSpec":
        if self.end is None and self.max_s is None:
            raise ValueError("give an end event or max_s, or the window never closes")
        return self

    def build(self) -> Window:
        return Window(self.start, self.end, self.max_s, self.pair)


def _restarted(state: Any, tick_ts: float) -> bool:
    """True when the source clock went back (a replay started again); records the tick."""
    restarted = state.last_ts is not None and tick_ts < state.last_ts
    state.last_ts = tick_ts
    return restarted


# --- gate --------------------------------------------------------------------------------

class GateParams(BaseModel):
    window: WindowSpec = Field(default=WindowSpec(
        start=EventFilter(categories=[EventCategory.ACTION_STARTED]),
        end=EventFilter(categories=[EventCategory.ACTION_COMPLETED])),
        description="Pass the value only while this window is open (pair must be any).")

    @model_validator(mode="after")
    def _one_window(self) -> "GateParams":
        if self.window.pair != "any":
            raise ValueError("a gate has one window: set pair to any")
        return self


@node("result.probe", stage=Stage.RESULT, title="Probe",
      inputs=(Port("value", PortType.ANY, required=False,
                   description="Any output to look at; it passes on unchanged."),),
      outputs=(Port("value", PortType.ANY, description="The same value, for onward wiring."),))
def probe(ctx: NodeContext, inputs: dict, params: BaseModel) -> dict:
    """Shows what flows through a wire (the editor's run shows its value). Changes nothing."""
    value = inputs.get("value")
    if value is None:
        raise NodeSkip("nothing on the wire this tick")
    return {"value": value}


@dataclass(slots=True)
class GateState:
    window: Window
    last_ts: float | None = None


@node("logic.gate", stage=Stage.LOGIC, title="Gate", params=GateParams,
      state=lambda p: GateState(p.window.build()), every_tick=True,
      inputs=(Port("value", PortType.ANY, description="Anything: a clip, pictures, events."),
              Port("events", PortType.EVENTS, description="Events that open and close it.")),
      outputs=(Port("value", PortType.ANY, description="The value while open; nodes after "
                                                       "it skip while closed."),))
def gate(ctx: NodeContext, inputs: dict, params: GateParams) -> dict:
    """Pass a value only while a window is open, e.g. ask a model only during one step."""
    state: GateState = ctx.state
    if _restarted(state, ctx.tick_ts):
        state.window = params.window.build()
    state.window.feed(_events(inputs))
    state.window.expire(ctx.tick_ts)
    if not state.window.open_at(ctx.tick_ts):
        raise NodeSkip("closed")
    if inputs.get("value") is None:
        raise NodeSkip("open, no value this tick")
    return {"value": inputs["value"]}


# --- rule --------------------------------------------------------------------------------

class RuleParams(BaseModel):
    name: SafeName = Field(default="rule", description="Action name in rule_triggered events.")
    when: EventFilter = Field(default=EventFilter(), description="Event that may trigger it.",
                              json_schema_extra=FILTER_WIDGET)
    during: WindowSpec | None = Field(default=None, description="Only while this window is "
                                                                "open. Empty: always.")
    unless: WindowSpec | None = Field(default=None, description="Never while this window is "
                                                                "open.")
    late_s: float = Field(default=0.0, ge=0, le=10, description=(
        "Wait this long for late window events before deciding. 0: decide at once."))


@dataclass(slots=True)
class RuleState:
    during: Window | None
    unless: Window | None
    waiting: list[Event] = field(default_factory=list)
    last_ts: float | None = None


def _rule_state(params: RuleParams) -> RuleState:
    return RuleState(params.during.build() if params.during else None,
                     params.unless.build() if params.unless else None)


@node("logic.rule", stage=Stage.LOGIC, title="Rule", params=RuleParams, state=_rule_state,
      every_tick=True,
      inputs=(Port("events", PortType.EVENTS, description="Events that may trigger it."),
              Port("context", PortType.EVENTS, required=False,
                   description="Events that open and close its windows. Empty: the same as "
                               "events.")),
      outputs=(Port("events", PortType.EVENTS,
                    description="rule_triggered per matching event, with its who and where."),))
def rule(ctx: NodeContext, inputs: dict, params: RuleParams) -> dict:
    """An event while one window is open and another is not, e.g. a hand in the press zone
    while the press runs."""
    state: RuleState = ctx.state
    if _restarted(state, ctx.tick_ts):
        fresh = _rule_state(params)
        state.during, state.unless, state.waiting = fresh.during, fresh.unless, []
    events = _events(inputs)
    context = _events(inputs, "context") if inputs.get("context") is not None else events
    for window in (state.during, state.unless):
        if window is not None:
            window.feed(context)
    state.waiting += [e for e in events if params.when.matches(e)]
    due = [e for e in state.waiting if e.ts <= ctx.tick_ts - params.late_s]
    state.waiting = [e for e in state.waiting if e.ts > ctx.tick_ts - params.late_s]
    out: list[Event] = []
    seen: set[str] = set()
    for event in sorted(due, key=lambda e: e.ts):
        if event.event_id in seen:
            continue
        seen.add(event.event_id)
        if state.during is not None and not state.during.open_for(event):
            continue
        if state.unless is not None and state.unless.open_for(event):
            continue
        out.append(Event(EventCategory.RULE_TRIGGERED, event.ts, event.camera_id,
                         observed_action=params.name, subject=event.subject,
                         track_id=event.track_id, zone_id=event.zone_id, score=event.score,
                         evidence={"rule": params.name, "source_event_id": event.event_id,
                                   "source_category": event.category.value}))
    for window in (state.during, state.unless):
        if window is not None:
            window.expire(ctx.tick_ts - params.late_s)
    return {"events": out}


# --- schedule ----------------------------------------------------------------------------

class ScheduleParams(BaseModel):
    every_s: float = Field(default=60.0, ge=1, le=86400, description="Seconds between events.")
    camera_id: str = Field(default="cam0", min_length=1, max_length=64,
                           description="Camera written on its events (and pictures taken).")
    during: WindowSpec | None = Field(default=None, description="Only while this window is "
                                                                "open, e.g. a zone occupied.")
    name: SafeName = Field(default="schedule", description="Action name in its events.")


@dataclass(slots=True)
class ScheduleState:
    during: Window | None
    next_ts: float | None = None
    last_ts: float | None = None


@node("logic.schedule", stage=Stage.LOGIC, title="Schedule", params=ScheduleParams,
      state=lambda p: ScheduleState(p.during.build() if p.during else None), every_tick=True,
      inputs=(Port("events", PortType.EVENTS, required=False,
                   description="Events that open and close its window, if it has one."),),
      outputs=(Port("events", PortType.EVENTS, description="scheduled, every N seconds."),))
def schedule(ctx: NodeContext, inputs: dict, params: ScheduleParams) -> dict:
    """An event every N seconds (optionally only while a window is open), e.g. to ask a
    vision model regularly."""
    state: ScheduleState = ctx.state
    if _restarted(state, ctx.tick_ts):
        state.during, state.next_ts = (params.during.build() if params.during else None), None
    if state.during is not None:
        state.during.feed(_events(inputs))
        state.during.expire(ctx.tick_ts)
        if not state.during.open_at(ctx.tick_ts):
            state.next_ts = None  # start counting again when it opens
            return {"events": []}
    now = ctx.tick_ts
    if state.next_ts is None:
        state.next_ts = now  # fire at once when watching starts
    if now < state.next_ts:
        return {"events": []}
    behind = math.floor((now - state.next_ts) / params.every_s)
    state.next_ts += (behind + 1) * params.every_s  # one event, never a burst after a pause
    return {"events": [Event(EventCategory.SCHEDULED, now, params.camera_id,
                             observed_action=params.name, evidence={"every_s": params.every_s})]}
