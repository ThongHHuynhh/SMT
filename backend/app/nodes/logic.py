"""Generic logic nodes over events: merge, count, time between, idle, threshold.

Every event these nodes emit carries the node's ``name`` as its action
(``observed_action``), so a metric can pick e.g. "counted, action placements".

Every node selects events with an ``EventFilter`` (category, subject, zone, track,
action, camera), so the same nodes answer "glasses placed per hour" at a desk and
"people through the entrance" in a shop. Logic lives in ``app.logic.rules``.
"""

from dataclasses import dataclass
from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field
from pydantic.json_schema import JsonDict

from app.core.names import check_safe_name
from app.logic.rules import Counter, GroupBy, Idle, Op, Pair, Timer, crosses, measure
from app.platform.context import NodeContext
from app.platform.filters import EventFilter
from app.platform.registry import Port, Stage, node
from app.platform.types import Count, Event, EventCategory, PortType

FILTER_WIDGET: JsonDict = {"x-widget": "event_filter"}


def _events(inputs: dict, name: str = "events") -> list[Event]:
    return inputs.get(name) or []


SafeName = Annotated[str, AfterValidator(check_safe_name)]


# --- merge -------------------------------------------------------------------------------

MERGE_PORTS = "abcdefgh"

@node("logic.merge_events", stage=Stage.LOGIC, title="Merge events",
      inputs=tuple(Port(name, PortType.EVENTS, required=name == "a") for name in MERGE_PORTS),
      outputs=(Port("events", PortType.EVENTS, description="All inputs, oldest first."),))
def merge_events(ctx: NodeContext, inputs: dict, params: BaseModel) -> dict:
    """Join up to eight event streams into one, e.g. to store them with one node."""
    merged = [e for name in MERGE_PORTS for e in _events(inputs, name)]
    return {"events": sorted(merged, key=lambda e: e.ts)}


# --- counter -----------------------------------------------------------------------------

class CounterParams(BaseModel):
    where: EventFilter = Field(default=EventFilter(), description="Events to count.",
                               json_schema_extra=FILTER_WIDGET)
    window_s: float | None = Field(default=None, gt=0, le=86400,
                                   description="Count only the last N seconds. Empty: since "
                                               "start.")
    group_by: GroupBy = Field(default="none", description="Also count per zone, subject, "
                                                         "track or action.")
    min_gap_s: float | None = Field(default=None, gt=0, le=3600,
                                    description="Skip a match this close to the last counted "
                                                "one (e.g. both hands for one placement).")
    once_per_track: bool = Field(default=False, description=(
        "Count each tracked object once, e.g. a jar that wobbles back over the zone edge. "
        "Events without a track always count."))
    alert_at: int | None = Field(default=None, ge=1,
                                 description="Emit rule_triggered when the count reaches this.")
    emit_counted: bool = Field(default=True, description="Emit a counted event per item, so "
                                                         "metrics count what this counts.")
    name: SafeName = Field(default="count", description="Action name in its events.")


@dataclass(slots=True)
class CounterState:
    counter: Counter
    alerted: bool = False
    last_ts: float | None = None


@node("logic.counter", stage=Stage.LOGIC, title="Counter", params=CounterParams,
      state=lambda p: CounterState(Counter(p.where, p.window_s, p.group_by, p.min_gap_s,
                                           p.once_per_track)),
      every_tick=True, inputs=(Port("events", PortType.EVENTS),),
      outputs=(Port("count", PortType.COUNT, description="Running count at the tick time."),
               Port("events", PortType.EVENTS, description="counted per item; "
                                                         "rule_triggered at alert_at.")))
def counter(ctx: NodeContext, inputs: dict, params: CounterParams) -> dict:
    """Count matching events since the start, or within a moving time window."""
    state: CounterState = ctx.state
    if state.last_ts is not None and ctx.tick_ts < state.last_ts:  # source restarted
        state.counter = Counter(params.where, params.window_s, params.group_by,
                                params.min_gap_s, params.once_per_track)
        state.alerted = False
    state.last_ts = ctx.tick_ts
    if params.alert_at is not None and state.counter.value(ctx.tick_ts)[0] < params.alert_at:
        state.alerted = False  # dropped below (moving window) before this tick's events
    counted = state.counter.feed(_events(inputs))
    value, groups = state.counter.value(ctx.tick_ts)
    out: list[Event] = []
    if params.emit_counted:
        out += [Event(EventCategory.COUNTED, e.ts, e.camera_id, subject=e.subject,
                      track_id=e.track_id, zone_id=e.zone_id, observed_action=params.name,
                      evidence={"source_event_id": e.event_id,
                                "source_category": e.category.value})
                for e in counted]
    if params.alert_at is not None and value >= params.alert_at and not state.alerted:
        state.alerted = True
        out.append(Event(EventCategory.RULE_TRIGGERED, ctx.tick_ts,
                         counted[-1].camera_id if counted else "", observed_action=params.name,
                         evidence={"rule": params.name, "count": value,
                                   "alert_at": params.alert_at}))
    return {"count": Count(ctx.tick_ts, value, groups, params.window_s), "events": out}


# --- timer -------------------------------------------------------------------------------

class TimerParams(BaseModel):
    start: EventFilter = Field(default=EventFilter(), description="Event that starts it.",
                               json_schema_extra=FILTER_WIDGET)
    end: EventFilter = Field(default=EventFilter(), description="Event that stops it.",
                             json_schema_extra=FILTER_WIDGET)
    pair: Pair = Field(default="track", description="Start and end must share this: the same "
                                                    "tracked person, subject, zone, or any.")
    max_s: float | None = Field(default=None, gt=0, le=86400,
                                description="Drop durations longer than this. Empty: no "
                                            "limit.")
    name: SafeName = Field(default="duration", description="Name in duration_measured events.")


@dataclass(slots=True)
class TimerState:
    timer: Timer
    last_ts: float | None = None


@node("logic.timer", stage=Stage.LOGIC, title="Time between", params=TimerParams,
      state=lambda p: TimerState(Timer(p.start, p.end, p.pair, p.max_s)),
      every_tick=True, inputs=(Port("events", PortType.EVENTS),),
      outputs=(Port("events", PortType.EVENTS,
                    description="duration_measured with seconds in evidence, dated at the end "
                                "event."),))
def timer(ctx: NodeContext, inputs: dict, params: TimerParams) -> dict:
    """Seconds from a start event to the next end event, e.g. cycle time between placements."""
    state: TimerState = ctx.state
    if state.last_ts is not None and ctx.tick_ts < state.last_ts:  # source restarted
        state.timer = Timer(params.start, params.end, params.pair, params.max_s)
    state.last_ts = ctx.tick_ts
    measured = state.timer.feed(_events(inputs))
    state.timer.expire(ctx.tick_ts)  # after pairing, so a late end still finds its start
    out = []
    for m in measured:
        out.append(Event(EventCategory.DURATION_MEASURED, m.end.ts, m.end.camera_id,
                         subject=m.end.subject, track_id=m.end.track_id, zone_id=m.end.zone_id,
                         observed_action=params.name,
                         evidence={"name": params.name, "seconds": round(m.seconds, 3),
                                   "start_ts": round(m.start.ts, 3),
                                   "start_event_id": m.start.event_id,
                                   "end_event_id": m.end.event_id}))
    return {"events": out}


# --- idle --------------------------------------------------------------------------------

class IdleParams(BaseModel):
    where: EventFilter = Field(default=EventFilter(),
                               description="Events that count as activity.",
                               json_schema_extra=FILTER_WIDGET)
    seconds: float = Field(default=60.0, gt=0, le=86400,
                           description="No activity this long counts as idle.")
    late_s: float = Field(default=2.0, ge=0, le=60,
                          description="Wait this long for late events before deciding.")
    name: SafeName = Field(default="idle", description="Action name in its events.")


def _idle(params: IdleParams) -> Idle:
    camera = params.where.camera_id or ""
    exact = camera if "*" not in camera and "?" not in camera else ""
    return Idle(params.where, params.seconds, params.late_s, camera_id=exact)


@dataclass(slots=True)
class IdleState:
    idle: Idle
    last_ts: float | None = None


@node("logic.idle", stage=Stage.LOGIC, title="Idle", params=IdleParams,
      state=lambda p: IdleState(_idle(p)), every_tick=True,
      inputs=(Port("events", PortType.EVENTS),),
      outputs=(Port("events", PortType.EVENTS,
                    description="idle_started, then idle_ended with the idle seconds."),))
def idle(ctx: NodeContext, inputs: dict, params: IdleParams) -> dict:
    """Idle when no matching event happened for a while; ends at the next one."""
    state: IdleState = ctx.state
    if state.last_ts is not None and ctx.tick_ts < state.last_ts:  # source restarted
        state.idle = _idle(params)
    state.last_ts = ctx.tick_ts
    category = {"started": EventCategory.IDLE_STARTED, "ended": EventCategory.IDLE_ENDED}
    return {"events": [Event(category[c.kind], c.ts, c.camera_id, observed_action=params.name,
                             evidence={"seconds": round(c.seconds, 3)})
                       for c in state.idle.feed(ctx.tick_ts, _events(inputs))]}


# --- threshold ---------------------------------------------------------------------------

class ThresholdParams(BaseModel):
    where: EventFilter = Field(default=EventFilter(
        categories=[EventCategory.DURATION_MEASURED]), description="Events to check.",
        json_schema_extra=FILTER_WIDGET)
    field_name: str = Field(default="seconds", description="score, or a number in the event's "
                                                           "evidence such as seconds.")
    op: Op = Field(default=">", description="Comparison.")
    value: float = Field(default=60.0, description="Threshold.")
    name: SafeName = Field(default="rule", description="Name in rule_triggered events.")


@node("logic.threshold", stage=Stage.LOGIC, title="Threshold", params=ThresholdParams,
      inputs=(Port("events", PortType.EVENTS),),
      outputs=(Port("events", PortType.EVENTS,
                    description="rule_triggered for each event past the threshold."),))
def threshold(ctx: NodeContext, inputs: dict, params: ThresholdParams) -> dict:
    """Alert when an event's number passes a limit, e.g. a cycle longer than 90 s."""
    out = []
    for event in _events(inputs):
        if not params.where.matches(event):
            continue
        number = measure(event, params.field_name)
        if number is not None and crosses(params.op, number, params.value):
            out.append(Event(EventCategory.RULE_TRIGGERED, event.ts, event.camera_id,
                             observed_action=params.name,
                             subject=event.subject, track_id=event.track_id,
                             zone_id=event.zone_id, score=event.score,
                             evidence={"rule": params.name, "field": params.field_name,
                                       "value": number, "op": params.op,
                                       "threshold": params.value,
                                       "source_event_id": event.event_id}))
    return {"events": out}

