"""Correlate events into station occurrences and inspections (pure code, no models).

**Dedupe** (``Deduper``): several detections of one occurrence (e.g. two cameras each see
the lid close) become one station event. Events match when they have the same kind, action
and canonical key (entity, track, zone or subject) and their **event times** lie within
``window_s`` of the occurrence's first event. Time alone never matches: two different
entities stay separate, and a second event from a camera already in the occurrence starts
a new occurrence (one camera seeing two closings in a row means two). An occurrence is
emitted once, ``wait_s`` after its first event arrived (tick time), listing every source.

**Inspections** (``Inspector``): a trigger event (e.g. the item leaves the station) opens
an inspection with an id derived from the trigger (``inspection_id_for``), so answers to
evidence taken for it carry the same id through the asynchronous model. It resolves by
``deadline_s``:

- ``state``: the confirmed state of monitor + entity + predicate *at the trigger time*
  (also when it is confirmed a little later from evidence that began before the trigger).
  Known: passed when it equals ``expected``, else failed. Still unknown at the deadline:
  ``unknown`` when evidence about that entity came in (but nothing was confirmed), else
  ``missed``. A state of another cycle never counts.
- ``observation``: the first valid observation carrying the inspection (or trigger) id
  decides; only unusable answers by the deadline: ``unknown``; none: ``missed``.

A result for an inspection already resolved is counted as late and changes nothing; it can
never attach to another inspection or cycle because matching is by id. Every inspection
resolves (``missed`` at the latest). Bounded: ``MAX_OPEN`` open items (the oldest is
resolved early past that), ``MAX_REMEMBERED`` resolved ids, ``MAX_HISTORY`` state intervals
per key.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

from app.platform.filters import EventFilter
from app.platform.observations import (
    FUSED_CAMERA,
    Observation,
    StateUpdate,
    Transition,
    Value,
    inspection_id_for,
    short_hash,
    value_text,
)
from app.platform.types import Event, EventCategory, VerificationStatus

MAX_OPEN = 256
MAX_REMEMBERED = 1024
MAX_HISTORY = 32

KeyMode = Literal["entity", "track", "zone", "subject", "cycle"]
StateKey = tuple[str, str, str]


def correlation_key(event: Event, mode: KeyMode) -> str | None:
    if mode == "entity":
        return event.track_id or event.evidence.get("entity_id")
    if mode == "track":
        return f"{event.subject}#{event.track_id}" if event.track_id else None
    if mode == "zone":
        return event.zone_id
    if mode == "cycle":
        return event.cycle_id
    return event.subject


# --- dedupe ---------------------------------------------------------------------------------


@dataclass(slots=True)
class Occurrence:
    key: tuple[str, str, str, str]
    first_ts: float
    opened: float  # tick time
    events: list[Event] = field(default_factory=list)
    cameras: set[str] = field(default_factory=set)


class Deduper:
    def __init__(self, *, where: EventFilter, key: KeyMode, window_s: float, wait_s: float,
                 name: str) -> None:
        self.where, self.key, self.window_s, self.wait_s, self.name = (where, key, window_s,
                                                                        wait_s, name)
        self.open: list[Occurrence] = []
        self.seen: dict[str, None] = {}
        self.unkeyed = 0  # events without the key: passed through on their own

    def feed(self, now: float, events: list[Event], node_id: str) -> list[Event]:
        out: list[Event] = []
        for event in sorted(events, key=lambda e: e.ts):
            if not self.where.matches(event) or event.event_id in self.seen:
                continue
            self.seen[event.event_id] = None
            key_value = correlation_key(event, self.key)
            if key_value is None:
                self.unkeyed += 1
            key = (event.category.value, event.observed_action or "", str(key_value),
                   value_text(event.evidence.get("to")) if "to" in event.evidence else "")
            occ = next((o for o in self.open if o.key == key and key_value is not None
                        and abs(event.ts - o.first_ts) <= self.window_s
                        and event.camera_id not in o.cameras), None)
            if occ is None:
                if len(self.open) >= MAX_OPEN:
                    out.append(self._emit(self.open.pop(0), node_id))
                occ = Occurrence(key, event.ts, now)
                self.open.append(occ)
            occ.events.append(event)
            occ.cameras.add(event.camera_id)
        while len(self.seen) > MAX_REMEMBERED:
            del self.seen[next(iter(self.seen))]
        due = [o for o in self.open if now - o.opened >= self.wait_s]
        self.open = [o for o in self.open if now - o.opened < self.wait_s]
        out.extend(self._emit(o, node_id) for o in due)
        return out

    def _emit(self, occ: Occurrence, node_id: str) -> Event:
        first = min(occ.events, key=lambda e: e.ts)
        cameras = sorted(occ.cameras)
        evidence = {**first.evidence,
                    "occurrence_id": short_hash([node_id, first.event_id], 24),
                    "occurrence_sources": [{"event_id": e.event_id, "camera_id": e.camera_id,
                                            "ts": e.ts} for e in occ.events]}
        return Event(first.category, first.ts, cameras[0] if len(cameras) == 1 else FUSED_CAMERA,
                     event_id=short_hash([node_id, first.event_id], 32),
                     verification=first.verification, score=first.score,
                     recipe_id=first.recipe_id, recipe_version=first.recipe_version,
                     cycle_id=first.cycle_id, product_id=first.product_id,
                     observed_action=self.name or first.observed_action,
                     expected_action=first.expected_action, model_version=first.model_version,
                     evidence=evidence, subject=first.subject, track_id=first.track_id,
                     zone_id=first.zone_id)


# --- inspections ----------------------------------------------------------------------------


@dataclass(slots=True)
class Interval:
    value: Value
    start: float
    end: float | None
    cycle_id: str | None
    cameras: tuple[str, ...]
    evidence_ids: tuple[str, ...]


@dataclass(slots=True)
class Inspection:
    inspection_id: str
    trigger: Event
    entity_id: str
    opened: float  # tick time
    deadline: float
    observations: list[Observation] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class InspectionPolicy:
    where: EventFilter
    monitor_id: str
    predicate: str
    expected: str
    resolve: Literal["state", "observation"] = "state"
    deadline_s: float = 10.0
    entity: Literal["fixed", "track", "zone"] = "fixed"
    entity_id: str = "item"
    name: str = "inspection"


class Inspector:
    def __init__(self, policy: InspectionPolicy) -> None:
        self.policy = policy
        self.open: dict[str, Inspection] = {}
        self.resolved: dict[str, None] = {}
        self.history: dict[StateKey, deque[Interval]] = {}
        self.activity: dict[StateKey, deque[float]] = {}  # times evidence arrived per key
        self.late = 0

    def entity_for(self, event: Event) -> str:
        p = self.policy
        if p.entity == "track" and event.track_id:
            return f"{p.entity_id}:{event.subject or 'track'}#{event.track_id}"[:128]
        if p.entity == "zone" and event.zone_id:
            return f"{p.entity_id}:{event.zone_id}"[:128]
        return p.entity_id

    def feed(self, now: float, events: list[Event], states: list[StateUpdate],
             observations: list[Observation], node_id: str) -> list[Event]:
        p = self.policy
        out: list[Event] = []
        for update in states:
            self._remember(update)
        for event in sorted(events, key=lambda e: e.ts):
            if not p.where.matches(event):
                continue
            inspection_id = inspection_id_for(event.event_id)
            if inspection_id in self.open or inspection_id in self.resolved:
                continue
            if len(self.open) >= MAX_OPEN:
                oldest = min(self.open.values(), key=lambda i: i.opened)
                out.append(self._resolve(oldest, now, "missed", None,
                                         "too many open inspections", node_id))
            inspection = Inspection(inspection_id, event, self.entity_for(event), now,
                                    now + p.deadline_s)
            self.open[inspection_id] = inspection
            out.append(self._started(inspection, node_id))
        for obs in observations:
            key = obs.inspection_id or (inspection_id_for(obs.trigger_event_id)
                                        if obs.trigger_event_id else None)
            if key is None:
                continue
            if key in self.open:
                self.open[key].observations.append(obs)
            elif key in self.resolved:
                self.late += 1  # a late answer: never reopens, never attaches elsewhere
        for inspection in sorted(self.open.values(), key=lambda i: i.trigger.ts):
            result = self._evaluate(inspection, now)
            if result is not None:
                outcome, observed, reason = result
                out.append(self._resolve(inspection, now, outcome, observed, reason, node_id))
        return out

    # -- state history -----------------------------------------------------------------------

    def _remember(self, u: StateUpdate) -> None:
        key = (u.monitor_id, u.entity_id, u.predicate)
        activity = self.activity.setdefault(key, deque(maxlen=MAX_HISTORY))
        activity.append(u.ts)
        history = self.history.setdefault(key, deque(maxlen=MAX_HISTORY))
        if u.transition in (Transition.ESTABLISHED, Transition.CHANGED) and u.state is not None:
            start = u.effective_ts if u.effective_ts is not None else u.ts
            if history and history[-1].end is None:
                history[-1].end = start
            history.append(Interval(u.state, start, None, u.cycle_id, u.cameras, u.evidence_ids))
        elif u.transition in (Transition.EXPIRED, Transition.CLEARED, Transition.RESET) \
                and history and history[-1].end is None:
            history[-1].end = u.last_supported_ts if u.last_supported_ts is not None else u.ts
        while len(self.history) > MAX_OPEN * 4:
            oldest = next(iter(self.history))
            del self.history[oldest]
            self.activity.pop(oldest, None)

    def _state_at(self, key: StateKey, ts: float, cycle_id: str | None) -> Interval | None:
        for interval in reversed(self.history.get(key, ())):
            if interval.start <= ts and (interval.end is None or interval.end >= ts):
                if cycle_id and interval.cycle_id and interval.cycle_id != cycle_id:
                    return None  # another cycle's state never decides this one
                return interval
        return None

    # -- evaluation ------------------------------------------------------------------------

    def _evaluate(self, i: Inspection, now: float) -> tuple[str, Value, str] | None:
        p = self.policy
        if p.resolve == "state":
            key = (p.monitor_id, i.entity_id, p.predicate)
            interval = self._state_at(key, i.trigger.ts, i.trigger.cycle_id)
            if interval is not None:
                passed = value_text(interval.value).lower() == p.expected.lower()
                return ("passed" if passed else "failed", interval.value,
                        f"confirmed state at the trigger: {value_text(interval.value)}")
            if now < i.deadline:
                return None
            since = i.trigger.ts - p.deadline_s
            came = any(since <= t <= now for t in self.activity.get(key, ()))
            if came:
                return "unknown", None, "evidence came in but no state was confirmed in time"
            return "missed", None, "no evidence about the item before the deadline"
        valid = sorted((o for o in i.observations if o.valid), key=lambda o: o.t_end)
        if valid:
            value = valid[0].value
            passed = value_text(value).lower() == p.expected.lower()
            return ("passed" if passed else "failed", value,
                    f"answer: {value_text(value)}")
        if now < i.deadline:
            return None
        if i.observations:
            reasons = sorted({o.validity.value for o in i.observations})
            return "unknown", None, f"only unusable answers ({', '.join(reasons)})"
        return "missed", None, "no answer before the deadline"

    # -- events ----------------------------------------------------------------------------

    def _base(self, i: Inspection) -> dict[str, Any]:
        p = self.policy
        return {"inspection_id": i.inspection_id, "trigger_event_id": i.trigger.event_id,
                "monitor_id": p.monitor_id, "entity_id": i.entity_id, "predicate": p.predicate,
                "expected": p.expected, "deadline_ts": i.deadline, "resolve": p.resolve}

    def _started(self, i: Inspection, node_id: str) -> Event:
        t = i.trigger
        return Event(EventCategory.INSPECTION_STARTED, t.ts, t.camera_id,
                     event_id=short_hash([node_id, i.inspection_id, "started"], 32),
                     cycle_id=t.cycle_id, observed_action=self.policy.name,
                     evidence=self._base(i), subject=t.subject, track_id=t.track_id,
                     zone_id=t.zone_id)

    def _resolve(self, i: Inspection, now: float, outcome: str, observed: Value, reason: str,
                 node_id: str) -> Event:
        self.open.pop(i.inspection_id, None)
        self.resolved[i.inspection_id] = None
        while len(self.resolved) > MAX_REMEMBERED:
            del self.resolved[next(iter(self.resolved))]
        verification = {"passed": VerificationStatus.VERIFIED,
                        "failed": VerificationStatus.DEVIATION,
                        "unknown": VerificationStatus.UNKNOWN,
                        "missed": VerificationStatus.MISSED}[outcome]
        evidence = {**self._base(i), "outcome": outcome, "observed": observed,
                    "reason": reason, "resolved_ts": now,
                    "observation_ids": [o.observation_id for o in i.observations][:20],
                    "evidence_ids": [e for o in i.observations for e in o.evidence_ids][:20],
                    "synthetic": any(o.synthetic for o in i.observations)}
        if self.policy.resolve == "state":
            key = (self.policy.monitor_id, i.entity_id, self.policy.predicate)
            interval = self._state_at(key, i.trigger.ts, i.trigger.cycle_id)
            if interval is not None:
                evidence.update({"state_since": interval.start,
                                 "cameras": list(interval.cameras),
                                 "evidence_ids": list(interval.evidence_ids)[:20]})
        t = i.trigger
        return Event(EventCategory.INSPECTION_RESOLVED, t.ts, t.camera_id,
                     event_id=short_hash([node_id, i.inspection_id, "resolved"], 32),
                     verification=verification, cycle_id=t.cycle_id,
                     observed_action=self.policy.name, evidence=evidence, subject=t.subject,
                     track_id=t.track_id, zone_id=t.zone_id)
