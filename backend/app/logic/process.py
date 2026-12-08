"""Process engine (F5): follow a recipe of ordered steps through cycles, from step events.

Pure code, no models: it reads ``action_started`` and ``action_completed`` events
(the step id is ``observed_action``) and says what happened to each product cycle.

- A cycle starts at the first recipe step, or at any recipe step when no cycle is open
  (required steps before it are then reported missing).
- Steps must start in recipe order. Skipping a required step reports it as
  ``possible_missing_step`` when a later step starts. Optional steps may be skipped.
- A step started more times in a row than its ``max_repeats`` is ``rework_detected``.
- A step out of order (an earlier step again, other than the first) or a step not in
  the recipe is ``unexpected_action``; the cycle keeps its place.
- A cycle ends with ``product_completed`` when the last recipe step completes, when the
  first step starts again (the next product), or after ``timeout_s`` without a step if
  every required step was done. Required steps still open at the end are reported
  missing. A timeout with required steps open is ``process_interrupted`` instead.
- ``product_completed`` is ``verified`` when the cycle had no deviation, else ``deviation``.
- Each camera has its own cycle by default: steps seen by two cameras never make one
  product. ``cycle_key`` can key cycles by entity (the event's track id or entity), track,
  zone or subject instead, e.g. one cycle per item seen by two cameras. Events without the
  key share one cycle.
- With ``visibility_gaps`` on, a camera disconnect, a state turning unknown, too little
  evidence or footage left unanalysed (``coverage_gap``) for the key opens a visibility
  gap; a step skipped during a gap is reported as
  ``possible_missing_step`` with verification ``insufficient_evidence`` (unverified, not
  proof it was skipped), and a product whose only problems are unverified is ``unknown``.
- With ``restart_unverified`` on, the first cycle after a (re)start that begins mid-recipe
  reports the earlier steps as unverified: work open before the restart is not known.

Raw step predictions stay as they are; these are extra events next to them.
"""

import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from app.platform.types import Event, EventCategory, VerificationStatus

STEP_STARTED = EventCategory.ACTION_STARTED
STEP_COMPLETED = EventCategory.ACTION_COMPLETED
DEVIATIONS = frozenset({EventCategory.POSSIBLE_MISSING_STEP, EventCategory.UNEXPECTED_ACTION,
                        EventCategory.REWORK_DETECTED, EventCategory.PROCESS_INTERRUPTED})


@dataclass(frozen=True, slots=True)
class RecipeStep:
    id: str
    optional: bool = False
    max_repeats: int = 1


@dataclass(slots=True)
class Cycle:
    id: str
    started_ts: float
    camera_id: str
    unverified: list[str] = field(default_factory=list)  # steps not seen during a gap
    position: int = -1  # index of the furthest recipe step reached
    last_ts: float = 0.0  # time of the last step event in this cycle
    runs: list[int] = field(default_factory=list)  # starts per step
    repeat: int = 0  # starts of the current step in a row
    last_started: str | None = None  # the step (or unknown action) started last
    sequence: list[str] = field(default_factory=list)
    deviations: list[str] = field(default_factory=list)


GAP_CATEGORIES = frozenset({EventCategory.CAMERA_DISCONNECTED, EventCategory.STATE_UNKNOWN,
                            EventCategory.INSUFFICIENT_EVIDENCE, EventCategory.COVERAGE_GAP})
CycleKey = Literal["camera", "entity", "track", "zone", "subject"]


def cycle_key_of(event: Event, mode: str) -> str:
    if mode == "camera":
        return event.camera_id
    if mode == "entity":
        value = event.track_id or event.evidence.get("entity_id")
    elif mode == "track":
        value = f"{event.subject}#{event.track_id}" if event.track_id else None
    elif mode == "zone":
        value = event.zone_id
    else:
        value = event.subject
    return str(value) if value else ""


class CycleManager:
    def __init__(self, steps: list[RecipeStep], *, recipe_id: str, timeout_s: float,
                 cycle_key: str = "camera", visibility_gaps: bool = False,
                 restart_unverified: bool = False) -> None:
        if not steps:
            raise ValueError("a recipe needs at least one step")
        if len({s.id for s in steps}) != len(steps):
            raise ValueError("recipe step ids must be unique")
        self.steps = steps
        self.index = {s.id: i for i, s in enumerate(steps)}
        self.recipe_id = recipe_id
        self.timeout_s = timeout_s
        self.cycle_key = cycle_key
        self.visibility_gaps = visibility_gaps
        self.fresh = restart_unverified  # no cycle opened since the (re)start yet
        self.gaps: dict[str, float] = {}  # key -> since when visibility was lost
        self.cycles: dict[str, Cycle] = {}  # open cycle per key (camera by default)
        self.cycle: Cycle | None = None  # the open cycle of the key being handled
        self._key = ""
        self._out: list[Event] = []
        self.completed = 0  # products completed since start
        self.verified = 0  # ... of them without a deviation
        self.last_deviation: Event | None = None

    # -- public ----------------------------------------------------------------

    def feed(self, now: float, events: list[Event]) -> list[Event]:
        """Events for this tick: step events in, process events out (oldest first)."""
        self._out = []
        for event in sorted(events, key=lambda e: e.ts):
            key = cycle_key_of(event, self.cycle_key)
            if self.visibility_gaps and event.category in GAP_CATEGORIES:
                self.gaps.setdefault(key, event.ts)
                while len(self.gaps) > 1024:
                    del self.gaps[next(iter(self.gaps))]
                continue
            if event.category not in (STEP_STARTED, STEP_COMPLETED) or not event.observed_action:
                continue
            self._expire_all(event.ts)
            self._use(key)
            if event.category is STEP_STARTED:
                self._started(event)
            else:
                self._completed(event)
            self._keep(key)
            self.gaps.pop(key, None)  # a step was seen: visibility is back
        self._expire_all(now)
        return self._out

    def snapshot(self) -> dict[str, Any]:
        """Where each camera's cycle stands, the last deviation and the products done: what
        the Live page shows."""
        def next_after(position: int) -> str | None:
            return next((s.id for s in self.steps[position + 1:] if not s.optional), None)

        last = self.last_deviation
        return {
            "recipe": self.recipe_id,
            "steps": [{"id": s.id, "optional": s.optional} for s in self.steps],
            "cycles": [{"camera_id": c.camera_id, "key": camera_id, "cycle_id": c.id,
                        "started_ts": c.started_ts,
                        "last_ts": c.last_ts, "current": c.last_started,
                        "done": [s.id for k, s in enumerate(self.steps) if c.runs[k]],
                        "missing": [d.removeprefix("missing ") for d in c.deviations
                                    if d.startswith("missing ")],
                        "next": next_after(c.position)}
                       for camera_id, c in sorted(self.cycles.items())],
            "next": next_after(-1),  # with no cycle open
            "last_deviation": None if last is None else {
                "category": last.category.value, "ts": last.ts, "camera_id": last.camera_id,
                "expected": last.expected_action, "observed": last.observed_action},
            "completed": self.completed, "verified": self.verified,
        }

    def _use(self, camera_id: str) -> None:
        self._key = camera_id
        self.cycle = self.cycles.get(camera_id)

    def _keep(self, camera_id: str) -> None:
        if self.cycle is None:
            self.cycles.pop(camera_id, None)
        else:
            self.cycles[camera_id] = self.cycle
        self.cycle = None

    def _expire_all(self, now: float) -> None:
        for camera_id in sorted(self.cycles):
            self._use(camera_id)
            self._expire(now)
            self._keep(camera_id)

    # -- steps -----------------------------------------------------------------

    def _started(self, event: Event) -> None:
        step = str(event.observed_action)
        j = self.index.get(step)
        cycle = self.cycle
        if j is None:
            self._emit(EventCategory.UNEXPECTED_ACTION, event, observed=step,
                       expected=self._next_required(), evidence={"reason": "not in recipe"})
            if cycle is not None:
                cycle.deviations.append(f"unexpected {step}")
                cycle.last_ts, cycle.last_started = event.ts, step
            return
        if cycle is not None and j == 0 and cycle.position > 0:
            self._close(event.ts, event.camera_id, reason="next cycle")
            cycle = None
        if cycle is None:
            after_restart, self.fresh = self.fresh, False
            cycle = self._open(event)
            for k in range(j):
                self._missing(k, event, reason="cycle started later in the recipe",
                              unverified="started after a restart: earlier work unknown"
                              if after_restart else None)
            self._enter(cycle, j, step)
            return
        cycle.last_ts = event.ts
        again = cycle.last_started == step
        cycle.last_started = step
        if j == cycle.position:
            cycle.repeat = cycle.repeat + 1 if again else 1
            cycle.runs[j] += 1
            cycle.sequence.append(step)
            if cycle.repeat > self.steps[j].max_repeats:
                cycle.deviations.append(f"repeated {step}")
                self._emit(EventCategory.REWORK_DETECTED, event, observed=step, expected=None,
                           evidence={"repeats": cycle.repeat,
                                     "max_repeats": self.steps[j].max_repeats})
        elif j > cycle.position:
            for k in range(cycle.position + 1, j):
                self._missing(k, event, reason=f"skipped before {step}")
            self._enter(cycle, j, step)
        else:
            cycle.runs[j] += 1
            cycle.sequence.append(step)
            cycle.deviations.append(f"out of order {step}")
            self._emit(EventCategory.UNEXPECTED_ACTION, event, observed=step,
                       expected=self._next_required(), evidence={"reason": "out of order"})

    def _completed(self, event: Event) -> None:
        cycle = self.cycle
        step = str(event.observed_action)
        if cycle is None or step not in self.index:
            return
        cycle.last_ts = event.ts  # a step still going: the cycle is active
        if self.index[step] == len(self.steps) - 1 and cycle.position == len(self.steps) - 1:
            self._close(event.ts, event.camera_id, reason="last step done")

    # -- cycles ----------------------------------------------------------------

    def _open(self, event: Event) -> Cycle:
        # Cycle ids fit the 64-character column: recipe name (cut to 40) + 12 hex.
        cycle = Cycle(id=f"{self.recipe_id[:40]}-{uuid.uuid4().hex[:12]}", started_ts=event.ts,
                      camera_id=event.camera_id, last_ts=event.ts, runs=[0] * len(self.steps))
        self.cycle = cycle
        self._emit(EventCategory.CYCLE_STARTED, event, observed=event.observed_action,
                   expected=None, evidence={})
        return cycle

    def _enter(self, cycle: Cycle, j: int, step: str) -> None:
        cycle.position, cycle.repeat, cycle.last_started = j, 1, step
        cycle.runs[j] += 1
        cycle.sequence.append(step)

    def _missing(self, k: int, at: Event | None, *, reason: str, ts: float | None = None,
                 camera_id: str | None = None, unverified: str | None = None) -> None:
        cycle = self.cycle
        if cycle is None or self.steps[k].optional or cycle.runs[k]:
            return
        if unverified is None and self._key in self.gaps:
            unverified = "not visible: the step may have happened unseen"
        if unverified is not None:
            cycle.unverified.append(self.steps[k].id)
            self._emit(EventCategory.POSSIBLE_MISSING_STEP, at, observed=None,
                       expected=self.steps[k].id,
                       evidence={"reason": reason, "unverified": unverified}, ts=ts,
                       camera_id=camera_id, verification=VerificationStatus.INSUFFICIENT_EVIDENCE)
            return
        cycle.deviations.append(f"missing {self.steps[k].id}")
        self._emit(EventCategory.POSSIBLE_MISSING_STEP, at, observed=None,
                   expected=self.steps[k].id, evidence={"reason": reason}, ts=ts,
                   camera_id=camera_id)

    def _close(self, ts: float, camera_id: str, *, reason: str) -> None:
        cycle = self.cycle
        assert cycle is not None
        for k in range(cycle.position + 1, len(self.steps)):
            self._missing(k, None, reason="cycle ended", ts=ts, camera_id=camera_id)
        self._emit(EventCategory.PRODUCT_COMPLETED, None, observed=None, expected=None,
                   ts=ts, camera_id=camera_id,
                   verification=VerificationStatus.DEVIATION if cycle.deviations
                   else VerificationStatus.UNKNOWN if cycle.unverified
                   else VerificationStatus.VERIFIED,
                   evidence=self._summary(cycle, ts, reason))
        self.cycle = None

    def _expire(self, now: float) -> None:
        cycle = self.cycle
        if cycle is None or now - cycle.last_ts <= self.timeout_s:
            return
        at = cycle.last_ts + self.timeout_s
        open_required = [s.id for k, s in enumerate(self.steps)
                         if not s.optional and not cycle.runs[k]]
        if not open_required:
            self._close(at, cycle.camera_id, reason="timeout")
            return
        self._emit(EventCategory.PROCESS_INTERRUPTED, None, observed=None,
                   expected=open_required[0], ts=at, camera_id=cycle.camera_id,
                   verification=VerificationStatus.DEVIATION,
                   evidence={**self._summary(cycle, at, "timeout"), "open": open_required})
        self.cycle = None

    def _summary(self, cycle: Cycle, ts: float, reason: str) -> dict[str, Any]:
        out = {"seconds": round(ts - cycle.started_ts, 3), "steps": list(cycle.sequence),
               "deviations": list(cycle.deviations), "ended_by": reason}
        if cycle.unverified:
            out["unverified"] = list(cycle.unverified)
        return out

    def _next_required(self) -> str | None:
        start = self.cycle.position + 1 if self.cycle is not None else 0
        return next((s.id for s in self.steps[start:] if not s.optional), None)

    def _emit(self, category: EventCategory, at: Event | None, *, observed: str | None,
              expected: str | None, evidence: dict[str, Any], ts: float | None = None,
              camera_id: str | None = None,
              verification: VerificationStatus | None = None) -> None:
        if verification is None:
            verification = (VerificationStatus.NOT_APPLICABLE
                            if category is EventCategory.CYCLE_STARTED
                            else VerificationStatus.DEVIATION)
        event = Event(
            category, at.ts if at is not None else float(ts or 0.0),
            at.camera_id if at is not None else (camera_id or ""),
            verification=verification, recipe_id=self.recipe_id,
            cycle_id=self.cycle.id if self.cycle is not None else None,
            observed_action=observed, expected_action=expected, evidence=evidence)
        self._out.append(event)
        if category in DEVIATIONS and (self.last_deviation is None
                                       or event.ts >= self.last_deviation.ts):
            self.last_deviation = event
        if category is EventCategory.PRODUCT_COMPLETED:
            self.completed += 1
            self.verified += verification is VerificationStatus.VERIFIED
