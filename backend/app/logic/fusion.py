"""Fuse observations of one entity from several cameras (pure code, no models).

Observations are grouped per monitor + entity + predicate by **observation time**: one
joins an open group when its interval lies within ``align_s`` of the group's interval.
Answer arrival time never groups anything. A group is decided when every required camera
has a valid answer, or when it has waited ``max_wait_s`` (tick time since it opened).

Policies (each camera's result is its newest valid answer in the group, else unusable or
missing):

- ``all_required_agree``: every required camera valid and equal -> agree; two valid
  cameras disagree -> conflict; anything else -> insufficient.
- ``any_valid_positive``: any valid ``positive`` answer -> positive (resolved when another
  camera said otherwise). A negative needs **negative coverage**: ``negative_needs`` =
  ``all`` (every required camera valid and negative, default) or ``one`` (at least one valid
  negative and no positive). Otherwise insufficient: a camera that could not see is never
  evidence of absence.
- ``preferred_source``: the first camera in ``preferred`` with a valid answer decides; the
  others become supporting or contradicting (resolved when any contradicts).

A recheck (``recheck_max`` > 0) gives a conflict or insufficient group up to that many
extra waits of ``recheck_s`` for newer answers (accepted up to ``recheck_s`` past the group's
interval); then the outcome stands. Every group ends within ``max_wait_s + recheck_max *
recheck_s`` of tick time.

The same frames analysed twice (equal evidence ids) count once. An observation older than
a decided group of its entity, or older than ``stale_s`` when it arrives, is stale: it is
kept in the next fused record's sources and changes nothing ("older than a decided group"
means its interval overlaps that group's interval widened by half of ``align_s``). A fused
record has camera ``@fused``, keeps every source with its role, and never claims one
camera; conflict and insufficient records are not valid (conflict: invalid,
insufficient: unobservable), so downstream state never treats them as a value.

Bounds: ``MAX_GROUPS`` open groups, ``MAX_MEMBERS`` observations per group,
``MAX_STALE`` stale observations kept per entity, ``MAX_DECIDED`` decided intervals per
entity.
"""

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Literal

from app.platform.observations import (
    FUSED_CAMERA,
    MAX_TEXT,
    FusionOutcome,
    Observation,
    Provenance,
    SourceRef,
    SourceRole,
    Validity,
    Value,
    short_hash,
    value_text,
)

MAX_GROUPS = 64
MAX_MEMBERS = 8
MAX_STALE = 8
MAX_DECIDED = 8

Policy = Literal["all_required_agree", "any_valid_positive", "preferred_source"]
Key = tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class FusionPolicy:
    policy: Policy = "all_required_agree"
    cameras: tuple[str, ...] = ("cam0", "cam1")
    preferred: tuple[str, ...] = ()
    align_s: float = 1.0
    max_wait_s: float = 3.0
    stale_s: float = 30.0
    positive: str = "true"
    negative_needs: Literal["all", "one"] = "all"
    recheck_max: int = 0
    recheck_s: float = 2.0
    version: str = ""

    def __post_init__(self) -> None:
        if not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("list each required camera once")
        if FUSED_CAMERA in self.cameras:
            raise ValueError(f"{FUSED_CAMERA} is not a camera")
        if any(c not in self.cameras for c in self.preferred):
            raise ValueError("preferred cameras must be among the required cameras")
        if min(self.align_s, self.max_wait_s, self.stale_s, self.recheck_s) < 0 \
                or self.recheck_max < 0:
            raise ValueError("times and rechecks must be 0 or more")

    @property
    def order(self) -> tuple[str, ...]:
        return self.preferred + tuple(c for c in self.cameras if c not in self.preferred)


@dataclass(slots=True)
class Group:
    key: Key
    t_start: float
    t_end: float
    opened: float  # tick time
    deadline: float
    members: list[Observation] = field(default_factory=list)
    evidence: set[str] = field(default_factory=set)
    rechecks: int = 0
    extra_s: float = 0.0  # how far past t_end a recheck accepts answers

    def accepts(self, obs: Observation, align_s: float) -> bool:
        return (obs.t_start <= self.t_end + align_s + self.extra_s
                and obs.t_end >= self.t_start - align_s)


@dataclass(frozen=True, slots=True)
class Decision:
    fused: Observation
    outcome: FusionOutcome


@dataclass(slots=True)
class EntityMemory:
    decided: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=MAX_DECIDED))
    stale: deque[Observation] = field(default_factory=lambda: deque(maxlen=MAX_STALE))


class Fuser:
    def __init__(self, policy: FusionPolicy, node_id: str = "") -> None:
        self.policy = policy
        self.node_id = node_id
        self.groups: list[Group] = []  # oldest first
        self.memory: dict[Key, EntityMemory] = {}
        self.ignored = 0  # observations from cameras not in the list, or fused ones
        self.duplicates = 0
        self.overflow = 0

    def feed(self, now: float, observations: list[Observation]) -> list[Decision]:
        p = self.policy
        out: list[Decision] = []
        for obs in sorted(observations, key=lambda o: (o.t_end, o.camera_id)):
            if obs.fused or obs.camera_id not in p.cameras:
                self.ignored += 1
                continue
            key = (obs.monitor_id, obs.entity_id, obs.predicate)
            memory = self._memory(key)
            half = p.align_s / 2
            if obs.t_end < now - p.stale_s or any(
                    obs.t_start <= end + half and obs.t_end >= start - half
                    for start, end in memory.decided):
                memory.stale.append(obs)
                continue
            group = next((g for g in self.groups if g.key == key and g.accepts(obs, p.align_s)),
                         None)
            if group is None:
                if len(self.groups) >= MAX_GROUPS:  # decide the oldest now, with what it has
                    self.overflow += 1
                    forced = self._decide(self.groups.pop(0), now, force=True)
                    if forced is not None:
                        out.append(forced)
                group = Group(key, obs.t_start, obs.t_end, now, now + p.max_wait_s)
                self.groups.append(group)
            if obs.evidence_ids and set(obs.evidence_ids) <= group.evidence:
                self.duplicates += 1  # the same frames again: not another camera's view
                continue
            if len(group.members) >= MAX_MEMBERS:
                self.overflow += 1
                continue
            group.members.append(obs)
            group.evidence.update(obs.evidence_ids)
            group.t_start, group.t_end = min(group.t_start, obs.t_start), max(group.t_end,
                                                                               obs.t_end)
        still: list[Group] = []
        for group in self.groups:
            complete = all(self._result(group, c)[0] is SourceRole.SUPPORTING
                           for c in p.cameras)
            if group.rechecks and now < group.deadline:
                # rechecking: decide early only once the outcome is definite
                if self._outcome(group)[1] in (FusionOutcome.AGREE, FusionOutcome.RESOLVED):
                    decision = self._decide(group, now, force=True)
                    if decision is not None:
                        out.append(decision)
                        continue
                still.append(group)
            elif complete or now >= group.deadline:
                decision = self._decide(group, now, force=False)
                if decision is None:
                    still.append(group)  # rechecking
                else:
                    out.append(decision)
            else:
                still.append(group)
        self.groups = still
        return out

    def flush(self, now: float) -> list[Decision]:
        """Decide every open group now (engine stopping)."""
        out = [d for g in self.groups if (d := self._decide(g, now, force=True)) is not None]
        self.groups = []
        return out

    # -- internals -------------------------------------------------------------------------

    def _memory(self, key: Key) -> EntityMemory:
        memory = self.memory.pop(key, None) or EntityMemory()
        self.memory[key] = memory
        while len(self.memory) > MAX_GROUPS * 4:
            del self.memory[next(iter(self.memory))]
        return memory

    def _result(self, group: Group, camera: str) -> tuple[SourceRole, Observation | None]:
        """SUPPORTING here means 'valid' (the role is settled against the outcome later)."""
        mine = [o for o in group.members if o.camera_id == camera]
        valid = [o for o in mine if o.valid]
        if valid:
            return SourceRole.SUPPORTING, max(valid, key=lambda o: o.t_end)
        if mine:
            return SourceRole.UNUSABLE, max(mine, key=lambda o: o.t_end)
        return SourceRole.MISSING, None

    def _outcome(self, group: Group) -> tuple[Value, FusionOutcome,
                                               dict[str, tuple[SourceRole, Observation | None]]]:
        p = self.policy
        results = {c: self._result(group, c) for c in p.cameras}
        valid = {c: o.value for c, (role, o) in results.items()
                 if role is SourceRole.SUPPORTING and o is not None}
        value: Value = None
        if p.policy == "all_required_agree":
            if len(set(map(value_text, valid.values()))) > 1:
                outcome = FusionOutcome.CONFLICT
            elif len(valid) == len(p.cameras):
                outcome, value = FusionOutcome.AGREE, next(iter(valid.values()))
            else:
                outcome = FusionOutcome.INSUFFICIENT
        elif p.policy == "any_valid_positive":
            positives = [v for v in valid.values() if value_text(v).lower() == p.positive.lower()]
            negatives = [v for v in valid.values() if value_text(v).lower() != p.positive.lower()]
            if positives:
                value = positives[0]
                outcome = FusionOutcome.RESOLVED if negatives else FusionOutcome.AGREE
            elif negatives and (len(negatives) == len(p.cameras) if p.negative_needs == "all"
                                else True):
                values = {value_text(v) for v in negatives}
                if len(values) == 1:
                    outcome, value = FusionOutcome.AGREE, negatives[0]
                else:
                    outcome = FusionOutcome.CONFLICT
            else:
                outcome = FusionOutcome.INSUFFICIENT
        else:
            chooser = next((c for c in p.order if c in valid), None)
            if chooser is None:
                outcome = FusionOutcome.INSUFFICIENT
            else:
                value = valid[chooser]
                others = {value_text(v) for c, v in valid.items() if c != chooser}
                outcome = (FusionOutcome.RESOLVED if others - {value_text(value)}
                           else FusionOutcome.AGREE)
        return value, outcome, results

    def _decide(self, group: Group, now: float, *, force: bool) -> Decision | None:
        p = self.policy
        value, outcome, results = self._outcome(group)
        if (outcome in (FusionOutcome.CONFLICT, FusionOutcome.INSUFFICIENT) and not force
                and group.rechecks < p.recheck_max):
            group.rechecks += 1
            group.deadline = now + p.recheck_s
            group.extra_s += p.recheck_s
            return None  # the caller keeps the group open
        memory = self._memory(group.key)
        memory.decided.append((group.t_start, group.t_end))
        stale = list(memory.stale)
        memory.stale.clear()
        return Decision(self._fused(group, results, value, outcome, stale, now), outcome)

    def _fused(self, group: Group, results: dict[str, tuple[SourceRole, Observation | None]],
               value: Value, outcome: FusionOutcome, stale: list[Observation],
               now: float) -> Observation:
        p = self.policy
        sources: list[SourceRef] = []
        for camera, (role, obs) in results.items():
            mine = [o for o in group.members if o.camera_id == camera]
            if role is SourceRole.SUPPORTING and obs is not None and value is not None:
                role = (SourceRole.SUPPORTING if value_text(obs.value) == value_text(value)
                        else SourceRole.CONTRADICTING)
            elif role is SourceRole.SUPPORTING and obs is not None:  # no fused value
                role = SourceRole.CONTRADICTING if outcome is FusionOutcome.CONFLICT \
                    else SourceRole.SUPPORTING
            sources.append(SourceRef(camera, role, tuple(o.observation_id for o in mine),
                                     tuple(e for o in mine for e in o.evidence_ids),
                                     obs.value if obs is not None and obs.valid else None))
        for obs in stale:
            sources.append(SourceRef(obs.camera_id, SourceRole.STALE, (obs.observation_id,),
                                     obs.evidence_ids, obs.value))
        members = group.members
        first = members[0] if members else None
        if outcome in (FusionOutcome.AGREE, FusionOutcome.RESOLVED):
            validity, reason = Validity.VALID, ""
        elif outcome is FusionOutcome.CONFLICT:
            validity, reason = Validity.INVALID, "cameras disagree"
        else:
            missing = [c for c, (role, _) in results.items() if role is not SourceRole.SUPPORTING]
            validity, reason = Validity.UNOBSERVABLE, f"no valid answer from {', '.join(missing)}"
        used = [o for o in members if o.valid] or members
        evidence = tuple(dict.fromkeys(e for o in members for e in o.evidence_ids))
        frames = tuple(f for o in members for f in o.frames)
        provenance = replace(first.provenance if first else Provenance(), node_id=self.node_id,
                             policy_version=p.version)
        assert first is not None  # a group always has a member
        return Observation(
            observation_id=short_hash([o.observation_id for o in members], 32),
            request_id=short_hash([o.request_id for o in members], 32),
            monitor_id=first.monitor_id, station_id=first.station_id,
            entity_id=first.entity_id, camera_id=FUSED_CAMERA, source_session="",
            predicate=first.predicate, value=value, value_type=first.value_type,
            validity=validity, t_start=min(o.t_start for o in used),
            t_end=max(o.t_end for o in used), completed_ts=max(o.completed_ts for o in members),
            clock=first.clock, uncertainty_s=max(o.uncertainty_s for o in members),
            reason=reason[:MAX_TEXT],
            cycle_id=next((o.cycle_id for o in members if o.cycle_id), None),
            inspection_id=next((o.inspection_id for o in members if o.inspection_id), None),
            trigger_event_id=next((o.trigger_event_id for o in members if o.trigger_event_id),
                                  None),
            evidence_ids=evidence, frames=frames, sources=tuple(sources), outcome=outcome,
            provenance=provenance, synthetic=any(o.synthetic for o in members))
