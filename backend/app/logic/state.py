"""Confirm a state over time from observations (pure code, no models).

One tracker per monitor + entity + predicate. Rules:

- A value is confirmed when ``n`` of the last ``m`` valid observations agree and the
  agreeing ones span at least ``min_hold_s``. Leaving a confirmed value for another one
  needs ``change_n`` of the last ``change_m`` (stricter by default is allowed).
- Only distinct evidence counts: an observation whose evidence ids were all seen already
  (the same frames analysed again, or the same frames from a fused record) is ignored.
- Invalid, unobservable and failed observations never vote: unknown is not false. With a
  clearing rule (``clear_n`` of the last ``clear_m`` observations unusable) the confirmed
  state goes back to unknown.
- Two valid observations further apart than ``max_gap_s`` reset the progress: support on
  either side of a gap does not add up.
- Without supporting evidence for ``expire_s`` (tick time against the end of the newest
  supporting observation) the state expires to unknown.
- A new source session of a camera (reconnect, restart) resets the tracker to unknown.
- The first confirmed state after unknown is ``established``, not a change, unless the
  previous known value differs and it was unknown for at most ``bridge_s`` (default 0:
  never). So startup and reconnects never produce actions.
- Observations arrive out of order: each is placed by its interval; one older than the
  ``m`` newest is counted as late and ignored.

Every queue here is bounded: ``m`` (or ``change_m``, ``clear_m``) observations per
tracker, ``MAX_SEEN_EVIDENCE`` evidence ids, ``MAX_TRACKERS`` trackers (least recently
updated go first), ``MAX_DECISIONS`` explanations.
"""

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

from app.platform.observations import (
    FUSED_CAMERA,
    Observation,
    Provenance,
    StateUpdate,
    Transition,
    Value,
)

MAX_TRACKERS = 256
MAX_SEEN_EVIDENCE = 512  # evidence ids remembered per tracker for the distinct rule
MAX_DECISIONS = 10  # recent explanations per tracker, for the Live view
MAX_IDS = 20  # observation / evidence ids carried on an update

Key = tuple[str, str, str]  # monitor, entity, predicate


@dataclass(frozen=True, slots=True)
class Policy:
    n: int = 2
    m: int = 3
    change_n: int = 2
    change_m: int = 3
    min_hold_s: float = 0.0
    max_gap_s: float = 10.0
    expire_s: float = 30.0
    clear_n: int = 0  # 0: no clearing rule
    clear_m: int = 3
    bridge_s: float = 0.0
    version: str = ""

    def __post_init__(self) -> None:
        if not (1 <= self.n <= self.m and 1 <= self.change_n <= self.change_m):
            raise ValueError("need 1 <= n <= m and 1 <= change_n <= change_m")
        if self.clear_n < 0 or (self.clear_n and self.clear_n > self.clear_m):
            raise ValueError("need 0 <= clear_n <= clear_m")
        if min(self.min_hold_s, self.max_gap_s, self.expire_s, self.bridge_s) < 0:
            raise ValueError("times must be 0 or more")


@dataclass(frozen=True, slots=True)
class Vote:
    t_start: float
    t_end: float
    value: Value
    observation_id: str
    evidence_ids: tuple[str, ...]
    camera_id: str
    synthetic: bool


@dataclass(slots=True)
class Tracker:
    monitor_id: str
    station_id: str
    entity_id: str
    predicate: str
    state: Value = None
    effective_ts: float | None = None
    confirmed_ts: float | None = None
    last_supported_ts: float | None = None
    last_known: Value = None  # value before the state went unknown
    unknown_since: float | None = None
    votes: deque[Vote] = field(default_factory=deque)  # valid, by interval end, newest last
    recent: deque[bool] = field(default_factory=deque)  # usable? per observation, newest last
    seen: dict[str, None] = field(default_factory=dict)  # evidence ids, oldest first
    sessions: dict[str, str] = field(default_factory=dict)  # camera -> last source session
    supporting: deque[str] = field(default_factory=lambda: deque(maxlen=MAX_IDS))
    decisions: deque[str] = field(default_factory=lambda: deque(maxlen=MAX_DECISIONS))
    cycle_id: str | None = None
    provenance: Provenance = Provenance()
    synthetic: bool = False


class StateMachine:
    def __init__(self, policy: Policy) -> None:
        self.policy = policy
        self.trackers: dict[Key, Tracker] = {}  # least recently updated first

    # -- public ----------------------------------------------------------------------------

    def feed(self, now: float, observations: list[Observation]) -> list[StateUpdate]:
        """Updates for trackers that changed or got evidence this tick (oldest first), plus
        any expiry. ``now`` is the tick time on the observations' clock."""
        touched: dict[Key, list[str]] = {}
        transitions: dict[Key, list[StateUpdate]] = {}
        for obs in sorted(observations, key=lambda o: (o.t_end, o.t_start)):
            key = (obs.monitor_id, obs.entity_id, obs.predicate)
            tracker = self._tracker(key, obs)
            notes = touched.setdefault(key, [])
            reset = self._session_change(tracker, obs)
            if reset:
                transitions.setdefault(key, []).extend(self._to_unknown(
                    tracker, now, Transition.RESET, reset))
                notes.append(reset)
            notes.append(self._add(tracker, obs))
        out: list[StateUpdate] = []
        for key, tracker in list(self.trackers.items()):
            ups = transitions.get(key, [])
            ups.extend(self._decide(tracker, now))
            if ups or key in touched:
                reason = "; ".join(n for n in touched.get(key, []) if n)
                out.extend(ups or [self._update(tracker, now, Transition.NONE, None, reason)])
        return out

    def view(self) -> list[dict[str, Any]]:
        """What the Live page shows: state, candidate and why, per tracker."""
        rows = []
        for t in self.trackers.values():
            candidate, count, needed, _ = self._candidate(t)
            pending = candidate is not None and candidate != t.state  # gathering support
            rows.append({"monitor_id": t.monitor_id, "entity_id": t.entity_id,
                         "predicate": t.predicate, "state": t.state,
                         "known": t.state is not None,
                         "candidate": candidate if pending else None,
                         "progress": count if pending else 0, "needed": needed if pending else 0,
                         "confirmed_ts": t.confirmed_ts,
                         "last_supported_ts": t.last_supported_ts,
                         "expires_ts": self._expires(t), "decisions": list(t.decisions),
                         "synthetic": t.synthetic})
        return rows

    # -- steps -----------------------------------------------------------------------------

    def _tracker(self, key: Key, obs: Observation) -> Tracker:
        tracker = self.trackers.pop(key, None)
        if tracker is None:
            tracker = Tracker(obs.monitor_id, obs.station_id, obs.entity_id, obs.predicate)
        self.trackers[key] = tracker  # moved to the end: most recently updated
        while len(self.trackers) > MAX_TRACKERS:
            del self.trackers[next(iter(self.trackers))]
        tracker.provenance = obs.provenance
        tracker.cycle_id = obs.cycle_id or tracker.cycle_id
        tracker.synthetic = tracker.synthetic or obs.synthetic
        return tracker

    def _session_change(self, tracker: Tracker, obs: Observation) -> str:
        if obs.camera_id == FUSED_CAMERA or not obs.source_session:
            return ""
        before = tracker.sessions.get(obs.camera_id)
        tracker.sessions[obs.camera_id] = obs.source_session
        if before is None or before == obs.source_session:
            return ""
        return f"camera {obs.camera_id} has a new source session: evidence before it dropped"

    def _add(self, tracker: Tracker, obs: Observation) -> str:
        p = self.policy
        if obs.evidence_ids and all(e in tracker.seen for e in obs.evidence_ids):
            msg = f"{obs.observation_id}: same evidence as before, not counted again"
            tracker.decisions.append(msg)
            return msg
        for e in obs.evidence_ids:
            tracker.seen[e] = None
        while len(tracker.seen) > MAX_SEEN_EVIDENCE:
            del tracker.seen[next(iter(tracker.seen))]
        tracker.recent.append(obs.valid)
        while len(tracker.recent) > p.clear_m:
            tracker.recent.popleft()
        if not obs.valid:
            msg = f"{obs.observation_id}: {obs.validity.value}, no vote ({obs.reason or '-'})"
            tracker.decisions.append(msg)
            return msg
        vote = Vote(obs.t_start, obs.t_end, obs.value, obs.observation_id, obs.evidence_ids,
                    obs.camera_id, obs.synthetic)
        size = max(p.m, p.change_m)
        votes = tracker.votes
        if len(votes) >= size and vote.t_end < votes[0].t_end:
            msg = f"{obs.observation_id}: older than the {size} newest, ignored as late"
            tracker.decisions.append(msg)
            return msg
        position = len(votes)
        while position > 0 and votes[position - 1].t_end > vote.t_end:
            position -= 1
        before = votes[position - 1] if position else None
        after = votes[position] if position < len(votes) else None
        notes = []
        if before is not None and vote.t_start - before.t_end > p.max_gap_s:
            # support before the gap does not add up with this one
            for _ in range(position):
                votes.popleft()
            position = 0
            notes.append(f"gap over {p.max_gap_s:g} s: earlier support dropped")
        if after is not None and after.t_start - vote.t_end > p.max_gap_s:
            notes.append("older than a gap: ignored")
            tracker.decisions.append(f"{obs.observation_id}: " + "; ".join(notes))
            return f"{obs.observation_id}: " + "; ".join(notes)
        votes.insert(position, vote)
        while len(votes) > size:
            votes.popleft()
        if tracker.state is not None and vote.value == tracker.state:
            tracker.last_supported_ts = max(tracker.last_supported_ts or vote.t_end, vote.t_end)
            tracker.supporting.append(vote.observation_id)
        msg = f"{obs.observation_id}: says {vote.value!r}" + (
            f" ({'; '.join(notes)})" if notes else "")
        tracker.decisions.append(msg)
        return msg

    def _candidate(self, t: Tracker) -> tuple[Value, int, int, list[Vote]]:
        """(leading value, its votes in the window, votes needed, those votes)."""
        p = self.policy
        if not t.votes:
            return None, 0, p.n if t.state is None else p.change_n, []
        counts = Counter(v.value for v in t.votes)
        top = max(counts.values())
        # ties: the value seen most recently
        leading = next(v.value for v in reversed(t.votes) if counts[v.value] == top)
        if t.state is None or leading == t.state:
            needed, window = p.n, list(t.votes)[-p.m:]
        else:
            needed, window = p.change_n, list(t.votes)[-p.change_m:]
        agreeing = [v for v in window if v.value == leading]
        return leading, len(agreeing), needed, agreeing

    def _decide(self, t: Tracker, now: float) -> list[StateUpdate]:
        p = self.policy
        if t.state is not None:
            if p.clear_n and len(t.recent) >= p.clear_n and \
                    sum(1 for usable in t.recent if not usable) >= p.clear_n:
                return self._to_unknown(t, now, Transition.CLEARED,
                                        f"{p.clear_n} of the last {p.clear_m} unusable")
            expires = self._expires(t)
            if expires is not None and now > expires:
                return self._to_unknown(t, now, Transition.EXPIRED,
                                        f"no support for over {p.expire_s:g} s")
        leading, count, needed, agreeing = self._candidate(t)
        if leading is None or leading == t.state or count < needed:
            return []
        span = max(v.t_end for v in agreeing) - min(v.t_start for v in agreeing)
        if span < p.min_hold_s:
            return []
        previous = t.state if t.state is not None else t.last_known
        gap = (now - t.unknown_since) if t.state is None and t.unknown_since is not None else None
        if t.state is not None or previous is not None and previous != leading and gap is not None \
                and gap <= p.bridge_s:
            transition = Transition.CHANGED
        else:
            transition = Transition.ESTABLISHED
        t.state = leading
        t.effective_ts = min(v.t_start for v in agreeing)
        t.confirmed_ts = now
        t.last_supported_ts = max(v.t_end for v in agreeing)
        t.unknown_since = None
        t.supporting.clear()
        t.supporting.extend(v.observation_id for v in agreeing)
        reason = f"{count} agreeing observations (needed {needed}) say {leading!r}"
        t.decisions.append(f"{transition.value}: {reason}")
        return [self._update(t, now, transition, previous, reason, gap_s=gap)]

    def _to_unknown(self, t: Tracker, now: float, transition: Transition,
                    reason: str) -> list[StateUpdate]:
        was = t.state
        had_progress = bool(t.votes)
        t.votes.clear()
        t.recent.clear()
        if transition is Transition.RESET:
            t.seen.clear()
        if was is None and not had_progress:
            return []
        t.last_known = was if was is not None else t.last_known
        t.state = None
        t.effective_ts = t.confirmed_ts = None
        t.unknown_since = now
        t.supporting.clear()
        t.decisions.append(f"{transition.value}: {reason}")
        if was is None:  # only progress was lost: an update, not a transition
            return [self._update(t, now, Transition.NONE, None, reason)]
        return [self._update(t, now, transition, was, reason)]

    def _expires(self, t: Tracker) -> float | None:
        if t.state is None or t.last_supported_ts is None:
            return None
        return t.last_supported_ts + self.policy.expire_s

    def _update(self, t: Tracker, now: float, transition: Transition, previous: Value,
                reason: str, gap_s: float | None = None) -> StateUpdate:
        candidate, count, needed, agreeing = self._candidate(t)
        supporting = set(t.supporting)
        votes = [v for v in t.votes if v.observation_id in supporting] or agreeing
        contradicting = tuple(v.observation_id for v in t.votes
                              if t.state is not None and v.value != t.state)[-MAX_IDS:]
        return StateUpdate(
            monitor_id=t.monitor_id, station_id=t.station_id, entity_id=t.entity_id,
            predicate=t.predicate, ts=now, state=t.state, transition=transition,
            previous=previous, effective_ts=t.effective_ts, confirmed_ts=t.confirmed_ts,
            last_supported_ts=t.last_supported_ts, expires_ts=self._expires(t),
            candidate=candidate if candidate != t.state else None,
            progress=count if candidate != t.state else 0,
            needed=needed if candidate != t.state else 0,
            candidate_since=min((v.t_start for v in agreeing), default=None)
            if candidate != t.state else None,
            supporting=tuple(t.supporting)[-MAX_IDS:], contradicting=contradicting,
            evidence_ids=tuple(e for v in votes for e in v.evidence_ids)[-MAX_IDS:],
            cycle_id=t.cycle_id, reason=reason[:500], provenance=t.provenance,
            synthetic=t.synthetic,
            cameras=tuple(sorted({v.camera_id for v in votes})), gap_s=gap_s)
