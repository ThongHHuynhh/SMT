"""Follow physical actions across overlapping windows (pure code, no models).

Data shape first:

- ``Candidate``: one valid action observation, i.e. one action the model saw in one window,
  with its phase, the frame ids of the pictures it cited (or the window's frames when it
  cited none), their time span, the window, camera and session.
- ``Occurrence``: one physical action. Its lifecycle is a small state machine
  (``TRANSITIONS``): candidate → ongoing → completed, ending expired or interrupted; a
  completed occurrence stays attachable for ``memory_s`` so repeats of the same completion
  never count again. Confirmation (confirmed / uncertain) is the finalizer's decision, from
  the occurrence's support, not the tracker's.

Association of a candidate with the open occurrences of the same monitor, entity and action:

1. **Shared frames** (the same captured frame ids) match strongly: overlapping windows
   showing the same release.
2. Otherwise **overlapping spans** (within ``join_s``) match weakly, except a candidate that
   starts after the occurrence completed (a new action), and a second completion from a
   window that already completed it with other frames (two actions in one window).
3. One match: attach. A completion that fits one action in progress and one already
   completed continues the one in progress. Otherwise several matches become **ambiguous**
   (finalized uncertain) and the candidate attaches to none. None: a new occurrence, its id
   derived from the candidate.

Time proximity alone never associates: without shared frames the spans must overlap and
the phases must allow it. Several cameras: observations of the same station entity (after
Same item on each camera), action and task version join across cameras by overlapping
spans on the station clock (``join_s`` absorbs clock skew); each camera's frames are its own,
so a second camera adds a distinct confirmation, and the finalizer can require several
cameras. Support for confirmation counts only completion candidates that
cite frames not seen in an earlier completion (the same frames twice add nothing). A new
source session of a camera interrupts that camera's open occurrences and fences off later
observations from the old session. Every collection is bounded.
"""

from collections import deque
from dataclasses import dataclass, field, replace

from app.platform.observations import (
    NO_ACTION,
    Observation,
    OccurrenceStatus,
    OccurrenceUpdate,
    Provenance,
    ValueType,
    short_hash,
)

S = OccurrenceStatus
# What each phase does to a live occurrence; anything else keeps its status.
TRANSITIONS: dict[tuple[OccurrenceStatus, str], OccurrenceStatus] = {
    (S.CANDIDATE, "started"): S.CANDIDATE, (S.CANDIDATE, "ongoing"): S.ONGOING,
    (S.CANDIDATE, "completed"): S.COMPLETED, (S.ONGOING, "started"): S.ONGOING,
    (S.ONGOING, "ongoing"): S.ONGOING, (S.ONGOING, "completed"): S.COMPLETED,
    (S.COMPLETED, "started"): S.COMPLETED, (S.COMPLETED, "ongoing"): S.COMPLETED,
    (S.COMPLETED, "completed"): S.COMPLETED,
}
LIVE = frozenset({S.CANDIDATE, S.ONGOING, S.COMPLETED})

MAX_OPEN = 128  # live occurrences per tracker
MAX_OBS = 16  # observation ids kept per occurrence
MAX_FRAMES = 256  # frame ids kept per occurrence
MAX_MEMORY = 512  # completed or ended occurrences kept for late repeats
MAX_SEEN = 4096  # observation ids already handled
# monitor, entity, action, task version: observations join only when they mean the same
# thing (same task definition), whatever camera they come from
Key = tuple[str, str, str, str]


@dataclass(frozen=True, slots=True)
class Candidate:
    observation_id: str
    key: Key
    station_id: str
    phase: str
    frames: frozenset[str]
    t0: float
    t1: float
    window: str
    camera: str
    session: str
    request: str  # the answer it came from: two entries of one answer are two actions
    cycle_id: str | None
    provenance: Provenance
    synthetic: bool

    @classmethod
    def of(cls, o: Observation) -> "Candidate":
        window = o.window_id or (o.evidence_ids[0] if o.evidence_ids else o.request_id)
        key = (o.monitor_id, o.entity_id, str(o.value), o.provenance.task_version or "")
        return cls(o.observation_id, key, o.station_id,
                   o.phase or "completed", frozenset(f.id for f in o.frames), o.t_start,
                   o.t_end, window, o.camera_id, o.source_session, o.request_id, o.cycle_id,
                   o.provenance, o.synthetic)


@dataclass(slots=True)
class Occurrence:
    occurrence_id: str
    key: Key
    station_id: str
    status: OccurrenceStatus
    t0: float
    t1: float
    last_tick: float
    completed_ts: float | None = None
    phases: list[tuple[float, str]] = field(default_factory=list)
    frames: dict[str, None] = field(default_factory=dict)
    completion_frames: dict[str, None] = field(default_factory=dict)
    supports: int = 0  # completion candidates that added frames
    windows: dict[str, None] = field(default_factory=dict)
    requests: dict[str, None] = field(default_factory=dict)
    completion_windows: dict[str, None] = field(default_factory=dict)
    cameras: dict[str, None] = field(default_factory=dict)
    sessions: dict[str, None] = field(default_factory=dict)
    observations: deque[str] = field(default_factory=lambda: deque(maxlen=MAX_OBS))
    ambiguous: bool = False
    late: int = 0
    reason: str = ""
    cycle_id: str | None = None
    provenance: Provenance = Provenance()
    synthetic: bool = False

    def overlaps(self, c: Candidate, join_s: float) -> bool:
        return c.t0 <= self.t1 + join_s and c.t1 >= self.t0 - join_s

    def update(self, ts: float) -> OccurrenceUpdate:
        monitor, entity, action, _ = self.key
        return OccurrenceUpdate(
            occurrence_id=self.occurrence_id, monitor_id=monitor, station_id=self.station_id,
            entity_id=entity, action=action, status=self.status, ts=ts, first_ts=self.t0,
            last_ts=self.t1, completed_ts=self.completed_ts,
            phases=tuple(p for _, p in sorted(self.phases)),
            observation_ids=tuple(self.observations), frame_ids=tuple(self.frames),
            evidence_ids=tuple(self.windows), completed_windows=self.supports,
            cameras=tuple(self.cameras), sessions=tuple(self.sessions),
            ambiguous=self.ambiguous, late=self.late, reason=self.reason,
            cycle_id=self.cycle_id, provenance=self.provenance, synthetic=self.synthetic)


@dataclass(frozen=True, slots=True)
class TrackerPolicy:
    join_s: float = 0.5
    expire_s: float = 20.0  # live occurrence without new evidence this long (tick time)
    memory_s: float = 60.0  # ended or completed occurrences kept for late repeats
    actions: frozenset[str] = frozenset()  # empty: every action


class OccurrenceTracker:
    def __init__(self, policy: TrackerPolicy, node_id: str = "") -> None:
        self.policy = policy
        self.node_id = node_id
        self.live: list[Occurrence] = []
        self.memory: deque[Occurrence] = deque(maxlen=MAX_MEMORY)
        self.sessions: dict[str, str] = {}  # camera -> current source session
        self.retired: dict[str, None] = {}  # sessions fenced off
        self.seen: dict[str, None] = {}
        self.fenced = 0  # observations dropped as from an old session

    # -- public ----------------------------------------------------------------------------

    def feed(self, now: float, observations: list[Observation]) -> list[OccurrenceUpdate]:
        touched: dict[str, Occurrence] = {}
        for o in sorted(observations, key=lambda o: (o.t_end, o.observation_id)):
            if o.observation_id in self.seen:
                continue  # the same observation again (a resend)
            self.seen[o.observation_id] = None
            for occ in self._session(o, now):
                touched[occ.occurrence_id] = occ
            if o.source_session in self.retired:
                self.fenced += 1
                continue
            if not o.valid or o.value_type is not ValueType.ACTION or o.value == NO_ACTION:
                continue
            if self.policy.actions and str(o.value) not in self.policy.actions:
                continue
            for item in self._associate(Candidate.of(o), now):
                touched[item.occurrence_id] = item
        while len(self.seen) > MAX_SEEN:
            del self.seen[next(iter(self.seen))]
        for occ in self._age(now):
            touched[occ.occurrence_id] = occ
        return [occ.update(now) for occ in touched.values()]

    # -- steps -----------------------------------------------------------------------------

    def _session(self, o: Observation, now: float) -> list[Occurrence]:
        """A new session of a camera interrupts its live occurrences and fences the old."""
        if not o.source_session or o.source_session in self.retired:
            return []
        before = self.sessions.get(o.camera_id)
        if before is None or before == o.source_session:
            self.sessions[o.camera_id] = o.source_session
            return []
        self.sessions[o.camera_id] = o.source_session
        self.retired[before] = None
        while len(self.retired) > 256:
            del self.retired[next(iter(self.retired))]
        out = []
        for occ in list(self.live):
            if o.camera_id in occ.cameras and occ.status is not S.COMPLETED:
                occ.status, occ.reason = S.INTERRUPTED, f"camera {o.camera_id} restarted"
                self._retire(occ)
                out.append(occ)
        return out

    def _associate(self, c: Candidate, now: float) -> list[Occurrence]:
        pool = [occ for occ in [*self.live, *self.memory]
                if occ.key == c.key and c.request not in occ.requests]
        strong = [occ for occ in pool if c.frames & occ.frames.keys()]
        matches = strong or [occ for occ in pool if self._weak(occ, c)]
        in_progress = [occ for occ in matches if occ.status in (S.CANDIDATE, S.ONGOING)]
        if not strong and c.phase == "completed" and len(in_progress) == 1:
            matches = in_progress  # a completion continues the action still in progress
        if len(matches) > 1:
            for occ in matches:
                if occ.status in LIVE:
                    occ.ambiguous = True
                    occ.reason = "an observation fits more than one occurrence"
            return [occ for occ in matches if occ.status in LIVE]
        if matches:
            occ = matches[0]
            if occ.status not in LIVE:
                occ.late += 1  # a repeat after it ended: never a second count
                return [occ]
            self._attach(occ, c, now)
            return [occ]
        occ = Occurrence(short_hash([self.node_id, *c.key, c.observation_id], 32), c.key,
                         c.station_id, S.CANDIDATE, c.t0, c.t1, now, cycle_id=c.cycle_id,
                         provenance=c.provenance, synthetic=c.synthetic)
        self._attach(occ, c, now)
        self.live.append(occ)
        if len(self.live) > MAX_OPEN:  # the stalest ends now, reported as expired
            stalest = min(self.live, key=lambda x: x.last_tick)
            stalest.status, stalest.reason = S.EXPIRED, "too many open occurrences"
            self._retire(stalest)
        return [occ]

    def _weak(self, occ: Occurrence, c: Candidate) -> bool:
        if not occ.overlaps(c, self.policy.join_s):
            return False
        if occ.completed_ts is not None and c.phase == "started" and c.t0 > occ.completed_ts:
            return False  # starting again after it completed: a new action
        # a completion with other frames in a window that already completed it: another
        return not (c.phase == "completed" and bool(c.frames)
                    and c.window in occ.completion_windows
                    and not c.frames & occ.completion_frames.keys())

    def _attach(self, occ: Occurrence, c: Candidate, now: float) -> None:
        occ.last_tick = now
        occ.t0, occ.t1 = min(occ.t0, c.t0), max(occ.t1, c.t1)
        occ.phases.append((c.t0, c.phase))
        occ.observations.append(c.observation_id)
        occ.windows[c.window] = None
        occ.requests[c.request] = None
        while len(occ.requests) > MAX_OBS * 4:
            del occ.requests[next(iter(occ.requests))]
        occ.cameras[c.camera] = None
        occ.sessions[c.session] = None
        occ.synthetic = occ.synthetic or c.synthetic
        new_frames = [f for f in c.frames if f not in occ.frames]
        for f in new_frames:
            occ.frames[f] = None
        while len(occ.frames) > MAX_FRAMES:
            del occ.frames[next(iter(occ.frames))]
        if c.phase == "completed":
            fresh = [f for f in c.frames if f not in occ.completion_frames]
            if (c.frames and fresh) or (not c.frames and c.window not in occ.completion_windows):
                occ.supports += 1  # distinct evidence only: the same frames add nothing
            for f in c.frames:
                occ.completion_frames[f] = None
            occ.completion_windows[c.window] = None
            occ.completed_ts = c.t0 if occ.completed_ts is None else min(occ.completed_ts,
                                                                           c.t0)
        occ.status = TRANSITIONS.get((occ.status, c.phase), occ.status)

    def _age(self, now: float) -> list[Occurrence]:
        out = []
        for occ in list(self.live):
            idle = now - occ.last_tick
            if occ.status is S.COMPLETED and idle > self.policy.memory_s:
                self._retire(occ)  # kept in memory for late repeats; nothing to report
            elif occ.status is not S.COMPLETED and idle > self.policy.expire_s:
                occ.status, occ.reason = S.EXPIRED, "never completed"
                self._retire(occ)
                out.append(occ)
        return out

    def _retire(self, occ: Occurrence) -> None:
        if occ in self.live:
            self.live.remove(occ)
        self.memory.append(occ)


# --- finalization ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FinalizerPolicy:
    confirm_n: int = 2  # distinct completion confirmations needed (1: one window is enough)
    confirm_cameras: int = 1  # distinct cameras that must have seen it
    settle_s: float = 6.0  # no new evidence this long: decide with what came
    report_incomplete: bool = True  # report expired (never completed) occurrences


@dataclass(frozen=True, slots=True)
class Final:
    update: OccurrenceUpdate  # with the final status
    reason: str


class OccurrenceFinalizer:
    """Decides each occurrence once: confirmed (counted) or uncertain / expired /
    interrupted (reported, not counted). A late update of a decided one changes nothing."""

    def __init__(self, policy: FinalizerPolicy) -> None:
        self.policy = policy
        self.pending: dict[str, OccurrenceUpdate] = {}
        self.decided: dict[str, OccurrenceStatus] = {}
        self.late = 0

    def feed(self, now: float, updates: list[OccurrenceUpdate]) -> list[Final]:
        for u in updates:
            if u.occurrence_id in self.decided:
                self.late += 1
                continue
            self.pending.pop(u.occurrence_id, None)
            self.pending[u.occurrence_id] = u
        while len(self.pending) > MAX_OPEN * 4:  # never decided in time: drop the oldest
            del self.pending[next(iter(self.pending))]
        out = [f for u in list(self.pending.values()) if (f := self._decide(u, now))]
        for f in out:
            self.pending.pop(f.update.occurrence_id, None)
            self.decided[f.update.occurrence_id] = f.update.status
        while len(self.decided) > MAX_SEEN:
            del self.decided[next(iter(self.decided))]
        return out

    def _decide(self, u: OccurrenceUpdate, now: float) -> Final | None:
        p = self.policy
        settled = now - u.ts >= p.settle_s
        if u.status is S.INTERRUPTED:
            return self._final(u, S.INTERRUPTED, u.reason or "interrupted")
        if u.status is S.EXPIRED:
            if p.report_incomplete:
                return self._final(u, S.EXPIRED, u.reason or "never completed")
            self._drop(u)
            return None
        if u.status is not S.COMPLETED:
            return None
        if u.ambiguous:
            return self._final(u, S.UNCERTAIN, u.reason or "ambiguous") if settled else None
        if u.completed_windows >= p.confirm_n and len(u.cameras) >= p.confirm_cameras:
            return self._final(u, S.CONFIRMED, f"{u.completed_windows} distinct confirmations "
                                               f"from {len(u.cameras)} camera(s)")
        if settled:
            return self._final(u, S.UNCERTAIN,
                               f"{u.completed_windows} of {p.confirm_n} confirmations, "
                               f"{len(u.cameras)} of {p.confirm_cameras} cameras")
        return None

    def _final(self, u: OccurrenceUpdate, status: OccurrenceStatus, reason: str) -> Final:
        return Final(replace(u, status=status, reason=reason), reason)

    def _drop(self, u: OccurrenceUpdate) -> None:
        self.pending.pop(u.occurrence_id, None)
        self.decided[u.occurrence_id] = u.status


# --- coverage -------------------------------------------------------------------------------


@dataclass(slots=True)
class CoverageMeter:
    """Analysed time, skipped time, answer outcomes and delay over a reporting period."""

    report_s: float = 60.0
    started: float | None = None
    windows: dict[str, tuple[float, float]] = field(default_factory=dict)
    outcomes: dict[str, int] = field(default_factory=dict)
    skipped_s: float = 0.0
    delays: list[float] = field(default_factory=list)

    def add(self, now: float, observations: list[Observation], skipped: list[float]) -> None:
        if self.started is None:
            self.started = now
        for o in observations:
            window = o.window_id or o.request_id
            if window in self.windows:
                continue  # one window's several candidates count once
            self.windows[window] = (o.t_start, o.t_end)
            self.outcomes[o.validity.value] = self.outcomes.get(o.validity.value, 0) + 1
            if len(self.delays) < 10_000:
                self.delays.append(max(0.0, o.completed_ts - o.t_end))
        self.skipped_s += sum(skipped)

    def due(self, now: float) -> bool:
        return self.started is not None and now - self.started >= self.report_s

    def report(self, now: float) -> dict[str, float | int | None]:
        spans = sorted(self.windows.values())
        analysed, end = 0.0, float("-inf")
        for a, b in spans:  # union of the windows' spans
            if b > end:
                analysed += b - max(a, end)
                end = b
        delays = sorted(self.delays)
        total = analysed + self.skipped_s
        out: dict[str, float | int | None] = {
            "period_s": round(now - (self.started or now), 3), "windows": len(self.windows),
            "valid": self.outcomes.get("valid", 0), "invalid": self.outcomes.get("invalid", 0),
            "unobservable": self.outcomes.get("unobservable", 0),
            "failed": self.outcomes.get("failed", 0), "analysed_s": round(analysed, 3),
            "skipped_s": round(self.skipped_s, 3),
            "coverage_share": round(100 * analysed / total, 2) if total > 0 else None,
            "delay_s_p50": round(delays[len(delays) // 2], 3) if delays else None,
            "delay_s_max": round(delays[-1], 3) if delays else None}
        self.started, self.windows, self.outcomes = now, {}, {}
        self.skipped_s, self.delays = 0.0, []
        return out
