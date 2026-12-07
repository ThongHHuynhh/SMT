"""Generic event logic: count, time between, idle, threshold. Each works on any event
selected by an ``EventFilter``, so one implementation serves every domain.

Times are on the source clock (``Event.ts``): seconds into a recorded video, epoch
seconds for a live camera. Calendar periods (per hour, per shift, per day) are
metrics over stored events (G4), not node state, so a restart loses no counts.

Events may arrive late (a zone exit dated back to when a hand was last seen) and
twice (one source reaching two merge inputs). Every class here gives the same
answer whatever order events arrive in, within the limits its docstring states.
"""

import bisect
import heapq
import itertools
import math
import operator
from collections import Counter as Tally
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from app.platform.filters import EventFilter
from app.platform.types import Event

GroupBy = Literal["none", "zone", "subject", "track", "action"]
Pair = Literal["track", "subject", "zone", "any"]
SEEN_IDS = 10_000  # recent event ids remembered to ignore repeats
LATE_S = 10.0  # how late an event may arrive and still pair with a timer start
MAX_TIMES = 1_000_000  # counted times kept per group for min_gap_s checks (~8 MB)


def identity(event: Event, by: GroupBy) -> str | None:
    """The event's zone, subject, track or action; "" for "none"; None when missing."""
    if by == "none":
        return ""
    return {"zone": event.zone_id, "subject": event.subject, "track": event.track_id,
            "action": event.observed_action}[by]


@dataclass(slots=True)
class _Repeats:
    """Recently seen event ids, bounded."""

    ids: set[str] = field(default_factory=set)
    order: deque[str] = field(default_factory=deque)

    def seen(self, event_id: str) -> bool:
        if event_id in self.ids:
            return True
        self.ids.add(event_id)
        self.order.append(event_id)
        if len(self.order) > SEEN_IDS:
            self.ids.discard(self.order.popleft())
        return False


@dataclass(slots=True)
class Counter:
    """Matching events since the start, or within the last ``window_s`` seconds.

    ``min_gap_s`` skips a match closer than that to any counted one of the same group
    (e.g. both hands entering a zone for one placement), whatever order they arrive in.
    ``once_per_track`` counts each tracked object once (the last SEEN_IDS track ids are
    remembered), so a mug that wobbles back over the zone edge counts once; events without
    a track id always count. The same event id counts once. Events missing the grouping
    identity count under "".
    """

    where: EventFilter
    window_s: float | None = None
    group_by: GroupBy = "none"
    min_gap_s: float | None = None
    once_per_track: bool = False
    _times: dict[str, list[float]] = field(default_factory=dict)  # counted, sorted
    _total: Tally[str] = field(default_factory=Tally)
    _repeats: _Repeats = field(default_factory=_Repeats)
    _tracks: _Repeats = field(default_factory=_Repeats)  # once_per_track: counted track ids

    def feed(self, events: list[Event]) -> list[Event]:
        """Count matching events; returns the ones counted."""
        counted: list[Event] = []
        for event in sorted(events, key=lambda e: e.ts):
            if not self.where.matches(event) or self._repeats.seen(event.event_id):
                continue
            group = identity(event, self.group_by) or ""
            times = self._times.setdefault(group, [])
            if self.min_gap_s is not None:
                i = bisect.bisect_left(times, event.ts)
                near = [times[j] for j in (i - 1, i) if 0 <= j < len(times)]
                if any(abs(event.ts - t) < self.min_gap_s for t in near):
                    continue
            if self.once_per_track and event.track_id and self._tracks.seen(event.track_id):
                continue
            bisect.insort(times, event.ts)
            self._total[group] += 1
            counted.append(event)
        self._prune()
        return counted

    def _prune(self) -> None:
        """Keep the times a later check can need. With ``min_gap_s`` every counted time
        is kept (an event may arrive any time late), up to MAX_TIMES per group; a window
        alone needs only the last window plus LATE_S."""
        for times in self._times.values():
            if self.min_gap_s is not None:
                del times[:max(0, len(times) - MAX_TIMES)]
            elif self.window_s is not None and times:
                del times[:bisect.bisect_left(times, times[-1] - self.window_s - LATE_S)]
            else:
                times.clear()

    def value(self, now: float) -> tuple[int, dict[str, int]]:
        """(total, per group) at ``now``; groups are empty when not grouping."""
        if self.window_s is not None:
            start = now - self.window_s
            tally = Tally({g: len(t) - bisect.bisect_right(t, start)
                           for g, t in self._times.items()})
            tally = +tally  # drop zero counts
        else:
            tally = self._total
        groups = {} if self.group_by == "none" else dict(sorted(tally.items()))
        return sum(tally.values()), groups


@dataclass(frozen=True, slots=True)
class Measured:
    start: Event
    end: Event
    seconds: float


@dataclass(slots=True)
class Timer:
    """Seconds from a start event to the next end event of the same track (or subject,
    zone, or anything). The same filter as start and end measures the time between
    consecutive events, e.g. cycle time between placements.

    An end older than the open start is ignored; a start older than the open one does
    not replace it. Events missing the pairing identity are skipped (except ``any``).
    An end that arrives before its start is not paired.
    """

    start: EventFilter
    end: EventFilter
    pair: Pair = "track"
    max_s: float | None = None  # longer durations are dropped
    _open: dict[str, Event] = field(default_factory=dict)
    _repeats: _Repeats = field(default_factory=_Repeats)

    def feed(self, events: list[Event]) -> list[Measured]:
        out: list[Measured] = []
        for event in sorted(events, key=lambda e: e.ts):
            if self._repeats.seen(event.event_id):
                continue
            key = "" if self.pair == "any" else identity(event, self.pair)
            if key is None:
                continue
            begun = self._open.get(key)
            if begun is not None and self.end.matches(event) and event.ts >= begun.ts:
                seconds = event.ts - begun.ts
                del self._open[key]
                if self.max_s is None or seconds <= self.max_s:
                    out.append(Measured(begun, event, seconds))
            if self.start.matches(event):
                current = self._open.get(key)
                if current is None or event.ts > current.ts:
                    self._open[key] = event
        return out

    def expire(self, now: float) -> None:
        """Forget starts that can no longer end within ``max_s``, allowing late events."""
        if self.max_s is not None:
            limit = self.max_s + LATE_S
            self._open = {k: e for k, e in self._open.items() if now - e.ts <= limit}


@dataclass(frozen=True, slots=True)
class IdleChange:
    kind: Literal["started", "ended"]
    ts: float
    seconds: float  # started: the threshold; ended: the whole time without activity
    camera_id: str


@dataclass(slots=True)
class Idle:
    """No matching event for ``seconds``: idle_started (dated when the threshold was
    crossed), then idle_ended at the next matching event.

    Decisions wait ``late_s`` for late events (a watermark), so an event up to that late
    still counts at its own time. An event later than that counts as activity at the
    watermark. A gap that falls entirely between two calls is still reported.
    """

    where: EventFilter
    seconds: float
    late_s: float = 2.0
    camera_id: str = ""
    _pending: list[tuple[float, int, str]] = field(default_factory=list)  # (ts, seq, camera)
    _seq: itertools.count = field(default_factory=itertools.count)
    _last: float | None = None
    _idle: bool = False
    _watermark: float | None = None
    _repeats: _Repeats = field(default_factory=_Repeats)

    def feed(self, now: float, events: list[Event]) -> list[IdleChange]:
        for event in events:
            if self.where.matches(event) and not self._repeats.seen(event.event_id):
                ts = event.ts
                if self._watermark is not None and ts <= self._watermark:
                    ts = self._watermark  # too late to place exactly: activity at the watermark
                heapq.heappush(self._pending, (ts, next(self._seq), event.camera_id))
        watermark = now - self.late_s
        if self._last is None:
            self._last = now  # watching starts now; the watermark only delays decisions
        out: list[IdleChange] = []
        while self._pending and self._pending[0][0] <= watermark:
            ts, _, camera = heapq.heappop(self._pending)
            self.camera_id = camera or self.camera_id
            gap = ts - self._last
            if not self._idle and gap >= self.seconds:
                out.append(IdleChange("started", self._last + self.seconds, self.seconds,
                                      self.camera_id))
                self._idle = True
            if self._idle:
                out.append(IdleChange("ended", ts, gap, self.camera_id))
                self._idle = False
            self._last = max(self._last, ts)
        if not self._idle and watermark - self._last >= self.seconds:
            out.append(IdleChange("started", self._last + self.seconds, self.seconds,
                                  self.camera_id))
            self._idle = True
        self._watermark = watermark
        return out


Op = Literal[">", ">=", "<", "<="]
_OPS: dict[str, Callable[[float, float], bool]] = {
    ">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}


def measure(event: Event, field_name: str) -> float | None:
    """A number from the event: ``score`` or a numeric ``evidence`` entry (e.g. seconds)."""
    raw = event.score if field_name == "score" else event.evidence.get(field_name)
    if isinstance(raw, bool) or not isinstance(raw, int | float) or not math.isfinite(raw):
        return None
    return float(raw)


def crosses(op: Op, value: float, threshold: float) -> bool:
    return _OPS[op](value, threshold)


@dataclass(slots=True)
class Window:
    """Open from a start event until the next end event (or ``max_s`` later), per track,
    subject, zone or for everything (``any``). Without an end filter a window lasts
    ``max_s`` after each start. Spans are kept for ``LATE_S`` after they close, so an event
    that arrives late is still judged at its own time.
    """

    start: EventFilter
    end: EventFilter | None = None
    max_s: float | None = None
    pair: Pair = "any"
    _spans: dict[str, list[list[float]]] = field(default_factory=dict)  # key -> [start, end]
    _repeats: _Repeats = field(default_factory=_Repeats)

    def __post_init__(self) -> None:
        if self.end is None and self.max_s is None:
            raise ValueError("a window without an end filter needs max_s")

    def key(self, event: Event) -> str | None:
        return "" if self.pair == "any" else identity(event, self.pair)

    def feed(self, events: list[Event]) -> None:
        for event in sorted(events, key=lambda e: e.ts):
            if self._repeats.seen(event.event_id):
                continue
            key = self.key(event)
            if key is None:
                continue
            spans = self._spans.setdefault(key, [])
            if self.end is not None and self.end.matches(event):
                for span in reversed(spans):  # the latest span open at this time
                    if span[0] <= event.ts < span[1]:
                        span[1] = event.ts
                        break
            if self.start.matches(event) and not self._open(spans, event.ts):
                until = math.inf if self.max_s is None else event.ts + self.max_s
                bisect.insort(spans, [event.ts, until])

    @staticmethod
    def _open(spans: list[list[float]], ts: float) -> bool:
        return any(start <= ts < end for start, end in spans)

    def open_at(self, ts: float, key: str = "") -> bool:
        return self._open(self._spans.get(key, []), ts)

    def open_for(self, event: Event) -> bool:
        """Open at the event's time, for the event's own track (subject, zone) when paired."""
        key = self.key(event)
        return key is not None and self.open_at(event.ts, key)

    def expire(self, now: float) -> None:
        for key in list(self._spans):
            spans = [s for s in self._spans[key] if s[1] > now - LATE_S]
            if spans:
                self._spans[key] = spans
            else:
                del self._spans[key]
