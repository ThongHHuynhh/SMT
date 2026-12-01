"""Zone presence: which tracked point is inside which polygon, as enter, exit and
dwell changes.

Two guards stop a hand resting on an edge from flickering in and out: a dead
band of ``margin`` around the edge where nothing changes (a point must be that
far inside to enter and that far outside to exit), and ``enter_frames``
(``exit_frames``) tracked frames in a row before a change counts. The change is
dated at the first frame of that run. A point
missing from frames for ``lost_s`` while inside counts as exited (reason "lost"),
dated when it was last seen; if it comes back later, that is a new stay. Points are
keyed by (zone, subject, track id).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Literal

from app.platform.types import TrackedPoint

Polygon = tuple[tuple[float, float], ...]  # shares of the camera frame


@dataclass(frozen=True, slots=True)
class Zone:
    id: str
    polygon: Polygon


@dataclass(frozen=True, slots=True)
class ZoneChange:
    kind: Literal["entered", "exited", "dwell"]
    ts: float
    zone_id: str
    subject: str
    track_id: str | None
    x: float
    y: float
    confidence: float
    seconds: float | None = None  # time inside, for exited and dwell
    reason: str | None = None  # why an exit was not seen: "lost", "source_restart"


def edge_distance(x: float, y: float, polygon: Polygon) -> float:
    """Distance from the point to the nearest edge, in shares of the frame."""
    best = math.inf
    n = len(polygon)
    for i in range(n):
        (x1, y1), (x2, y2) = polygon[i], polygon[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        length = dx * dx + dy * dy
        t = 0.0 if length == 0 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / length))
        best = min(best, math.hypot(x - (x1 + t * dx), y - (y1 + t * dy)))
    return best


MIN_AREA = 1e-5  # shares of the frame squared: about 3 x 3 px on 1080p


def polygon_problem(polygon: Polygon) -> str | None:
    """Why a polygon cannot be a zone (repeated corner, no area, crossing edges), or None."""
    if len(set(polygon)) != len(polygon):
        return "a corner is repeated"
    n = len(polygon)
    twice_area = sum(polygon[i][0] * polygon[(i + 1) % n][1] - polygon[(i + 1) % n][0]
                     * polygon[i][1] for i in range(n))
    if abs(twice_area) / 2 < MIN_AREA:
        return "the shape has no area"
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue  # neighbouring edges share a corner
            if _segments_cross(polygon[i], polygon[(i + 1) % n], polygon[j], polygon[(j + 1) % n]):
                return "edges cross"
    return None


def _segments_cross(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float],
                    d: tuple[float, float]) -> bool:
    def turn(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def on(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> bool:
        return (min(p[0], q[0]) <= r[0] <= max(p[0], q[0])
                and min(p[1], q[1]) <= r[1] <= max(p[1], q[1]))

    d1, d2, d3, d4 = turn(c, d, a), turn(c, d, b), turn(a, b, c), turn(a, b, d)
    if ((d1 > 0) != (d2 > 0) and d1 != 0 and d2 != 0
            and (d3 > 0) != (d4 > 0) and d3 != 0 and d4 != 0):
        return True
    return ((d1 == 0 and on(c, d, a)) or (d2 == 0 and on(c, d, b))
            or (d3 == 0 and on(a, b, c)) or (d4 == 0 and on(a, b, d)))


def inside(x: float, y: float, polygon: Polygon) -> bool:
    """Even-odd ray casting. Points exactly on an edge may fall either way."""
    result = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            result = not result
    return result


@dataclass(slots=True)
class _Presence:
    inside: bool = False
    run: int = 0  # consecutive frames that disagree with ``inside``
    run_start: float = 0.0
    entered_ts: float = 0.0
    last_seen: float = 0.0
    dwell_sent: bool = False
    missed: bool = False  # a frame went by without this point since it was last seen
    last: TrackedPoint | None = None


Key = tuple[str, str, str | None]


@dataclass(slots=True)
class ZoneTracker:
    zones: tuple[Zone, ...]
    subject: str = "*"  # * and ? pattern on TrackedPoint.subject
    enter_frames: int = 2
    exit_frames: int = 2
    lost_s: float = 1.0
    dwell_s: float | None = None
    margin: float = 0.0  # dead band around edges, shares of the frame
    _state: dict[Key, _Presence] = field(default_factory=dict)

    def update(self, ts: float, points: tuple[TrackedPoint, ...]) -> list[ZoneChange]:
        """Feed one tracked frame (also one with no points). Returns changes, oldest first."""
        # Expire first: a point back after ``lost_s`` starts a new stay, not the old one.
        # Only points that were missing from a frame expire, so sparse sampling (frames
        # further apart than lost_s) never ends a stay by itself.
        changes = self._expire(
            lambda state: state.missed and ts - state.last_seen >= self.lost_s, "lost")
        seen: set[Key] = set()
        for point in points:
            if not fnmatchcase(point.subject, self.subject):
                continue
            for zone in self.zones:
                key = (zone.id, point.subject, point.track_id)
                seen.add(key)
                state = self._state.setdefault(key, _Presence())
                state.last_seen, state.last, state.missed = ts, point, False
                now_inside = inside(point.x, point.y, zone.polygon)
                if (now_inside != state.inside and self.margin > 0
                        and edge_distance(point.x, point.y, zone.polygon) < self.margin):
                    now_inside = state.inside  # in the dead band: no change either way
                self._step(state, zone.id, point, ts, now_inside, changes)
        for key, state in self._state.items():
            if key not in seen:
                state.run = 0  # a frame without the point breaks "N frames in a row"
                state.missed = True
        # And after: a point gone for lost_s by this frame exits now, not on a later frame.
        changes += self._expire(
            lambda state: state.missed and ts - state.last_seen >= self.lost_s, "lost")
        return sorted(changes, key=lambda c: c.ts)

    def close_all(self, reason: str) -> list[ZoneChange]:
        """Exit every open stay (e.g. the source restarted), dated when last seen."""
        return sorted(self._expire(lambda state: True, reason), key=lambda c: c.ts)

    def _expire(self, due: Callable[[_Presence], bool], reason: str) -> list[ZoneChange]:
        changes: list[ZoneChange] = []
        for key, state in list(self._state.items()):
            if not due(state):
                continue
            if state.inside and state.last is not None:
                changes.append(self._change("exited", state.last_seen, key[0], state.last,
                                            state.last_seen - state.entered_ts, reason))
            del self._state[key]
        return changes

    def _step(self, state: _Presence, zone_id: str, point: TrackedPoint, ts: float,
              now_inside: bool, changes: list[ZoneChange]) -> None:
        if now_inside == state.inside:
            state.run = 0
        else:
            if state.run == 0:
                state.run_start = ts
            state.run += 1
            if state.run >= (self.enter_frames if now_inside else self.exit_frames):
                state.inside, state.run = now_inside, 0
                if now_inside:
                    state.entered_ts, state.dwell_sent = state.run_start, False
                    changes.append(self._change("entered", state.run_start, zone_id, point))
                else:
                    changes.append(self._change("exited", state.run_start, zone_id, point,
                                                state.run_start - state.entered_ts))
        if (state.inside and state.run == 0 and self.dwell_s is not None  # no exit pending
                and not state.dwell_sent and ts - state.entered_ts >= self.dwell_s):
            state.dwell_sent = True
            changes.append(self._change("dwell", ts, zone_id, point, ts - state.entered_ts))

    @staticmethod
    def _change(kind: Literal["entered", "exited", "dwell"], ts: float, zone_id: str,
                point: TrackedPoint, seconds: float | None = None,
                reason: str | None = None) -> ZoneChange:
        return ZoneChange(kind, ts, zone_id, point.subject, point.track_id, point.x, point.y,
                          point.confidence, seconds, reason)
