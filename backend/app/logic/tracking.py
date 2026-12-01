"""Keep the same id for the same person from frame to frame.

Greedy nearest-neighbour on one anchor point per person: closest pairs first, a
pair only if the anchor moved no faster than ``max_speed`` (shares of the frame
per second). Unmatched people get a new id; ids not seen for ``forget_s`` are
dropped. Enough for a few well-separated people (a workstation, a shop aisle);
crowds need a real multi-object tracker node.
"""

import math
from dataclasses import dataclass, field

_MIN_DT = 1 / 30  # two frames close in time may still move one frame's worth


@dataclass(slots=True)
class _Track:
    x: float
    y: float
    last_ts: float


@dataclass(slots=True)
class CentroidTracker:
    max_speed: float
    forget_s: float
    tracks: dict[str, _Track] = field(default_factory=dict)
    next_id: int = 1

    def update(self, ts: float, anchors: list[tuple[float, float]]) -> list[str]:
        """Track ids for ``anchors`` (x, y) seen at ``ts``, in the same order."""
        self.tracks = {k: t for k, t in self.tracks.items() if ts - t.last_ts <= self.forget_s}
        pairs = []
        for i, (x, y) in enumerate(anchors):
            for track_id, track in self.tracks.items():
                reach = self.max_speed * max(ts - track.last_ts, _MIN_DT)
                distance = math.hypot(x - track.x, y - track.y)
                if distance <= reach:
                    pairs.append((distance, i, track_id))
        ids: list[str | None] = [None] * len(anchors)
        taken: set[str] = set()
        for _, i, track_id in sorted(pairs):
            if ids[i] is None and track_id not in taken:
                ids[i] = track_id
                taken.add(track_id)
        out: list[str] = []
        for i, (x, y) in enumerate(anchors):
            matched = ids[i]
            if matched is None:
                matched = str(self.next_id)
                self.next_id += 1
            self.tracks[matched] = _Track(x, y, ts)
            out.append(matched)
        return out
