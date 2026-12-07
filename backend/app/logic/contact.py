"""Contact: a point (a hand) inside an object's box for a few frames counts as touching.

Boxes come from a detector that samples fewer frames than the pose model, so each point
frame is checked against the latest boxes no older than ``hold_s``. Boxes have no ids,
so touching is per (point, object name): any box with that name counts.
"""

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Literal

from app.platform.types import DetectionFrame, Points

Change = Literal["touched", "released"]


@dataclass(frozen=True, slots=True)
class ContactChange:
    kind: Change
    ts: float
    subject: str
    track_id: str | None
    label: str


@dataclass(slots=True)
class _Pair:
    inside: int = 0
    outside: int = 0
    touching: bool = False


@dataclass(slots=True)
class Contact:
    subject: str = "hand:*"  # pattern for point subjects
    labels: tuple[str, ...] = ()  # object names; empty: every name
    margin: float = 0.0  # grow each box by this share of the frame
    min_frames: int = 2  # frames in a row before touching starts or ends
    hold_s: float = 1.0  # use boxes up to this old
    _boxes: list[DetectionFrame] = field(default_factory=list)  # recent, oldest first
    _pairs: dict[tuple[str, str | None, str], _Pair] = field(default_factory=dict)
    _last_ts: float | None = None

    def add_boxes(self, frames: tuple[DetectionFrame, ...]) -> None:
        self._boxes = sorted([*self._boxes, *frames], key=lambda f: f.ts)

    def _boxes_at(self, ts: float) -> DetectionFrame | None:
        current = None
        for frame in self._boxes:
            if frame.ts > ts:
                break
            current = frame
        return current if current is not None and ts - current.ts <= self.hold_s else None

    def feed(self, points: Points) -> list[ContactChange]:
        out: list[ContactChange] = []
        for frame in points.frames:
            if self._last_ts is not None and frame.ts <= self._last_ts:
                continue  # each point frame once
            self._last_ts = frame.ts
            boxes = self._boxes_at(frame.ts)
            seen: set[tuple[str, str | None, str]] = set()
            for point in frame.points:
                if not fnmatchcase(point.subject, self.subject):
                    continue
                for detection in boxes.boxes if boxes is not None else ():
                    if self.labels and detection.label not in self.labels:
                        continue
                    x0, y0, x1, y1 = detection.box
                    m = self.margin
                    if x0 - m <= point.x <= x1 + m and y0 - m <= point.y <= y1 + m:
                        seen.add((point.subject, point.track_id, detection.label))
            for key in seen | set(self._pairs):
                pair = self._pairs.setdefault(key, _Pair())
                if key in seen:
                    pair.inside, pair.outside = pair.inside + 1, 0
                    if not pair.touching and pair.inside >= self.min_frames:
                        pair.touching = True
                        out.append(ContactChange("touched", frame.ts, *key))
                else:
                    pair.inside, pair.outside = 0, pair.outside + 1
                    if pair.touching and pair.outside >= self.min_frames:
                        pair.touching = False
                        out.append(ContactChange("released", frame.ts, *key))
                    elif not pair.touching and pair.outside >= self.min_frames:
                        del self._pairs[key]
        if self._last_ts is not None:  # boxes no point frame can still use
            self._boxes = [f for f in self._boxes if f.ts >= self._last_ts - self.hold_s]
        return out
