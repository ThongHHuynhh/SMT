"""Keep the same id for the same person from frame to frame.

Greedy nearest-neighbour on one anchor point per person: closest pairs first, a
pair only if the anchor moved no faster than ``max_speed`` (shares of the frame
per second). Unmatched people get a new id; ids not seen for ``forget_s`` are
dropped. Enough for a few well-separated people (a workstation, a shop aisle);
crowds and objects that cross need ``BoxTracker`` (ByteTrack), below.
"""

import math
from dataclasses import dataclass, field

import numpy as np

_MIN_DT = 1 / 30  # two frames close in time may still move one frame's worth
_PIXELS = 1000.0  # boxes are shares of the frame; ByteTrack sees them on a 1000 px frame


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


class BoxTracker:
    """ByteTrack (Roboflow ``trackers``, Apache-2.0) on boxes of one kind of object.

    Matches boxes by overlap with each track's predicted box (a Kalman filter), sure boxes
    first, then weaker ones, so an object keeps its id when it crosses another or its score
    dips for a moment. Needs the detector to look often enough that a moving object's boxes
    overlap from one look to the next (about 5 per second or more for objects carried by
    hand). A new object gets an id from its second box in a row; before that its boxes get
    none. Ids are this tracker's own, counting up from ``next_id``.
    """

    def __init__(self, forget_s: float, new_track_score: float, next_id: int = 1) -> None:
        try:
            from trackers import ByteTrackTracker
        except ImportError as exc:
            raise RuntimeError("the ByteTrack tracker needs the trackers package: run "
                               "`uv sync --extra ml`") from exc
        # The buffer is counted in 30 fps frames; with timestamps it becomes forget_s seconds.
        self._tracker = ByteTrackTracker(
            lost_track_buffer=max(1, round(forget_s * 30)), frame_rate=30.0,
            track_activation_threshold=new_track_score,
            high_conf_det_threshold=new_track_score, minimum_consecutive_frames=2,
            minimum_iou_threshold=0.1)
        self._ids: dict[int, str] = {}  # ByteTrack id -> ours
        self.next_id = next_id

    def update(self, ts: float, boxes: list[tuple[float, float, float, float]],
               scores: list[float | None]) -> list[str | None]:
        """Track ids for ``boxes`` seen at ``ts``, in the same order; None for a box of an
        object not confirmed yet. A score of None counts as fully sure."""
        import supervision as sv

        if not boxes:
            xyxy = np.empty((0, 4), dtype=np.float64)
        else:  # the Kalman noise defaults are tuned for pixels, so boxes go in as pixels
            xyxy = np.asarray(boxes, dtype=np.float64) * _PIXELS
        confidence = np.asarray([1.0 if s is None else s for s in scores], dtype=np.float64)
        detections = sv.Detections(xyxy=xyxy, confidence=confidence,
                                   data={"index": np.arange(len(boxes))})
        tracked = self._tracker.update(detections, timestamp=ts)
        out: list[str | None] = [None] * len(boxes)
        indices = tracked.data.get("index", np.empty(0, dtype=int))
        raw_ids = tracked.tracker_id if tracked.tracker_id is not None else ()
        for index, raw in zip(indices, raw_ids, strict=True):
            if raw < 0:
                continue
            ours = self._ids.get(int(raw))
            if ours is None:
                ours = self._ids[int(raw)] = str(self.next_id)
                self.next_id += 1
            out[int(index)] = ours
        live = {t.tracker_id for t in self._tracker.tracks}
        self._ids = {k: v for k, v in self._ids.items() if k in live}
        return out
