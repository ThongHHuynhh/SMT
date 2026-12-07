"""Points and zones: turn keypoints into named, tracked points, and points into
zone enter, exit and dwell events. Domain-neutral: a hand at a workstation, a
person at a shop entrance. Logic lives in ``app.logic``; these are thin nodes."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from app.core.names import check_safe_name
from app.logic.contact import Contact
from app.logic.tracking import CentroidTracker
from app.logic.zones import Zone, ZoneChange, ZoneTracker, polygon_problem
from app.nodes.logic import SafeName
from app.platform.context import NodeContext
from app.platform.filters import check_pattern
from app.platform.registry import Port, Stage, node
from app.platform.types import (
    BODY_POINTS,
    Detections,
    Event,
    EventCategory,
    Person,
    PointFrame,
    Points,
    PortType,
    Poses,
    TrackedPoint,
)

Part = Literal["hand", "wrist", "person", "head"]
_WRISTS = {"left": BODY_POINTS.index("left_wrist"), "right": BODY_POINTS.index("right_wrist")}
_NOSE = BODY_POINTS.index("nose")
_TORSO = tuple(BODY_POINTS.index(n) for n in ("left_shoulder", "right_shoulder", "left_hip",
                                                "right_hip"))


class PosePointsParams(BaseModel):
    parts: list[Part] = Field(
        default_factory=lambda: list[Part](["hand"]), min_length=1,
        description="hand: centre of each hand; wrist: body wrists; person: body centre; "
                    "head: nose.")
    min_confidence: float = Field(default=0.3, ge=0, le=1,
                                  description="Keypoints below this are ignored.")
    max_speed: float = Field(default=1.5, gt=0, le=20,
                             description="Fastest a person moves, in frame widths per second.")
    forget_s: float = Field(default=1.0, gt=0, le=30,
                            description="A person unseen this long gets a new id.")


@dataclass(slots=True)
class PosePointsState:
    tracker: CentroidTracker
    last_ts: float | None = None


def _centre(points: np.ndarray | None, min_confidence: float) -> tuple[float, float, float] | None:
    if points is None:
        return None
    good = points[points[:, 2] >= min_confidence]
    if len(good) == 0:
        return None
    return float(good[:, 0].mean()), float(good[:, 1].mean()), float(good[:, 2].mean())


def _point(points: np.ndarray | None, index: int, min_confidence: float
           ) -> tuple[float, float, float] | None:
    if points is None or points[index, 2] < min_confidence:
        return None
    return float(points[index, 0]), float(points[index, 1]), float(points[index, 2])


def _anchor(person: Person, min_confidence: float) -> tuple[float, float, float] | None:
    """Where a person is, for tracking. The torso (shoulders and hips) when seen: steady,
    while head and leg points out of view flicker around the threshold and losing a hand
    would move a whole-body average. Then the whole body, then the hands."""
    if person.body is not None:
        torso = _centre(person.body[list(_TORSO)], min_confidence)
        if torso is not None:
            return torso
    body = _centre(person.body, min_confidence)
    if body is not None:
        return body
    hands = [h for h in (person.left_hand, person.right_hand) if h is not None]
    return _centre(np.concatenate(hands), min_confidence) if hands else None


@node("select.pose_points", stage=Stage.LOGIC, title="Points from pose", params=PosePointsParams,
      state=lambda params: PosePointsState(CentroidTracker(params.max_speed, params.forget_s)),
      inputs=(Port("pose", PortType.POSE),),
      outputs=(Port("points", PortType.POINTS,
                    description="hand:left, hand:right, wrist:*, person, head, with a track id "
                                "per person."),))
def pose_points(ctx: NodeContext, inputs: dict, params: PosePointsParams) -> dict:
    """Named points from body and hand keypoints, with a track id per person."""
    pose: Poses = inputs["pose"]
    state: PosePointsState = ctx.state
    frames = []
    for frame in pose.frames:
        if state.last_ts is not None and frame.ts < state.last_ts:  # source restarted
            # New tracks, but ids keep counting up so they never repeat earlier ones.
            next_id = state.tracker.next_id
            state.tracker = CentroidTracker(params.max_speed, params.forget_s, next_id=next_id)
        state.last_ts = frame.ts
        people = []
        for person in frame.people:
            anchor = _anchor(person, params.min_confidence)
            if anchor is not None:
                people.append((person, anchor))
        ids = state.tracker.update(frame.ts, [(a[0], a[1]) for _, a in people])
        points: list[TrackedPoint] = []
        for (person, _), track_id in zip(people, ids, strict=True):
            found: list[tuple[str, tuple[float, float, float] | None]] = []
            if "hand" in params.parts:
                found += [("hand:left", _centre(person.left_hand, params.min_confidence)),
                          ("hand:right", _centre(person.right_hand, params.min_confidence))]
            if "wrist" in params.parts:
                found += [(f"wrist:{side}", _point(person.body, i, params.min_confidence))
                          for side, i in _WRISTS.items()]
            if "person" in params.parts:
                found.append(("person", _centre(person.body, params.min_confidence)))
            if "head" in params.parts:
                found.append(("head", _point(person.body, _NOSE, params.min_confidence)))
            points += [TrackedPoint(subject, track_id, *xyc) for subject, xyc in found if xyc]
        frames.append(PointFrame(frame.ts, tuple(points)))
    return {"points": Points(pose.camera_id, tuple(frames))}


class ZoneSpec(BaseModel):
    id: str = Field(description="Name used in events, e.g. tray or entrance.")
    polygon: list[tuple[float, float]] = Field(
        min_length=3, max_length=64, description="Corners as shares of the camera frame.")

    @field_validator("id")
    @classmethod
    def _safe_id(cls, value: str) -> str:
        return check_safe_name(value)

    @field_validator("polygon")
    @classmethod
    def _in_frame(cls, polygon: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in polygon):
            raise ValueError("corners must be shares of the frame, 0 to 1")
        problem = polygon_problem(tuple(polygon))
        if problem:
            raise ValueError(problem)
        return polygon


class ZonesParams(BaseModel):
    zones: list[ZoneSpec] = Field(default_factory=list, max_length=32,
                                  description="Areas to watch.",
                                  json_schema_extra={"x-widget": "zones"})
    subject: str = Field(default="hand:*",
                         description="Which points count, e.g. hand:*, person (* and ?).")
    margin: float = Field(default=0.02, ge=0, le=0.2,
                          description="Dead band around edges (share of the frame): a point "
                                      "must be this far in to enter and this far out to exit.")
    enter_frames: int = Field(default=2, ge=1, le=30,
                              description="Tracked frames inside before it counts as entered.")
    exit_frames: int = Field(default=2, ge=1, le=30,
                             description="Tracked frames outside before it counts as exited.")
    lost_s: float = Field(default=1.0, gt=0, le=60,
                          description="Not seen this long while inside counts as exited.")
    dwell_s: float | None = Field(default=None, gt=0, le=86400,
                                  description="Also report staying longer than this. Empty: off.")

    @field_validator("subject")
    @classmethod
    def _subject(cls, value: str) -> str:
        check_pattern(value, 128)
        return value

    @model_validator(mode="after")
    def _unique_ids(self) -> "ZonesParams":
        ids = [z.id for z in self.zones]
        if len(ids) != len(set(ids)):
            raise ValueError("zone ids must be unique")
        return self


def _zone_tracker(params: ZonesParams) -> ZoneTracker:
    zones = tuple(Zone(z.id, tuple(z.polygon)) for z in params.zones)
    return ZoneTracker(zones, params.subject, params.enter_frames, params.exit_frames,
                       params.lost_s, params.dwell_s, params.margin)


@dataclass(slots=True)
class ZonesState:
    tracker: ZoneTracker
    last_ts: float | None = None


_CATEGORY = {"entered": EventCategory.ZONE_ENTERED, "exited": EventCategory.ZONE_EXITED,
             "dwell": EventCategory.ZONE_DWELL}


def _event(change: ZoneChange, camera_id: str) -> Event:
    evidence: dict = {"x": round(change.x, 4), "y": round(change.y, 4)}
    if change.seconds is not None:
        evidence["seconds"] = round(change.seconds, 3)
    if change.reason:
        evidence["reason"] = change.reason
    return Event(_CATEGORY[change.kind], change.ts, camera_id, score=round(change.confidence, 3),
                 subject=change.subject, track_id=change.track_id, zone_id=change.zone_id,
                 evidence=evidence)


@node("logic.zones", stage=Stage.LOGIC, title="Zones", params=ZonesParams,
      state=lambda params: ZonesState(_zone_tracker(params)),
      inputs=(Port("points", PortType.POINTS),),
      outputs=(Port("events", PortType.EVENTS,
                    description="zone_entered, zone_exited, zone_dwell with subject, track "
                                "and zone."),))
def zones(ctx: NodeContext, inputs: dict, params: ZonesParams) -> dict:
    """Enter, exit and dwell events when points move in and out of drawn areas."""
    points: Points = inputs["points"]
    state: ZonesState = ctx.state
    # One list per source run, each oldest first: a restart's closing exits come before
    # the restarted source's events even though their times are larger.
    runs: list[list[ZoneChange]] = [[]]
    for frame in points.frames:
        if state.last_ts is not None and frame.ts < state.last_ts:  # source restarted
            runs[-1] += state.tracker.close_all("source_restart")
            runs.append([])
            state.tracker = _zone_tracker(params)
        state.last_ts = frame.ts
        runs[-1] += state.tracker.update(frame.ts, frame.points)
    return {"events": [_event(c, points.camera_id)
                       for run in runs for c in sorted(run, key=lambda c: c.ts)]}


# --- contact -----------------------------------------------------------------------------

class ContactParams(BaseModel):
    subject: str = Field(default="hand:*", min_length=1, max_length=128,
                         description="Points that touch, e.g. hand:* (pattern).")
    labels: list[str] = Field(default_factory=list, max_length=32,
                              description="Object names that may not be touched. Empty: all.")
    margin: float = Field(default=0.02, ge=0, le=0.5,
                          description="Grow each box by this share of the frame.")
    min_frames: int = Field(default=2, ge=1, le=30,
                            description="Frames in a row before touching starts or ends.")
    hold_s: float = Field(default=1.0, gt=0, le=10,
                          description="Use object boxes up to this old (the detector samples "
                                      "fewer frames).")
    name: SafeName = Field(default="contact", description="Action name in its events.")

    @field_validator("subject")
    @classmethod
    def _subject(cls, value: str) -> str:
        check_pattern(value, 128)
        return value


@dataclass(slots=True)
class ContactState:
    contact: Contact
    last_ts: float | None = None


def _contact(params: ContactParams) -> Contact:
    return Contact(params.subject, tuple(params.labels), params.margin, params.min_frames,
                   params.hold_s)


@node("logic.contact", stage=Stage.LOGIC, title="Touch", params=ContactParams,
      state=lambda p: ContactState(_contact(p)), every_tick=True,
      inputs=(Port("points", PortType.POINTS, description="Points that touch, e.g. hands."),
              Port("detections", PortType.DETECTIONS, required=False,
                   description="Object boxes that may be touched.")),
      outputs=(Port("events", PortType.EVENTS,
                    description="touched and released, with zone object:<name>."),))
def contact(ctx: NodeContext, inputs: dict, params: ContactParams) -> dict:
    """Touched when a point (a hand) stays inside an object's box, e.g. a hot plate."""
    state: ContactState = ctx.state
    if state.last_ts is not None and ctx.tick_ts < state.last_ts:  # source restarted
        state.contact = _contact(params)
    state.last_ts = ctx.tick_ts
    detections: Detections | None = inputs.get("detections")
    if detections is not None:
        state.contact.add_boxes(detections.frames)
    points: Points | None = inputs.get("points")
    if points is None:
        return {"events": []}
    kinds = {"touched": EventCategory.TOUCHED, "released": EventCategory.RELEASED}
    return {"events": [Event(kinds[c.kind], c.ts, points.camera_id, subject=c.subject,
                             track_id=c.track_id, zone_id=f"object:{c.label}"[:64],
                             observed_action=params.name, evidence={"object": c.label})
                       for c in state.contact.feed(points)]}
