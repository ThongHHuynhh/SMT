"""Objects by name. ``inference.detect`` is the function block: every detector model gives
boxes for the typed object names, so swapping the model is changing its Model setting.
``select.detection_points`` turns boxes into tracked points, so the zone node counts
objects the same way it counts hands.

Each tick the detector looks at the frames that are new since its last tick, at most
``fps`` per second. Boxes are shares of the full camera frame, also after a crop.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

from app.logic.tracking import BoxTracker, CentroidTracker
from app.models.cache import cached
from app.models.catalog import ModelEntry, default_catalog
from app.models.detect import Detector, box_to_camera
from app.nodes.pose import TrackState, due_frames
from app.platform.context import NodeContext
from app.platform.registry import Port, Stage, node
from app.platform.types import (
    Clip,
    Detection,
    DetectionFrame,
    Detections,
    PointFrame,
    Points,
    PortType,
    TrackedPoint,
)

DETECTIONS = PortType.DETECTIONS
# Score below which a box is dropped, per model, when the node leaves it empty. Starting
# points from each model's examples; the desk benchmark (vi bench-detect) tunes them.
DEFAULT_THRESHOLD = {"owlv2": 0.2, "grounding-dino-tiny": 0.3, "florence2-base": 0.0,
                     "yoloe-26s": 0.25, "yoloe-26m": 0.25}
YOLOE_MODELS = ("yoloe-26s", "yoloe-26m")


def _check_label(value: str) -> str:
    """Spaces collapsed and trailing dots dropped (Grounding DINO ends each name with one)."""
    value = " ".join(value.split()).rstrip(". ")
    if (not value or len(value) > 60 or not value.isprintable() or ":" in value
            or not any(ch.isalnum() for ch in value)):
        raise ValueError("an object name is 1-60 printable characters with a letter or "
                         "digit, no ':'")
    return value


class DetectParams(BaseModel):
    model: str = default_catalog.model_field(
        "detect", "owlv2", "Open-vocabulary detector: finds the objects named in Prompts.")
    prompts: list[str] = Field(
        default_factory=lambda: ["glasses"], min_length=1, max_length=16,
        description="Object names to find, e.g. glasses, glasses case. Short nouns work best.")
    threshold: float | None = Field(
        default=None, ge=0.01, le=0.99,
        description="Boxes scoring below this are dropped. Empty: the model's default "
                    "(OWLv2 0.2, Grounding DINO 0.3, YOLOE 0.25). Florence-2 gives no "
                    "scores.")
    fps: float = Field(default=2.0, ge=0.2, le=15,
                       description="Frames looked at per second at most.")
    image_size: int = Field(default=640, ge=320, le=1920, multiple_of=32, description=(
        "YOLOE only: pixels of the longest side the model looks at. Larger finds smaller "
        "objects and is slower."))
    device: Literal["auto", "cuda", "cpu"] = Field(default="auto",
                                                   description="auto uses the GPU if present.")

    @field_validator("model")
    @classmethod
    def _known_model(cls, value: str) -> str:
        return default_catalog.check("detect", value)

    @field_validator("prompts")
    @classmethod
    def _clean_prompts(cls, value: list[str]) -> list[str]:
        cleaned = [_check_label(v) for v in value]
        if len({v.lower() for v in cleaned}) != len(cleaned):
            raise ValueError("object names must be different")
        return cleaned


def load_detector(name: str, device: str, image_size: int = 640) -> Detector:
    """A fresh, uncached detector (benchmarks load and free one model at a time)."""
    if name in YOLOE_MODELS:
        from app.models.detect.yoloe import load_yoloe

        return load_yoloe(name, device, image_size)
    from app.models.detect import hf

    classes: dict[str, Callable[..., Detector]] = {
        "owlv2": hf.Owlv2Detector, "grounding-dino-tiny": hf.GroundingDinoDetector,
        "florence2-base": hf.Florence2Detector}
    return classes[name](device=device)


class _OneAtATime:
    """A cached detector shared by a file run and the live runner: one frame at a time."""

    def __init__(self, detector: Detector) -> None:
        self._detector, self._lock = detector, threading.Lock()
        self.model_id = detector.model_id

    def detect(self, image: np.ndarray, prompts: list[str], threshold: float) -> list[Detection]:
        with self._lock:
            return self._detector.detect(image, prompts, threshold)


def _builder(name: str) -> Callable[[DetectParams], Detector]:
    def build(params: DetectParams) -> Detector:
        if name in YOLOE_MODELS:  # the image size changes the boxes, so it is in the key
            return cached(("detect", name, params.device, params.image_size),
                          lambda: _OneAtATime(load_detector(name, params.device,
                                                            params.image_size)))
        return cached(("detect", name, params.device),
                      lambda: _OneAtATime(load_detector(name, params.device)))
    return build


for _id, _title, _licence, _source in (
        ("owlv2", "OWLv2 base (Google)", "Apache-2.0",
         "https://huggingface.co/google/owlv2-base-patch16-ensemble (pinned revision)"),
        ("grounding-dino-tiny", "Grounding DINO tiny (IDEA Research)", "Apache-2.0",
         "https://huggingface.co/IDEA-Research/grounding-dino-tiny (pinned revision)"),
        ("florence2-base", "Florence-2 base (Microsoft)", "MIT",
         "https://huggingface.co/florence-community/Florence-2-base (transformers "
         "conversion of microsoft/Florence-2-base; pinned revision)")):
    default_catalog.register(ModelEntry(
        id=_id, function="detect", title=_title, build=_builder(_id), licence=_licence,
        source=_source, extra="ml", requires=("torch", "transformers"),
        settings=("prompts", "threshold", "fps", "device"),
        notes="no scores; every box counts" if _id == "florence2-base" else ""))
for _id, _title, _notes in (
        ("yoloe-26s", "YOLOE-26 small, real time (Ultralytics)",
         "real time on a laptop GPU; AGPL-3.0: internal use, a closed product needs an "
         "Ultralytics licence"),
        ("yoloe-26m", "YOLOE-26 medium (Ultralytics)",
         "more accurate than small, about twice as slow; AGPL-3.0 as small")):
    default_catalog.register(ModelEntry(
        id=_id, function="detect", title=_title, build=_builder(_id), licence="AGPL-3.0",
        source="https://github.com/ultralytics/assets/releases/tag/v8.4.0 "
               f"({_id}-seg.pt + mobileclip2_b.ts, pinned SHA-256)",
        extra="yoloe", requires=("torch", "ultralytics", "clip"),
        settings=("prompts", "threshold", "fps", "image_size", "device"), notes=_notes))


@node("inference.detect", stage=Stage.INFERENCE, title="Find objects", params=DetectParams,
      state=lambda params: TrackState(), inputs=(Port("clip", PortType.CLIP),),
      outputs=(Port("detections", DETECTIONS,
                    description="Boxes of the named objects per frame looked at."),))
def detect(ctx: NodeContext, inputs: dict, params: DetectParams) -> dict:
    """Boxes of objects named in text, from the chosen open-vocabulary model.

    Every model gives the same output, so changing Model keeps wires and settings.
    Needs `uv sync --extra ml`. Model files download on first use.
    """
    detector = default_catalog.get("detect", params.model).build(params)
    threshold = (params.threshold if params.threshold is not None
                 else DEFAULT_THRESHOLD[params.model])
    clip: Clip = inputs["clip"]
    state: TrackState = ctx.state
    if state.last_end is not None and clip.t_end < state.last_end:
        state.last_ts = None  # the source restarted (a looping file, a reconnected camera)
    state.last_end = clip.t_end
    frames = []
    for i in due_frames(clip.timestamps, state.last_ts, params.fps):
        found = detector.detect(clip.frames[i], params.prompts, threshold)
        boxes = tuple(Detection(d.label, d.score, box_to_camera(d.box, clip.region))
                      for d in found)
        frames.append(DetectionFrame(float(clip.timestamps[i]), boxes))
        state.last_ts = float(clip.timestamps[i])
    return {"detections": Detections(clip.camera_id, detector.model_id, tuple(frames))}


# --- boxes to points ----------------------------------------------------------------


class DetectionPointsParams(BaseModel):
    labels: list[str] = Field(default_factory=list, max_length=16,
                              description="Object names to keep. Empty keeps all.")
    anchor: Literal["centre", "bottom"] = Field(
        default="centre", description="centre: box middle; bottom: middle of the bottom edge "
                                      "(where an object stands on a table or floor).")
    min_score: float = Field(default=0.0, ge=0, le=1,
                             description="Boxes scoring below this are ignored.")
    tracker: Literal["simple", "bytetrack"] = Field(default="simple", description=(
        "simple: nearest point, fine for a few objects apart. bytetrack: matches boxes by "
        "overlap with a motion forecast, keeps ids when objects cross; needs Find objects "
        "at 5 fps or more for moving objects."))
    max_speed: float = Field(default=1.5, gt=0, le=20, description=(
        "simple tracker: fastest an object moves, in frame widths per second."))
    forget_s: float = Field(default=1.0, gt=0, le=30,
                            description="An object unseen this long gets a new id.")
    new_track_score: float = Field(default=0.0, ge=0, le=1, description=(
        "bytetrack: boxes at least this sure may start a new id; weaker ones only keep an "
        "existing id. 0: every box may start one."))

    @field_validator("labels")
    @classmethod
    def _clean_labels(cls, value: list[str]) -> list[str]:
        return [_check_label(v) for v in value]


@dataclass(slots=True)
class DetectionPointsState:
    trackers: dict[str, CentroidTracker | BoxTracker] = field(default_factory=dict)
    last_ts: float | None = None
    next_ids: dict[str, int] = field(default_factory=dict)


def _anchor(box: tuple[float, float, float, float], anchor: str) -> tuple[float, float]:
    x0, y0, x1, y1 = box
    return ((x0 + x1) / 2, y1 if anchor == "bottom" else (y0 + y1) / 2)


@node("select.detection_points", stage=Stage.LOGIC, title="Points from objects",
      params=DetectionPointsParams, state=lambda params: DetectionPointsState(),
      inputs=(Port("detections", DETECTIONS),),
      outputs=(Port("points", PortType.POINTS,
                    description="object:<name> per box, with a track id per object."),))
def detection_points(ctx: NodeContext, inputs: dict, params: DetectionPointsParams) -> dict:
    """One tracked point per object box, so zones count objects like they count hands."""
    detections: Detections = inputs["detections"]
    state: DetectionPointsState = ctx.state
    keep = {label.lower() for label in params.labels}
    frames = []
    for frame in detections.frames:
        if state.last_ts is not None and frame.ts < state.last_ts:  # source restarted
            for label, tracker in state.trackers.items():  # ids keep counting up
                state.next_ids[label] = tracker.next_id
            state.trackers = {}
        state.last_ts = frame.ts
        by_label: dict[str, list[Detection]] = {}
        for box in frame.boxes:
            if keep and box.label.lower() not in keep:
                continue
            if box.score is not None and box.score < params.min_score:
                continue
            by_label.setdefault(box.label, []).append(box)
        points: list[TrackedPoint] = []
        if params.tracker == "bytetrack":  # every known label, so unseen objects age out
            for label in state.trackers:
                by_label.setdefault(label, [])
        for label, boxes in by_label.items():
            found = state.trackers.get(label)
            if found is not None:
                tracker = found
            else:
                next_id = state.next_ids.get(label, 1)
                tracker = state.trackers[label] = (
                    BoxTracker(params.forget_s, params.new_track_score, next_id=next_id)
                    if params.tracker == "bytetrack"
                    else CentroidTracker(params.max_speed, params.forget_s, next_id=next_id))
            anchors = [_anchor(b.box, params.anchor) for b in boxes]
            ids: list[str | None]
            if isinstance(tracker, BoxTracker):
                ids = tracker.update(frame.ts, [b.box for b in boxes], [b.score for b in boxes])
            else:
                ids = list(tracker.update(frame.ts, anchors))
            points += [TrackedPoint(f"object:{label}", f"{label}-{track_id}", x, y,
                                    1.0 if b.score is None else b.score, b.box)
                       for b, track_id, (x, y) in zip(boxes, ids, anchors, strict=True)
                       if track_id is not None]  # bytetrack: not confirmed yet
        frames.append(PointFrame(frame.ts, tuple(points)))
    return {"points": Points(detections.camera_id, tuple(frames))}
