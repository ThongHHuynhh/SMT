"""Hand and body tracking. ``inference.pose`` is the function block: every pose model
outputs ``pose`` in one shared keypoint layout (COCO 17 body points, 21 points per
hand), so swapping the model is changing its Model setting. The per-model nodes
``model.mediapipe_pose`` and ``model.rtmw`` are deprecated and kept so old graphs run.

Each tick, a node tracks the frames that are new since its last tick, at most
``fps`` per second, so overlapping windows are never tracked twice. Keypoints are
shares of the full camera frame, also after a crop.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

from app.models.cache import cached
from app.models.catalog import ModelEntry, default_catalog
from app.models.pose import PoseEstimator, person_to_camera
from app.platform.context import NodeContext
from app.platform.registry import Port, Stage, node
from app.platform.types import Clip, PortType, PoseFrame, Poses

CLIP_IN = (Port("clip", PortType.CLIP),)
POSE_OUT = (Port("pose", PortType.POSE,
                 description="People with body and hand keypoints, per tracked frame."),)
_TOLERANCE_S = 1e-6  # float error only (0.3 - 0.2 is 0.0999...), so the cap holds


@dataclass(slots=True)
class TrackState:
    last_ts: float | None = None  # time of the last tracked frame
    last_end: float | None = None  # end of the last clip seen, to spot a restarted source


def due_frames(timestamps: np.ndarray, last_ts: float | None, fps: float) -> list[int]:
    """Indexes of frames to track: newer than ``last_ts``, at least 1/fps apart."""
    picked: list[int] = []
    previous = last_ts
    for i, ts in enumerate(timestamps):
        if previous is None or (ts > previous and ts >= previous + 1.0 / fps - _TOLERANCE_S):
            picked.append(i)
            previous = float(ts)
    return picked


def _track(ctx: NodeContext, clip: Clip, estimator: PoseEstimator, fps: float) -> dict:
    state: TrackState = ctx.state
    if state.last_end is not None and clip.t_end < state.last_end:
        state.last_ts = None  # the source restarted (a looping file, a reconnected camera)
    state.last_end = clip.t_end
    frames = []
    for i in due_frames(clip.timestamps, state.last_ts, fps):
        people = estimator.estimate(clip.frames[i])
        frames.append(PoseFrame(float(clip.timestamps[i]),
                                tuple(person_to_camera(p, clip.region) for p in people)))
        state.last_ts = float(clip.timestamps[i])
    return {"pose": Poses(clip.camera_id, estimator.model_id, tuple(frames))}


def _fps() -> float:
    return Field(default=10.0, ge=0.5, le=30, description="Frames tracked per second at most.")


class MediaPipeParams(BaseModel):
    hands: int = Field(default=2, ge=1, le=8, description="Most hands to find per frame.")
    body: Literal["off", "lite", "full", "heavy"] = Field(
        default="full", description="Body model size; off tracks hands only.")
    people: int = Field(default=1, ge=1, le=8, description="Most bodies to find per frame.")
    min_confidence: float = Field(default=0.5, ge=0.1, le=0.95,
                                  description="Detections below this are dropped.")
    fps: float = _fps()


@node("model.mediapipe_pose", stage=Stage.INFERENCE, title="Hands + body (MediaPipe)",
      params=MediaPipeParams, state=lambda params: TrackState(), inputs=CLIP_IN,
      outputs=POSE_OUT, deprecated=True,
      description="Replaced by Hands + body (inference.pose), Model: MediaPipe.")
def mediapipe_pose(ctx: NodeContext, inputs: dict, params: MediaPipeParams) -> dict:
    """Google MediaPipe hand and body landmarks on the CPU (Apache-2.0).

    Good hands at close range; the body model needs most of the body in view.
    Needs `uv sync --extra pose`. Model files download on first use.
    """
    from app.models.pose.mediapipe_pose import MediaPipePose

    key = ("mediapipe_pose", params.hands, params.body, params.people, params.min_confidence)
    estimator = cached(key, lambda: MediaPipePose(hands=params.hands, people=params.people,
                                                  body=params.body,
                                                  min_confidence=params.min_confidence))
    return _track(ctx, inputs["clip"], estimator, params.fps)


class RtmwParams(BaseModel):
    mode: Literal["lightweight", "balanced", "performance"] = Field(
        default="balanced", description="Bigger is more accurate and slower.")
    device: Literal["auto", "cuda", "cpu"] = Field(default="auto",
                                                   description="auto uses the GPU if present.")
    min_confidence: float = Field(default=0.3, ge=0.05, le=0.95,
                                  description="A hand or body below this counts as not seen.")
    fps: float = _fps()


@node("model.rtmw", stage=Stage.INFERENCE, title="Hands + body (RTMW)",
      params=RtmwParams, state=lambda params: TrackState(), inputs=CLIP_IN, outputs=POSE_OUT,
      deprecated=True, description="Replaced by Hands + body (inference.pose), Model: RTMW.")
def rtmw(ctx: NodeContext, inputs: dict, params: RtmwParams) -> dict:
    """OpenMMLab RTMW whole-body pose with a YOLOX person detector (Apache-2.0 code).

    Finds people first, then body and both hands per person; works with half the
    body out of view. Needs `uv sync --extra pose` (GPU: also `--extra ml`).
    """
    from app.models.pose.rtmw import Rtmw

    key = ("rtmw", params.mode, params.device, params.min_confidence)
    estimator = cached(key, lambda: Rtmw(mode=params.mode, device=params.device,
                                         min_confidence=params.min_confidence))
    return _track(ctx, inputs["clip"], estimator, params.fps)


# --- Function block -----------------------------------------------------------------

Builder = Callable[["PoseParams"], PoseEstimator]
Body = Literal["off", "lite", "full", "heavy"]
RtmwMode = Literal["lightweight", "balanced", "performance"]
MEDIAPIPE_CONFIDENCE = 0.5  # the defaults of the per-model nodes, kept as model defaults
RTMW_CONFIDENCE = 0.3


class PoseParams(BaseModel):
    model: str = default_catalog.model_field(
        "pose", "rtmw-balanced",
        "MediaPipe runs on the CPU; RTMW finds people first and runs on the GPU.")
    device: Literal["auto", "cuda", "cpu"] = Field(
        default="auto", description="RTMW only (MediaPipe is CPU only). auto uses the GPU.")
    min_confidence: float | None = Field(
        default=None, ge=0.05, le=0.95,
        description="A hand or body below this counts as not seen. Empty: the model's "
                    f"default (MediaPipe {MEDIAPIPE_CONFIDENCE}, RTMW {RTMW_CONFIDENCE}).")
    people: int = Field(default=1, ge=1, le=8,
                        description="MediaPipe only: most bodies per frame. RTMW finds everyone.")
    hands: int = Field(default=2, ge=1, le=8, description="MediaPipe only: most hands per frame.")
    fps: float = _fps()

    @field_validator("model")
    @classmethod
    def _known_model(cls, value: str) -> str:
        return default_catalog.check("pose", value)


def _mediapipe(body: Body) -> Builder:
    def build(params: PoseParams) -> PoseEstimator:
        from app.models.pose.mediapipe_pose import MediaPipePose

        hands, people = params.hands, params.people
        confidence = (MEDIAPIPE_CONFIDENCE if params.min_confidence is None
                      else params.min_confidence)
        # Same cache key as model.mediapipe_pose, so both share one loaded model.
        return cached(("mediapipe_pose", hands, body, people, confidence),
                      lambda: MediaPipePose(hands=hands, people=people, body=body,
                                            min_confidence=confidence))
    return build


def _rtmw(mode: RtmwMode) -> Builder:
    def build(params: PoseParams) -> PoseEstimator:
        from app.models.pose.rtmw import Rtmw

        confidence = RTMW_CONFIDENCE if params.min_confidence is None else params.min_confidence
        return cached(("rtmw", mode, params.device, confidence),
                      lambda: Rtmw(mode=mode, device=params.device, min_confidence=confidence))
    return build


_MEDIAPIPE_MODELS: tuple[tuple[str, str, Body], ...] = (
    ("mediapipe-hands", "MediaPipe, hands only (CPU)", "off"),
    ("mediapipe-lite", "MediaPipe, body lite (CPU)", "lite"),
    ("mediapipe-full", "MediaPipe, body full (CPU)", "full"),
    ("mediapipe-heavy", "MediaPipe, body heavy (CPU)", "heavy"))
_RTMW_MODELS: tuple[tuple[str, str, RtmwMode], ...] = (
    ("rtmw-lightweight", "RTMW lightweight", "lightweight"),
    ("rtmw-balanced", "RTMW balanced", "balanced"),
    ("rtmw-performance", "RTMW performance", "performance"))
for _id, _title, _body in _MEDIAPIPE_MODELS:
    default_catalog.register(ModelEntry(
        id=_id, function="pose", title=_title, build=_mediapipe(_body),
        licence="Apache-2.0", source="https://github.com/google-ai-edge/mediapipe",
        extra="pose", requires=("mediapipe",),
        settings=("min_confidence", "people", "hands", "fps")))
for _id, _title, _mode in _RTMW_MODELS:
    default_catalog.register(ModelEntry(
        id=_id, function="pose", title=_title, build=_rtmw(_mode),
        licence="Apache-2.0 code; training data (Cocktail14) not checked for commercial use",
        source="https://github.com/open-mmlab/mmpose (via https://github.com/Tau-J/rtmlib)",
        extra="pose", requires=("rtmlib", "onnxruntime"),
        settings=("device", "min_confidence", "fps")))


@node("inference.pose", stage=Stage.INFERENCE, title="Hands + body", params=PoseParams,
      state=lambda params: TrackState(), inputs=CLIP_IN, outputs=POSE_OUT)
def pose(ctx: NodeContext, inputs: dict, params: PoseParams) -> dict:
    """Hand and body keypoints from the chosen model (MediaPipe on the CPU, RTMW on the GPU).

    Every model gives the same keypoint layout, so changing Model keeps wires and
    settings. Needs `uv sync --extra pose` (RTMW on the GPU: also `--extra ml`).
    """
    estimator = default_catalog.get("pose", params.model).build(params)
    return _track(ctx, inputs["clip"], estimator, params.fps)
