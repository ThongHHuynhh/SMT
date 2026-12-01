"""Hand and body tracking nodes. Every pose model outputs ``pose`` in one shared
keypoint layout (COCO 17 body points, 21 points per hand), so swapping the model
is replacing one node.

Each tick, a node tracks the frames that are new since its last tick, at most
``fps`` per second, so overlapping windows are never tracked twice. Keypoints are
shares of the full camera frame, also after a crop.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from app.models.cache import cached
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
      outputs=POSE_OUT)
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
      params=RtmwParams, state=lambda params: TrackState(), inputs=CLIP_IN, outputs=POSE_OUT)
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
