"""Video nodes: read a time window from a camera buffer, crop it, detect motion."""

import cv2
import numpy as np
from pydantic import BaseModel, Field, model_validator

from app.platform.context import NodeContext, NodeSkip
from app.platform.registry import Port, Stage, node
from app.platform.types import Clip, PortType, Signal


class WindowParams(BaseModel):
    camera_id: str = Field(default="cam0", description="Camera whose buffer to read.")
    seconds: float = Field(default=2.0, gt=0, le=30, description="Window length.")
    sample_fps: float | None = Field(default=8.0, gt=0, le=120,
                                     description="Thin frames to this rate. Empty keeps all.")
    min_coverage: float = Field(default=0.9, ge=0, le=1,
                                description="Skip until this share of the window has frames.")


@node("input.window", stage=Stage.INPUT, title="Camera window", params=WindowParams,
      outputs=(Port("clip", PortType.CLIP, description="Frames ending at the tick time."),))
def window(ctx: NodeContext, inputs: dict, params: WindowParams) -> dict:
    """The last N seconds of frames from one camera."""
    reader = ctx.services.frames.get(params.camera_id)
    if reader is None:
        raise RuntimeError(f"no camera {params.camera_id!r} in this runtime")
    if params.seconds > reader.max_seconds:
        raise RuntimeError(f"window of {params.seconds}s is longer than the "
                           f"{reader.max_seconds}s frame buffer")
    clip = reader.window(params.seconds, end_ts=ctx.tick_ts, sample_fps=params.sample_fps)
    if clip is None:
        raise NodeSkip("no frames yet")
    gaps = np.diff(clip.timestamps)
    period = max(1.0 / params.sample_fps if params.sample_fps else 0.0,
                 float(np.median(gaps)) if len(gaps) else 0.0)
    if len(gaps) and float(gaps.max()) > MAX_GAP_PERIODS * period:
        raise NodeSkip("gap in frames")
    if min(1.0, (clip.t_end - clip.t_start + period) / params.seconds) < params.min_coverage:
        raise NodeSkip("window not full yet")
    return {"clip": clip}


class MediaParams(WindowParams):
    video: str = Field(default="", pattern=r"^([0-9a-f]{12})?$",
                       description="Library video or picture this camera plays (pictures are "
                                   "stored as a short video of themselves).",
                       json_schema_extra={"x-widget": "video"})


@node("input.media", stage=Stage.INPUT, title="Video / image", params=MediaParams,
      outputs=(Port("clip", PortType.CLIP, description="Frames ending at the tick time."),))
def media(ctx: NodeContext, inputs: dict, params: MediaParams) -> dict:
    """A camera that plays a library video or picture on a loop, for testing a workflow.
    Its camera id is fed from that file wherever the workflow runs (editor, Live)."""
    if not params.video:
        raise RuntimeError("pick a video or picture")
    return window(ctx, inputs, params)


# A hole longer than this many frame periods means dropped frames; comparing across it is invalid.
MAX_GAP_PERIODS = 2.5


class RoiParams(BaseModel):
    x: float = Field(default=0.0, ge=0, lt=1, description="Left edge, share of width.")
    y: float = Field(default=0.0, ge=0, lt=1, description="Top edge, share of height.")
    width: float = Field(default=1.0, gt=0, le=1, description="Share of width.")
    height: float = Field(default=1.0, gt=0, le=1, description="Share of height.")

    @model_validator(mode="after")
    def _inside_frame(self) -> "RoiParams":
        if self.x + self.width > 1.0 + 1e-9 or self.y + self.height > 1.0 + 1e-9:
            raise ValueError("region must lie inside the frame")
        return self


@node("preprocess.roi_crop", stage=Stage.PREPROCESS, title="Crop region", params=RoiParams,
      inputs=(Port("clip", PortType.CLIP),), outputs=(Port("clip", PortType.CLIP),))
def roi_crop(ctx: NodeContext, inputs: dict, params: RoiParams) -> dict:
    """Keep one rectangle of every frame. Coordinates are shares of the frame size."""
    clip: Clip = inputs["clip"]
    height, width = clip.frames.shape[1:3]
    x0, y0 = int(params.x * width), int(params.y * height)
    x1 = max(x0 + 1, min(width, int((params.x + params.width) * width + 0.5)))
    y1 = max(y0 + 1, min(height, int((params.y + params.height) * height + 0.5)))
    rx, ry, rw, rh = clip.region  # crops of crops stay mapped onto the camera frame
    region = (rx + rw * x0 / width, ry + rh * y0 / height,
              rw * (x1 - x0) / width, rh * (y1 - y0) / height)
    return {"clip": Clip(clip.camera_id, clip.frames[:, y0:y1, x0:x1], clip.timestamps,
                         region, clip.session)}


class MotionParams(BaseModel):
    threshold: float = Field(default=8.0, ge=0, le=255,
                             description="Mean grey-level change that counts as motion.")
    max_side: int = Field(default=160, ge=16, le=1920,
                          description="Downscale frames to this size before comparing.")


@node("inference.motion", stage=Stage.INFERENCE, title="Motion", params=MotionParams,
      inputs=(Port("clip", PortType.CLIP),),
      outputs=(Port("motion", PortType.SIGNAL,
                    description="True when a frame-to-frame change passes the threshold."),))
def motion(ctx: NodeContext, inputs: dict, params: MotionParams) -> dict:
    """Frame-difference motion score over the clip. Classical, no model."""
    clip: Clip = inputs["clip"]
    if len(clip) < 2:
        raise NodeSkip("motion needs at least two frames")
    grey = [_small_grey(frame, params.max_side) for frame in clip.frames]
    score = max(float(np.mean(cv2.absdiff(a, b))) for a, b in zip(grey, grey[1:], strict=False))
    return {"motion": Signal(score >= params.threshold, score, clip.t_end, clip.camera_id)}


def _small_grey(image: np.ndarray, max_side: int) -> np.ndarray:
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = max_side / max(grey.shape)
    if scale < 1:
        grey = cv2.resize(grey, (max(1, round(grey.shape[1] * scale)),
                                 max(1, round(grey.shape[0] * scale))),
                          interpolation=cv2.INTER_AREA)
    return grey
