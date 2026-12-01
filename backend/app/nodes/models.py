"""Model nodes. One node per model; all video encoders output ``embedding``,
so swapping a model in a graph is replacing one node with another.

Models load on first use and stay cached per process (shared by every node and
run with the same settings). The first tick after a load is slow.
"""

from typing import Literal

from pydantic import BaseModel, Field

from app.models.cache import cached
from app.models.video_encoder import VideoEncoder
from app.platform.context import NodeContext
from app.platform.registry import Port, Stage, node
from app.platform.types import Clip, Embedding, PortType

CLIP_IN = (Port("clip", PortType.CLIP),)
EMBEDDING_OUT = (Port("embedding", PortType.EMBEDDING,
                      description="Unit vector for the clip, tagged with the model settings."),)


def _embed(encoder: VideoEncoder, clip: Clip) -> dict:
    vector = encoder.encode([clip.frames])[0]
    return {"embedding": Embedding(vector, encoder.encoder_id, clip.t_start, clip.t_end,
                                   clip.camera_id)}


class VJepa2Params(BaseModel):
    checkpoint: Literal["vitl", "vith", "vitg"] = Field(
        default="vitl", description="Model size: vitl 0.3B (1.3 GB), vith 0.6B, vitg 1B.")
    device: Literal["auto", "cuda", "cpu"] = Field(default="auto",
                                                   description="auto uses the GPU if present.")
    precision: Literal["fp16", "bf16", "fp32"] = Field(
        default="fp16", description="Lower precision uses less GPU memory.")
    frames: int = Field(default=16, ge=2, le=64,
                        description="Frames the model sees per clip (resampled evenly).")


@node("model.vjepa2", stage=Stage.INFERENCE, title="V-JEPA 2 (video model)",
      params=VJepa2Params, inputs=CLIP_IN, outputs=EMBEDDING_OUT)
def vjepa2(ctx: NodeContext, inputs: dict, params: VJepa2Params) -> dict:
    """Meta V-JEPA 2 video encoder (MIT licence). Needs `uv sync --extra ml`."""
    from app.models.video_encoder.vjepa2 import VJepa2Encoder

    key = ("vjepa2", params.checkpoint, params.device, params.precision, params.frames)
    encoder = cached(key, lambda: VJepa2Encoder(params.checkpoint, device=params.device,
                                                precision=params.precision,
                                                frames=params.frames))
    return _embed(encoder, inputs["clip"])


class BaselineParams(BaseModel):
    size: int = Field(default=96, ge=32, le=256, multiple_of=4,
                      description="Frames are resized to size x size (multiple of 4).")


@node("model.color_motion_baseline", stage=Stage.INFERENCE, title="Colour + motion baseline",
      params=BaselineParams, inputs=CLIP_IN, outputs=EMBEDDING_OUT)
def color_motion_baseline(ctx: NodeContext, inputs: dict, params: BaselineParams) -> dict:
    """Classical colour and motion statistics. No AI; use it to measure what a model adds."""
    from app.models.video_encoder.baseline import ColorMotionEncoder

    encoder = cached(("baseline", params.size), lambda: ColorMotionEncoder(params.size))
    return _embed(encoder, inputs["clip"])
