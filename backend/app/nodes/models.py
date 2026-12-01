"""Video embedding. ``inference.video_embed`` is the function block: every video encoder
outputs ``embedding``, so swapping the model is changing its Model setting. The
per-model nodes ``model.vjepa2`` and ``model.color_motion_baseline`` are deprecated and
kept so old graphs and the prototypes taught with them still run.

Models load on first use and stay cached per process (shared by every node and
run with the same settings). The first tick after a load is slow.
"""

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.models.cache import cached
from app.models.catalog import ModelEntry, default_catalog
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
      params=VJepa2Params, inputs=CLIP_IN, outputs=EMBEDDING_OUT, deprecated=True,
      description="Replaced by Video embedding (inference.video_embed), Model: V-JEPA 2.")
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
      params=BaselineParams, inputs=CLIP_IN, outputs=EMBEDDING_OUT, deprecated=True,
      description="Replaced by Video embedding (inference.video_embed), Model: colour + motion.")
def color_motion_baseline(ctx: NodeContext, inputs: dict, params: BaselineParams) -> dict:
    """Classical colour and motion statistics. No AI; use it to measure what a model adds."""
    from app.models.video_encoder.baseline import ColorMotionEncoder

    encoder = cached(("baseline", params.size), lambda: ColorMotionEncoder(params.size))
    return _embed(encoder, inputs["clip"])


# --- Function block -----------------------------------------------------------------



class VideoEmbedParams(BaseModel):
    model: str = default_catalog.model_field(
        "video_embed", "vjepa2-vitl",
        "V-JEPA 2 is the AI video model; colour + motion is the no-AI baseline to compare with.")
    device: Literal["auto", "cuda", "cpu"] = Field(
        default="auto", description="V-JEPA 2 only. auto uses the GPU if present.")
    precision: Literal["fp16", "bf16", "fp32"] = Field(
        default="fp16", description="V-JEPA 2 only. Lower precision uses less GPU memory.")
    frames: int = Field(default=16, ge=2, le=64,
                        description="V-JEPA 2 only: frames the model sees per clip "
                                    "(resampled evenly).")
    size: int = Field(default=96, ge=32, le=256, multiple_of=4,
                      description="Colour + motion only: frames are resized to size x size "
                                  "(multiple of 4).")

    @field_validator("model")
    @classmethod
    def _known_model(cls, value: str) -> str:
        return default_catalog.check("video_embed", value)


Checkpoint = Literal["vitl", "vith", "vitg"]


def _vjepa2(checkpoint: Checkpoint) -> Callable[[VideoEmbedParams], VideoEncoder]:
    def build(params: VideoEmbedParams) -> VideoEncoder:
        from app.models.video_encoder.vjepa2 import VJepa2Encoder

        # Same cache key as model.vjepa2, so both share one loaded model.
        key = ("vjepa2", checkpoint, params.device, params.precision, params.frames)
        return cached(key, lambda: VJepa2Encoder(checkpoint, device=params.device,
                                                 precision=params.precision,
                                                 frames=params.frames))
    return build


def _baseline(params: VideoEmbedParams) -> VideoEncoder:
    from app.models.video_encoder.baseline import ColorMotionEncoder

    return cached(("baseline", params.size), lambda: ColorMotionEncoder(params.size))


_VJEPA2_MODELS: tuple[tuple[str, str, Checkpoint], ...] = (
    ("vjepa2-vitl", "V-JEPA 2 ViT-L (0.3B)", "vitl"),
    ("vjepa2-vith", "V-JEPA 2 ViT-H (0.6B)", "vith"),
    ("vjepa2-vitg", "V-JEPA 2 ViT-g (1B)", "vitg"))
for _id, _title, _ckpt in _VJEPA2_MODELS:
    default_catalog.register(ModelEntry(
        id=_id, function="video_embed", title=_title, build=_vjepa2(_ckpt),
        licence="MIT", source="https://github.com/facebookresearch/vjepa2 (Hugging Face "
                              "facebook/vjepa2-*, pinned revisions)",
        extra="ml", requires=("torch", "transformers"),
        settings=("device", "precision", "frames")))
default_catalog.register(ModelEntry(
    id="color-motion", function="video_embed", title="Colour + motion baseline (no AI)",
    build=_baseline, licence="project code", source="backend/app/models/video_encoder/baseline.py",
    settings=("size",)))


@node("inference.video_embed", stage=Stage.INFERENCE, title="Video embedding",
      params=VideoEmbedParams, inputs=CLIP_IN, outputs=EMBEDDING_OUT)
def video_embed(ctx: NodeContext, inputs: dict, params: VideoEmbedParams) -> dict:
    """One vector per clip from the chosen video model, for step recognition.

    Every model gives the same output, so changing Model keeps wires and settings.
    Prototypes remember the model they were taught with: change it, teach again.
    """
    encoder = default_catalog.get("video_embed", params.model).build(params)
    return _embed(encoder, inputs["clip"])
