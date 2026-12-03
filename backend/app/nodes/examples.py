"""This exact item: tell similar objects apart by a few example pictures (G5d).

``inference.image_embed`` is the function block that turns each detector box into a vector
(DINOv2 small or base). ``logic.match_examples`` compares each vector with the pictures of
an example set and renames the box after the most similar item, or ``unknown``. The
renamed boxes are ordinary detections, so points, zones and counters work on them.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

from app.learning.examples import ExampleVectors, load_vectors, pictures, signature
from app.models.cache import cached
from app.models.catalog import ModelEntry, default_catalog
from app.models.embed import DinoV2
from app.nodes.detect import _check_label
from app.nodes.logic import SafeName
from app.platform.context import NodeContext
from app.platform.registry import Port, Stage, node
from app.platform.types import (
    BoxEmbedding,
    BoxEmbeddingFrame,
    BoxEmbeddings,
    Clip,
    Detection,
    DetectionFrame,
    Detections,
    PortType,
)

log = logging.getLogger(__name__)
MIN_PIXELS = 8  # smallest box side worth a vector


class ImageEmbedParams(BaseModel):
    model: str = default_catalog.model_field(
        "image_embed", "dinov2-small", "Image feature model; vectors of different models do "
                                       "not compare.")
    pad: float = Field(default=0.1, ge=0, le=1,
                       description="Extra border around each box, as a share of its size.")
    device: Literal["auto", "cuda", "cpu"] = Field(default="auto",
                                                   description="auto uses the GPU if present.")

    @field_validator("model")
    @classmethod
    def _known_model(cls, value: str) -> str:
        return default_catalog.check("image_embed", value)


def _dinov2(name: str) -> Callable[[ImageEmbedParams], DinoV2]:
    def build(params: ImageEmbedParams) -> DinoV2:
        return cached(("image_embed", name, params.device),
                      lambda: DinoV2(name, device=params.device))
    return build


for _id, _title, _size in (("dinov2-small", "DINOv2 small (Meta)", "22M parameters, 384-d"),
                           ("dinov2-base", "DINOv2 base (Meta)", "86M parameters, 768-d")):
    default_catalog.register(ModelEntry(
        id=_id, function="image_embed", title=_title, build=_dinov2(_id), licence="Apache-2.0",
        source=f"https://huggingface.co/facebook/{_id} (pinned revision)", extra="ml",
        requires=("torch", "transformers"), settings=("pad", "device"), notes=_size))


def box_pixels(box: tuple[float, float, float, float], clip: Clip, width: int, height: int,
               pad: float) -> tuple[int, int, int, int] | None:
    """Camera-frame box (shares) to a pixel box in the clip's frames, padded and cut to them;
    None when too small or outside."""
    cx, cy, cw, ch = clip.region
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    left = max(0, int(round(((x0 - px) - cx) / cw * width)))
    top = max(0, int(round(((y0 - py) - cy) / ch * height)))
    right = min(width, int(round(((x1 + px) - cx) / cw * width)))
    bottom = min(height, int(round(((y1 + py) - cy) / ch * height)))
    if right - left < MIN_PIXELS or bottom - top < MIN_PIXELS:
        return None
    return left, top, right, bottom


@node("inference.image_embed", stage=Stage.INFERENCE, title="Box features",
      params=ImageEmbedParams,
      inputs=(Port("detections", PortType.DETECTIONS), Port("clip", PortType.CLIP)),
      outputs=(Port("vectors", PortType.BOX_EMBEDDINGS,
                    description="Each box with a feature vector of its picture."),))
def image_embed(ctx: NodeContext, inputs: dict, params: ImageEmbedParams) -> dict:
    """A feature vector per detector box, for telling similar items apart by example.

    Wire it to the same window as the detector. A box under 8 pixels gets no vector (and
    becomes unknown when matched).
    Every model gives the same output, so changing Model keeps wires and settings.
    """
    detections: Detections = inputs["detections"]
    clip: Clip = inputs["clip"]
    if detections.camera_id != clip.camera_id:
        raise ValueError(f"boxes from camera {detections.camera_id!r} but frames from "
                         f"{clip.camera_id!r}: wire the detector's own window")
    embedder = default_catalog.get("image_embed", params.model).build(params)
    h, w = clip.frames.shape[1:3]
    frames = []
    for frame in detections.frames:
        index = int(np.searchsorted(clip.timestamps, frame.ts - 1e-6))
        if index >= len(clip) or abs(float(clip.timestamps[index]) - frame.ts) > 1e-3:
            log.warning("%s: no frame at %.3f s in the clip; wire the detector and this node "
                        "to the same window", ctx.node_id, frame.ts)
            continue
        crops: list[np.ndarray] = []
        rows: list[int | None] = []
        for box in frame.boxes:
            pixels = box_pixels(box.box, clip, w, h, params.pad)
            if pixels is None:
                rows.append(None)
            else:
                left, top, right, bottom = pixels
                rows.append(len(crops))
                crops.append(np.ascontiguousarray(clip.frames[index, top:bottom, left:right]))
        vectors = embedder.embed(crops) if crops else np.zeros((0, 0), np.float32)
        frames.append(BoxEmbeddingFrame(frame.ts, tuple(
            BoxEmbedding(box, None if row is None else vectors[row])
            for box, row in zip(frame.boxes, rows, strict=True))))
    return {"vectors": BoxEmbeddings(detections.camera_id, params.model, params.device,
                                     embedder.model_id, tuple(frames))}


# --- match against examples ----------------------------------------------------------------


class MatchExamplesParams(BaseModel):
    example_set: SafeName = Field(default="items", description="Example set to compare with "
                                                               "(vi examples list).")
    min_similarity: float = Field(default=0.6, ge=-1, le=1, description=(
        "A box takes the name of its most similar example only at or above this (cosine)."))
    labels: list[str] = Field(default_factory=list, max_length=16, description=(
        "Detector names to rename, e.g. glasses. Empty: every box. Other boxes pass as they are."))
    unknown: Literal["keep", "drop"] = Field(default="keep", description=(
        "keep: a box like no example is named unknown; drop: it is left out."))

    @field_validator("labels")
    @classmethod
    def _clean(cls, value: list[str]) -> list[str]:
        return [_check_label(v) for v in value]


@dataclass(slots=True)
class MatchState:
    vectors: ExampleVectors | None = None
    key: tuple[str, str] | None = None  # (embedder model id, picture signature)
    checked_at: float | None = None  # monotonic time the pictures were last read


RECHECK_S = 2.0  # pictures added or changed are picked up within this time


UNKNOWN = "unknown"


def best_match(vector: np.ndarray, examples: ExampleVectors) -> tuple[str, float]:
    """The label whose closest picture is most similar, and that similarity."""
    sims = examples.matrix @ vector
    best: dict[str, float] = {}
    for label, sim in zip(examples.labels, sims.tolist(), strict=True):
        best[label] = max(best.get(label, -1.0), sim)
    label = max(best, key=lambda k: best[k])
    return label, best[label]


@node("logic.match_examples", stage=Stage.LOGIC, title="Match examples",
      params=MatchExamplesParams, state=lambda params: MatchState(),
      inputs=(Port("vectors", PortType.BOX_EMBEDDINGS),),
      outputs=(Port("detections", PortType.DETECTIONS, description=(
          "The boxes named after their most similar example (score = similarity), or "
          "unknown."),),))
def match_examples(ctx: NodeContext, inputs: dict, params: MatchExamplesParams) -> dict:
    """Names each box after the most similar item in an example set.

    Example pictures are embedded with the same model as the boxes, once, and again when
    pictures are added, removed or changed (noticed within 2 s). Needs the examples folder
    (``data/examples``).
    """
    boxes: BoxEmbeddings = inputs["vectors"]
    state: MatchState = ctx.state
    root = ctx.services.examples_dir
    if root is None:
        raise RuntimeError("no examples folder in this run")
    now = time.monotonic()
    fresh = (state.vectors is not None and state.checked_at is not None
             and now - state.checked_at < RECHECK_S and state.key is not None
             and state.key[0] == boxes.model_id)
    sig = state.key[1] if fresh and state.key else signature(pictures(root, params.example_set))
    if state.vectors is None or state.key != (boxes.model_id, sig):
        state.vectors, state.key, state.checked_at = None, None, None  # never stale on a failure
        embedder = default_catalog.get("image_embed", boxes.model).build(
            ImageEmbedParams.model_validate({"model": boxes.model, "device": boxes.device}))
        if embedder.model_id != boxes.model_id:
            raise RuntimeError(f"box vectors from {boxes.model_id} but the catalogue model is "
                               f"{embedder.model_id}")
        state.vectors = load_vectors(root, params.example_set,
                                     boxes.model_id.replace("@", "-"), embedder.embed)
        state.key = (boxes.model_id, state.vectors.signature)
    if not fresh:
        state.checked_at = now  # only after the pictures were read and their vectors loaded
    rename = {label.lower() for label in params.labels}
    frames = []
    for frame in boxes.frames:
        out: list[Detection] = []
        for item in frame.items:
            box = item.detection
            if rename and box.label.lower() not in rename:
                out.append(box)
                continue
            label, sim = (best_match(item.vector, state.vectors) if item.vector is not None
                          else (UNKNOWN, -1.0))
            if sim >= params.min_similarity and label != UNKNOWN:
                out.append(Detection(label, round(float(sim), 4), box.box))
            elif params.unknown == "keep":
                out.append(Detection(UNKNOWN, round(float(sim), 4), box.box))
        frames.append(DetectionFrame(frame.ts, tuple(out)))
    return {"detections": Detections(boxes.camera_id, f"{boxes.model_id}+{params.example_set}",
                                     tuple(frames))}
