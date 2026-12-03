"""Open-vocabulary object detectors: an image and object names in, boxes out.

Every model implements ``Detector``, with boxes as shares of the image it was given;
``box_to_camera`` maps them onto the camera frame after a crop. Weights download on
first use into the Hugging Face cache at a pinned revision, so a new upload never
changes results silently. A missing ``torch`` / ``transformers`` is an error that says
how to install them; nothing falls back to a fake model.
"""

import math
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from app.platform.types import Box, Detection, Region


class ModelUnavailable(RuntimeError):
    pass


class Detector(Protocol):
    @property
    def model_id(self) -> str:
        """Identifies the model files and every setting that changes the boxes."""
        ...

    def detect(self, image: np.ndarray, prompts: list[str], threshold: float) -> list[Detection]:
        """``image``: H x W x 3 uint8 BGR. Boxes as shares of ``image``."""
        ...


def box_to_camera(box: Box, region: Region) -> Box:
    rx, ry, rw, rh = region
    x0, y0, x1, y1 = box
    return (rx + rw * x0, ry + rh * y0, rx + rw * x1, ry + rh * y1)


def clamp_box(box: Sequence[float], width: int, height: int) -> Box | None:
    """Pixel box (x0, y0, x1, y1) to shares of the image, cut to the image. None when
    nothing of it is inside (e.g. a box in OWLv2's square padding) or it is not finite."""
    x0, y0, x1, y1 = (float(v) for v in box)
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return None
    x0, x1 = max(x0, 0.0), min(x1, float(width))
    y0, y1 = max(y0, 0.0), min(y1, float(height))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0 / width, y0 / height, x1 / width, y1 / height)


def load(repo: str, revision: str, device: str, model_cls: Any, processor_cls: Any,
         name: str) -> tuple[Any, Any, str, Any]:
    """Load a pinned Hugging Face model and its processor; returns (model, processor,
    device, torch)."""
    try:
        import torch
    except ImportError as exc:
        raise ModelUnavailable(f"{name} needs torch and transformers: run "
                               "`uv sync --extra ml`") from exc
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ModelUnavailable("device 'cuda' requested but no CUDA GPU is available")
    processor = processor_cls.from_pretrained(repo, revision=revision)
    model = model_cls.from_pretrained(repo, revision=revision, use_safetensors=True)
    model.to(device).eval()
    return model, processor, device, torch


def to_rgb(image: np.ndarray) -> Any:
    from PIL import Image

    return Image.fromarray(np.ascontiguousarray(image[:, :, ::-1]))
