"""Image embedders: pictures in, one unit-length vector each, so similar items are close.

DINOv2 (Meta, Apache-2.0 for the current weights) through transformers at pinned revisions.
A picture is padded to a square with the training mean colour, so a wide object (glasses)
is not cut by a centre crop. Vectors of different models are not comparable.
"""

import threading

import numpy as np

from app.models.detect import ModelUnavailable, to_rgb

DINOV2 = {
    "dinov2-small": ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056"),
    "dinov2-base": ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415"),
}
MEAN_BGR = (104, 116, 124)  # ImageNet mean, BGR
SIDE = 224


def square(image: np.ndarray) -> np.ndarray:
    """``image`` padded at the bottom and right to a square of the mean colour."""
    h, w = image.shape[:2]
    side = max(h, w)
    out = np.empty((side, side, 3), np.uint8)
    out[:] = MEAN_BGR
    out[:h, :w] = image
    return out


class DinoV2:
    """One batch at a time per loaded model (a file run and the live runner may share it)."""

    def __init__(self, name: str, *, device: str = "auto") -> None:
        try:
            import torch
            import transformers
        except ImportError as exc:
            raise ModelUnavailable("DINOv2 needs torch and transformers: run "
                                   "`uv sync --extra ml`") from exc
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ModelUnavailable("device 'cuda' requested but no CUDA GPU is available")
        repo, revision = DINOV2[name]
        self._processor = transformers.AutoImageProcessor.from_pretrained(repo, revision=revision)
        model = transformers.AutoModel.from_pretrained(repo, revision=revision,
                                                       use_safetensors=True)
        self._model = model.to(device).eval()
        self._torch, self.device = torch, device
        self._lock = threading.Lock()
        self.model_id = f"{name}@{revision[:8]}"

    def embed(self, images: list[np.ndarray]) -> np.ndarray:
        """N x D float32, each row of length 1. ``images``: H x W x 3 uint8 BGR."""
        if not images:
            return np.zeros((0, 0), np.float32)
        pictures = [to_rgb(square(image)) for image in images]
        with self._lock:
            inputs = self._processor(images=pictures, return_tensors="pt", do_center_crop=False,
                                     size={"height": SIDE, "width": SIDE}).to(self.device)
            with self._torch.inference_mode():
                pooled = self._model(**inputs).pooler_output.float()
            vectors = self._torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy()
        return vectors.astype(np.float32)
