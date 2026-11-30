"""V-JEPA 2 video encoder (Meta, MIT licence) through Hugging Face transformers.

Weights download on first use into the Hugging Face cache. A missing ``torch``
or ``transformers`` is an error that says how to install them; nothing falls
back to a fake model.
"""

import logging
import time
from typing import Any

import numpy as np

from app.models.video_encoder import l2_normalise

log = logging.getLogger(__name__)

# Pinned revisions: a new upload on the Hub must not silently change taught vectors.
CHECKPOINTS = {
    "vitl": ("facebook/vjepa2-vitl-fpc64-256", "b3c1679b7c34d3255ef3547f27c7b226aefab26f"),
    "vith": ("facebook/vjepa2-vith-fpc64-256", "b5eac8703e3efdc1547fbb6ddfbeb133dc0bdee5"),
    "vitg": ("facebook/vjepa2-vitg-fpc64-256", "875c192b7b704b87d1e1d99345769632dd5f739a"),
}
INPUT_SIZE = 256


class ModelUnavailable(RuntimeError):
    pass


class VJepa2Encoder:
    def __init__(self, checkpoint: str = "vitl", *, device: str = "auto",
                 precision: str = "fp16", frames: int = 16) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoVideoProcessor
        except ImportError as exc:
            raise ModelUnavailable(
                "V-JEPA 2 needs torch and transformers: run `uv sync --extra ml`") from exc
        if checkpoint not in CHECKPOINTS:
            raise ValueError(f"unknown checkpoint {checkpoint!r}; use one of {sorted(CHECKPOINTS)}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ModelUnavailable("device 'cuda' requested but no CUDA GPU is available")
        dtypes = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
        if precision not in dtypes:
            raise ValueError(f"unknown precision {precision!r}")
        if device == "cpu" and precision == "fp16":
            precision = "fp32"  # half precision is slow or unsupported on CPU
        self._torch = torch
        self.checkpoint, self.device, self.precision, self.frames = (
            checkpoint, device, precision, frames)
        started = time.perf_counter()
        repo, revision = CHECKPOINTS[checkpoint]
        self.revision = revision
        self._processor: Any = AutoVideoProcessor.from_pretrained(repo, revision=revision)
        self._model: Any = AutoModel.from_pretrained(repo, revision=revision,
                                                     torch_dtype=dtypes[precision])
        self._model.to(device).eval()
        self._dtype = dtypes[precision]
        log.info("loaded %s on %s/%s in %.1fs", repo, device, precision,
                 time.perf_counter() - started)

    @property
    def encoder_id(self) -> str:
        # Device does not change vectors; checkpoint, revision, frames and precision do.
        return (f"vjepa2-{self.checkpoint}@{self.revision[:8]}/frames={self.frames}"
                f"/{self.precision}")

    def encode(self, clips: list[np.ndarray]) -> np.ndarray:
        torch = self._torch
        videos = [np.ascontiguousarray(_resample(clip, self.frames)[..., ::-1])  # BGR -> RGB
                  for clip in clips]
        # The clips are already padded square; resize whole, never centre-crop the work area.
        inputs = self._processor(videos, return_tensors="pt", do_center_crop=False,
                                 size={"height": INPUT_SIZE, "width": INPUT_SIZE})
        pixels = inputs["pixel_values_videos"].to(self.device, dtype=self._dtype)
        with torch.inference_mode():
            tokens = self._model.get_vision_features(pixel_values_videos=pixels)
        pooled = tokens.float().mean(dim=1).cpu().numpy()
        return l2_normalise(pooled)

    def memory_mb(self) -> float | None:
        if self.device != "cuda":
            return None
        return float(self._torch.cuda.max_memory_allocated()) / 1e6


def _resample(clip: np.ndarray, frames: int) -> np.ndarray:
    """Exactly ``frames`` frames, evenly spaced over the clip (repeats when the clip is short)."""
    index = np.linspace(0, len(clip) - 1, frames).round().astype(int)
    out = clip[index]
    if out.shape[1] != out.shape[2]:  # model expects square input; pad, never crop
        side = max(out.shape[1:3])
        padded = np.zeros((frames, side, side, 3), dtype=out.dtype)
        y = (side - out.shape[1]) // 2
        x = (side - out.shape[2]) // 2
        padded[:, y:y + out.shape[1], x:x + out.shape[2]] = out
        out = padded
    return np.ascontiguousarray(out)

