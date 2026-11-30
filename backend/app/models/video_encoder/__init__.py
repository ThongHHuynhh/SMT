"""Video encoders: clip frames in, one unit-length vector per clip out.

Every encoder implements ``VideoEncoder``. Loaded models are cached per process
by their full configuration, so several nodes or runs share one copy on the GPU.
"""

import threading
from collections.abc import Callable, Hashable
from typing import Protocol

import numpy as np


class VideoEncoder(Protocol):
    @property
    def encoder_id(self) -> str:
        """Identifies the model and every setting that changes its vectors."""
        ...

    def encode(self, clips: list[np.ndarray]) -> np.ndarray:
        """``clips``: each N x H x W x 3 uint8 BGR. Returns B x D float32, rows L2-normalised."""
        ...


_cache: dict[Hashable, VideoEncoder] = {}
_lock = threading.Lock()


def cached(key: Hashable, factory: Callable[[], VideoEncoder]) -> VideoEncoder:
    """Load an encoder once per process. Loading happens under the lock on purpose:
    two nodes asking for the same model at once must not load it twice."""
    with _lock:
        encoder = _cache.get(key)
        if encoder is None:
            encoder = factory()
            _cache[key] = encoder
        return encoder


def l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-12)).astype(np.float32)
