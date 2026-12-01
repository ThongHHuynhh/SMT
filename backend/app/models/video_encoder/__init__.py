"""Video encoders: clip frames in, one unit-length vector per clip out.

Every encoder implements ``VideoEncoder``. Nodes load them through
``app.models.cache.cached``.
"""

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


def l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-12)).astype(np.float32)
