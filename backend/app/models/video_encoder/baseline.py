"""Classical baseline encoder: colour and motion statistics. No learned model.

It exists to measure how much a foundation model adds, and to let the pipeline
run anywhere. It does not understand actions.
"""

import cv2
import numpy as np

from app.models.video_encoder import l2_normalise

GRID = 4  # motion is measured per cell of a GRID x GRID grid
HUE_BINS, SAT_BINS = 12, 4


class ColorMotionEncoder:
    def __init__(self, size: int = 96) -> None:
        self.size = size

    @property
    def encoder_id(self) -> str:
        return f"baseline-color-motion/size={self.size}"

    def encode(self, clips: list[np.ndarray]) -> np.ndarray:
        return l2_normalise(np.stack([self._one(clip) for clip in clips]))

    def _one(self, clip: np.ndarray) -> np.ndarray:
        small = [cv2.resize(frame, (self.size, self.size), interpolation=cv2.INTER_AREA)
                 for frame in clip]
        hsv = [cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) for frame in small]
        colour = np.mean([cv2.calcHist([h], [0, 1], None, [HUE_BINS, SAT_BINS],
                                       [0, 180, 0, 256]).ravel() for h in hsv], axis=0)
        colour /= max(float(colour.sum()), 1e-6)
        grey = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) for frame in small]
        if len(grey) > 1:
            diffs = np.stack([np.abs(b - a) for a, b in zip(grey, grey[1:], strict=False)])
            cells = diffs.reshape(len(diffs), GRID, self.size // GRID, GRID, self.size // GRID)
            motion = cells.mean(axis=(0, 2, 4)).ravel() / 255.0
        else:
            motion = np.zeros(GRID * GRID, np.float32)
        return np.concatenate([colour, motion * 4.0]).astype(np.float32)
