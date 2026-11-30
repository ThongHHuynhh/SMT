"""Test video helpers. Real encoded video, generated so tests need no fixtures on disk."""

from pathlib import Path

import cv2
import numpy as np

FPS = 30
MOVING = range(30, 60)  # frames where the square moves; still before and after
FRAMES = 120  # 4 s, so a 1 s window sees the motion stop


def write_test_video(path: Path, frames: int = FRAMES, size: tuple[int, int] = (64, 48)) -> Path:
    """A real encoded video: a white square that moves only during MOVING frames."""
    width, height = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), FPS, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV cannot write MJPG test video")
    x = 5
    for index in range(frames):
        if index in MOVING:
            x = 5 + (index - MOVING.start) * 3 % 40
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[15:30, x:x + 15] = 255
        writer.write(image)
    writer.release()
    return path
