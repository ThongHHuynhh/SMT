import threading

import numpy as np
import pytest

from app.platform.types import Frame
from app.runtime.frame_buffer import FrameBuffer


def frame(seq: int, fps: float = 30.0, camera: str = "cam0") -> Frame:
    return Frame(camera, seq, seq / fps, np.full((4, 4, 3), seq % 256, dtype=np.uint8))


def filled(n: int, **kwargs) -> FrameBuffer:
    buffer = FrameBuffer("cam0", **kwargs)
    for seq in range(n):
        buffer.append(frame(seq))
    return buffer


def test_window_returns_frames_in_the_half_open_interval():
    buffer = filled(60)  # 0 .. 1.9667 s

    clip = buffer.window(1.0, end_ts=1.0)

    assert clip is not None
    assert clip.t_end == pytest.approx(1.0)
    assert clip.t_start > 0.0
    assert len(clip) == 30


def test_window_never_uses_frames_after_end_ts():
    buffer = filled(60)

    clip = buffer.window(0.5, end_ts=0.4)

    assert clip is not None
    assert clip.t_end <= 0.4


def test_sampling_thins_to_the_requested_rate_anchored_on_newest():
    buffer = filled(60)

    clip = buffer.window(2.0, sample_fps=8.0)

    assert clip is not None
    assert clip.t_end == pytest.approx(59 / 30)
    gaps = np.diff(clip.timestamps)
    assert np.all(gaps >= 1 / 8 - 1e-6)
    assert len(clip) == 15


def test_buffer_evicts_by_age_and_by_count():
    assert len(filled(300, max_seconds=1.0)) == 31
    assert len(filled(300, max_seconds=100.0, max_frames=50)) == 50


def test_rejects_out_of_order_and_wrong_camera_frames():
    buffer = filled(5)
    with pytest.raises(ValueError, match="not after"):
        buffer.append(frame(3))
    with pytest.raises(ValueError, match="sent to buffer"):
        buffer.append(frame(10, camera="cam1"))


def test_stored_frames_are_read_only():
    image = np.zeros((4, 4, 3), np.uint8)
    FrameBuffer("cam0").append(Frame("cam0", 0, 0.0, image))

    with pytest.raises(ValueError):
        image[0, 0, 0] = 1


def test_empty_buffer_has_no_window():
    assert FrameBuffer("cam0").window(1.0) is None


def test_concurrent_append_and_read_stay_consistent():
    buffer = FrameBuffer("cam0", max_seconds=1.0)
    errors: list[Exception] = []

    def reader() -> None:
        for _ in range(500):
            try:
                clip = buffer.window(0.5)
                if clip is not None:
                    assert np.all(np.diff(clip.timestamps) > 0)
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(exc)

    thread = threading.Thread(target=reader)
    thread.start()
    for seq in range(3000):
        buffer.append(frame(seq))
    thread.join()

    assert errors == []
