import numpy as np
import pytest
from pydantic import ValidationError

import app.nodes  # noqa: F401 - registers built-in nodes
from app.nodes.video import RoiParams
from app.platform.context import ExecutionMode, NodeContext, NodeSkip, Services
from app.platform.registry import default_registry
from app.platform.types import Clip, Event, EventCategory, Frame, Signal
from app.runtime.frame_buffer import FrameBuffer


def run(node_type: str, inputs: dict, params: dict | None = None, *, services=None, state=None,
        tick_ts: float = 1.0):
    spec = default_registry.get(node_type)
    assert spec is not None
    model = spec.params.model_validate(params or {})
    if state is None and spec.state_factory:
        state = spec.state_factory(model)
    ctx = NodeContext("n", tick_ts, ExecutionMode.DEPLOYED, services or Services(), state)
    return spec.handler(ctx, inputs, model), ctx


def clip(frames: np.ndarray, fps: float = 10.0) -> Clip:
    return Clip("cam0", frames, np.arange(len(frames), dtype=np.float64) / fps)


def test_window_skips_until_the_window_is_full():
    buffer = FrameBuffer("cam0")
    services = Services(frames={"cam0": buffer})
    for seq in range(10):  # 0.3 s of 30 fps
        buffer.append(Frame("cam0", seq, seq / 30, np.zeros((2, 2, 3), np.uint8)))

    with pytest.raises(NodeSkip, match="not full"):
        run("input.window", {}, {"seconds": 1.0}, services=services, tick_ts=9 / 30)

    for seq in range(10, 40):
        buffer.append(Frame("cam0", seq, seq / 30, np.zeros((2, 2, 3), np.uint8)))
    out, _ = run("input.window", {}, {"seconds": 1.0}, services=services, tick_ts=39 / 30)
    assert len(out["clip"]) == 8


def test_window_fails_on_unknown_camera():
    with pytest.raises(RuntimeError, match="no camera 'cam9'"):
        run("input.window", {}, {"camera_id": "cam9"})


def test_roi_crop_uses_shares_of_the_frame():
    frames = np.arange(2 * 10 * 20 * 3, dtype=np.uint8).reshape(2, 10, 20, 3)

    out, _ = run("preprocess.roi_crop", {"clip": clip(frames)},
                 {"x": 0.5, "y": 0.2, "width": 0.5, "height": 0.5})

    assert out["clip"].frames.shape == (2, 5, 10, 3)
    assert np.array_equal(out["clip"].frames, frames[:, 2:7, 10:20])


def test_roi_outside_frame_is_rejected():
    with pytest.raises(ValidationError, match="inside the frame"):
        RoiParams(x=0.6, width=0.5)


def test_motion_scores_change_between_frames():
    still = np.zeros((3, 20, 20, 3), np.uint8)
    moving = still.copy()
    moving[1, 5:15, 5:15] = 255

    quiet, _ = run("inference.motion", {"clip": clip(still)})
    busy, _ = run("inference.motion", {"clip": clip(moving)})

    assert quiet["motion"].value is False and quiet["motion"].score == 0.0
    assert busy["motion"].value is True and busy["motion"].score > 8.0


def test_event_on_change_emits_only_on_edges():
    state = None
    seen = []
    for value in (False, True, True, False):
        out, ctx = run("logic.event_on_change", {"signal": Signal(value, 1.0, 0.0, "cam0")},
                       state=state)
        state = ctx.state
        seen.append([e.category for e in out["events"]])

    assert seen == [[], [EventCategory.MOTION_STARTED], [], [EventCategory.MOTION_STOPPED]]


def test_event_store_requires_a_configured_store():
    event = Event(EventCategory.MOTION_STARTED, 1.0, "cam0")

    assert run("result.event_store", {"events": []})[0] == {}
    with pytest.raises(RuntimeError, match="no event store"):
        run("result.event_store", {"events": [event]})
