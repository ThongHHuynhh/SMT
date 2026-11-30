"""Regression tests for runtime edge cases found in the S2 audit."""

import numpy as np
import pytest
from videos import FPS, FRAMES

import app.nodes  # noqa: F401 - registers built-in nodes
from app.platform.context import ExecutionMode, NodeContext, NodeSkip, Services
from app.platform.engine import Engine, TickResult
from app.platform.graph import compile_graph, parse_graph
from app.platform.registry import Port, Registry, Stage, default_registry
from app.platform.types import Frame, PortType
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.runner import LiveRunner, OfflineRunner
from app.runtime.sources import VideoFileSource


def tick_recorder() -> tuple[Registry, list[float]]:
    registry, seen = Registry(), []

    @registry.node("rec", stage=Stage.INPUT, title="Rec", outputs=(Port("o", PortType.SIGNAL),))
    def rec(ctx, inputs, params):
        seen.append(ctx.tick_ts)
        return {}

    return registry, seen


def engine_for(registry: Registry) -> Engine:
    return Engine(compile_graph(parse_graph({"nodes": [{"id": "r", "type": "rec"}]}), registry),
                  Services())


def test_offline_runner_evaluates_the_tail_of_the_file(test_video):
    registry, seen = tick_recorder()

    OfflineRunner(VideoFileSource(test_video), FrameBuffer("cam0"), engine_for(registry),
                  stride_s=0.5).run()

    assert seen[-1] == pytest.approx((FRAMES - 1) / FPS)
    assert len(seen) == len(set(seen))


def test_live_runner_can_restart_on_the_same_file(test_video):
    registry, _ = tick_recorder()
    buffer = FrameBuffer("cam0", max_seconds=10.0)
    runner = LiveRunner(VideoFileSource(test_video), buffer, engine_for(registry),
                        stride_s=0.2, pace_to_source=False)

    for _ in range(2):
        runner.start()
        assert runner.wait_for_source(timeout=10)
        stats = runner.stop()
        assert stats.error is None
        assert stats.frames == FRAMES


def test_acquisition_error_is_reported_and_source_closed():
    class Broken:
        camera_id = "cam0"
        nominal_fps = 30.0
        closed = False

        def open(self):
            pass

        def read(self):
            raise OSError("camera unplugged")

        def close(self):
            Broken.closed = True

    registry, _ = tick_recorder()
    runner = LiveRunner(Broken(), FrameBuffer("cam0"), engine_for(registry), stride_s=0.1)

    runner.start()
    assert runner.wait_for_source(timeout=5)
    stats = runner.stop()

    assert stats.error == "OSError: camera unplugged"
    assert Broken.closed


def test_video_source_loop_resize_and_fps_override(test_video):
    source = VideoFileSource(test_video, loop=True, max_side=32, fps=10.0)
    source.open()
    try:
        frames = [source.read() for _ in range(FRAMES + 5)]
    finally:
        source.close()

    stamps = [f.ts for f in frames if f is not None]
    assert len(stamps) == FRAMES + 5
    assert np.all(np.diff(stamps) > 0)
    assert stamps[1] == pytest.approx(0.1)
    assert max(frames[0].image.shape[:2]) == 32


def test_buffer_copies_views_so_callers_cannot_change_stored_frames():
    base = np.zeros((4, 8, 3), np.uint8)
    buffer = FrameBuffer("cam0")

    buffer.append(Frame("cam0", 0, 0.0, base[:, :4]))
    base[:] = 77

    clip = buffer.window(1.0)
    assert clip is not None and int(clip.frames.max()) == 0


def window(buffer: FrameBuffer, tick_ts: float, **params):
    spec = default_registry.get("input.window")
    assert spec is not None
    ctx = NodeContext("w", tick_ts, ExecutionMode.DEPLOYED, Services(frames={"cam0": buffer}))
    return spec.handler(ctx, {}, spec.params.model_validate(params))


def test_window_longer_than_the_buffer_is_an_error_not_a_silent_skip():
    with pytest.raises(RuntimeError, match="longer than"):
        window(FrameBuffer("cam0", max_seconds=4.0), 1.0, seconds=8.0)


def test_window_skips_when_frames_are_missing_inside_it():
    buffer = FrameBuffer("cam0")
    for seq in [*range(0, 3), *range(57, 60)]:  # 1.8 s hole in a 2 s window
        buffer.append(Frame("cam0", seq, seq / 30, np.zeros((2, 2, 3), np.uint8)))

    with pytest.raises(NodeSkip, match="gap"):
        window(buffer, 59 / 30, seconds=2.0, sample_fps=None)


def test_tick_results_reach_the_callback(test_video):
    registry, _ = tick_recorder()
    results: list[TickResult] = []

    OfflineRunner(VideoFileSource(test_video), FrameBuffer("cam0"), engine_for(registry),
                  stride_s=1.0, on_tick=results.append).run()

    assert [r.runs["r"].status.value for r in results] == ["ok"] * len(results)
    assert len(results) == 4


def test_offline_runner_stops_when_cancelled(test_video):
    import threading

    registry, seen = tick_recorder()
    cancel = threading.Event()

    def on_tick(result: TickResult) -> None:
        cancel.set()

    stats = OfflineRunner(VideoFileSource(test_video), FrameBuffer("cam0"), engine_for(registry),
                          stride_s=0.5, on_tick=on_tick, cancel=cancel).run()

    assert stats.ticks == 1
    assert stats.frames < FRAMES
