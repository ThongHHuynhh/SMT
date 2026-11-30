import time

import pytest
from videos import FPS, FRAMES, MOVING

import app.nodes  # noqa: F401 - registers built-in nodes
from app.platform.context import Services
from app.platform.engine import Engine
from app.platform.graph import compile_graph, parse_graph
from app.platform.registry import Port, Registry, Stage, default_registry
from app.platform.types import EventCategory, PortType
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.runner import LiveRunner, OfflineRunner
from app.runtime.sources import SourceError, VideoFileSource


class MemoryStore:
    def __init__(self) -> None:
        self.rows: list = []

    def write(self, events, *, station_id, deployment_revision):
        self.rows.extend(events)
        return len(events)


MOTION_GRAPH = {
    "nodes": [
        {"id": "win", "type": "input.window", "params": {"seconds": 0.5, "sample_fps": 10}},
        {"id": "motion", "type": "inference.motion"},
        {"id": "change", "type": "logic.event_on_change"},
        {"id": "store", "type": "result.event_store"},
    ],
    "edges": [
        {"source": "win", "source_port": "clip", "target": "motion", "target_port": "clip"},
        {"source": "motion", "source_port": "motion", "target": "change",
         "target_port": "signal"},
        {"source": "change", "source_port": "events", "target": "store", "target_port": "events"},
    ],
}


def motion_engine(store: MemoryStore, buffer: FrameBuffer) -> Engine:
    compiled = compile_graph(parse_graph(MOTION_GRAPH), default_registry)
    return Engine(compiled, Services(frames={"cam0": buffer}, events=store))


def test_offline_replay_finds_motion_start_and_stop(test_video):
    store, buffer = MemoryStore(), FrameBuffer("cam0")
    runner = OfflineRunner(VideoFileSource(test_video), buffer, motion_engine(store, buffer),
                           stride_s=0.25)

    stats = runner.run()

    assert stats.frames == FRAMES
    assert stats.ticks_with_failures == 0
    assert [e.category for e in store.rows] == [EventCategory.MOTION_STARTED,
                                                EventCategory.MOTION_STOPPED]
    started, stopped = (e.ts for e in store.rows)
    assert MOVING.start / FPS <= started <= MOVING.start / FPS + 0.5
    assert MOVING.stop / FPS <= stopped <= MOVING.stop / FPS + 0.75


def test_offline_replay_is_deterministic(test_video):
    def run() -> list[tuple[str, float]]:
        store, buffer = MemoryStore(), FrameBuffer("cam0")
        OfflineRunner(VideoFileSource(test_video), buffer, motion_engine(store, buffer),
                      stride_s=0.25).run()
        return [(e.category.value, e.ts) for e in store.rows]

    assert run() == run()


def test_missing_video_is_a_clear_error(tmp_path):
    with pytest.raises(SourceError, match="not found"):
        VideoFileSource(tmp_path / "nope.avi").open()


def test_live_runner_never_drops_frames_while_a_slow_node_runs(test_video):
    """Acquisition keeps pace with the source while every tick takes 0.4 s (stride 0.25 s)."""
    registry = Registry()

    @registry.node("slow", stage=Stage.INPUT, title="Slow",
                   outputs=(Port("out", PortType.SIGNAL),))
    def slow(ctx, inputs, params):
        time.sleep(0.4)
        return {}

    compiled = compile_graph(parse_graph({"nodes": [{"id": "s", "type": "slow"}]}), registry)
    buffer = FrameBuffer("cam0", max_seconds=10.0)
    runner = LiveRunner(VideoFileSource(test_video), buffer, Engine(compiled, Services()),
                        stride_s=0.25, pace_to_source=True)

    started = time.monotonic()
    runner.start()
    assert runner.wait_for_source(timeout=10)
    acquired_in = time.monotonic() - started
    stats = runner.stop()

    assert stats.error is None
    assert stats.frames == FRAMES
    assert acquired_in == pytest.approx((FRAMES - 1) / FPS, abs=0.4)  # paced, not stalled by ticks
    assert stats.ticks >= 3
    assert stats.ticks_dropped >= 2  # overruns are dropped, not queued
    assert not runner.running
