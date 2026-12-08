"""Several cameras on one station: sessions, live runner, offline timeline, live manager,
scheduling stats and warm-up (V P3). Fake models and synthetic frames: logic only."""

import dataclasses
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from videos import write_test_video

import app.nodes  # noqa: F401 - registers built-in nodes
from app.cli import main
from app.core.settings import Settings
from app.main import create_app
from app.models.catalog import default_catalog
from app.models.vlm import Reply
from app.platform.context import ExecutionMode, Services
from app.platform.engine import Engine, NodeStatus
from app.platform.graph import compile_graph, parse_graph
from app.platform.observations import EvidenceBatch, EvidenceItem
from app.platform.registry import Port, Registry, Stage, default_registry
from app.platform.types import Frame, PortType
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.live import LiveConfig
from app.runtime.replay import load_observations
from app.runtime.sources import CameraSource, VideoFileSource
from app.runtime.station import CameraFeed, OfflineStationRunner, StationRunner

REPO = Path(__file__).resolve().parents[3]
TWO_WINDOWS = {"nodes": [{"id": "w0", "type": "input.window",
                          "params": {"camera_id": "cam0", "seconds": 0.5, "min_coverage": 0.5}},
                         {"id": "w1", "type": "input.window",
                          "params": {"camera_id": "cam1", "seconds": 0.5, "min_coverage": 0.5}}]}
IMAGE = np.zeros((8, 8, 3), np.uint8)


class FakeVision:
    model_id = "fake-vlm"

    def __init__(self, text="yes", gate: threading.Event | None = None) -> None:
        self.text, self.gate, self.calls = text, gate, 0

    def ask(self, image, question, timeout_s, more=()):
        self.calls += 1
        if self.gate is not None:
            self.gate.wait(10)
        return Reply(self.text, self.model_id, 0.01)


@pytest.fixture
def vision(monkeypatch):
    fake = FakeVision()
    models = dict(default_catalog._entries["ask_image"])
    for model_id, entry in models.items():
        models[model_id] = dataclasses.replace(entry, build=lambda params, v=fake: v)
    monkeypatch.setitem(default_catalog._entries, "ask_image", models)
    return fake


# --- sessions --------------------------------------------------------------------------------


def test_a_window_holds_only_frames_of_the_newest_session():
    buffer = FrameBuffer("cam0")
    for k in range(10):
        buffer.append(Frame("cam0", k, k / 10, IMAGE, "run:cam0#1" if k < 6 else "run:cam0#2"))
    clip = buffer.window(2.0)
    assert clip is not None and clip.session == "run:cam0#2" and len(clip) == 4
    old = FrameBuffer("cam0")
    for k in range(3):  # sources that do not track sessions: unchanged
        old.append(Frame("cam0", k, k / 10, IMAGE))
    assert len(old.window(2.0)) == 3 and old.window(2.0).session == ""


def test_camera_frames_carry_a_session_that_changes_on_reconnect(monkeypatch):
    import app.runtime.sources as sources

    script = [IMAGE, None, IMAGE]

    class Capture:
        def __init__(self, *a, **k): ...
        def isOpened(self): return True  # noqa: E704, N802
        def get(self, prop): return 30.0  # noqa: E704
        def read(self):  # noqa: E301
            image = script.pop(0) if script else None
            return image is not None, image
        def release(self): ...  # noqa: E301, E704
        def set(self, *a): ...  # noqa: E704

    monkeypatch.setattr(sources.cv2, "VideoCapture", Capture)
    camera = CameraSource("0", max_backoff_s=0.05, session_prefix="r1:")
    camera._backoff = 0.01
    camera.open()
    first, second = camera.read(), camera.read()
    assert first.session == "r1:cam0#1" and second.session == "r1:cam0#2"


# --- live station runner ---------------------------------------------------------------------


class LiveFake:
    """A camera stamping frames on the wall clock; can be told to fail."""

    def __init__(self, camera_id: str, *, fail=False, fps=30.0) -> None:
        self.camera_id, self.fail, self.fps = camera_id, fail, fps
        self.seq, self.stop = 0, threading.Event()
        self.reads_after_error = 0

    nominal_fps = 30.0

    def open(self) -> None:
        self.stop.clear()

    def interrupt(self) -> None:
        self.stop.set()

    def read(self):
        if self.stop.wait(1 / self.fps):
            return None
        if self.fail:
            self.reads_after_error += 1
            raise RuntimeError("capture backend crashed")
        self.seq += 1
        return Frame(self.camera_id, self.seq, time.time(), IMAGE, f"{self.camera_id}#1")

    def close(self) -> None:
        pass


def _wait(predicate, timeout=10.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_a_failing_camera_never_stops_the_healthy_one(monkeypatch):
    import app.runtime.station as station

    monkeypatch.setattr(station, "RETRY_S", 0.05)
    feeds = [CameraFeed("cam0", LiveFake("cam0"), FrameBuffer("cam0")),
             CameraFeed("cam1", LiveFake("cam1", fail=True), FrameBuffer("cam1"))]
    engine = Engine(compile_graph(parse_graph(TWO_WINDOWS), default_registry),
                    Services(frames={f.camera_id: f.buffer for f in feeds}))
    results = []
    runner = StationRunner(feeds, engine, stride_s=0.1, on_tick=results.append)
    runner.start()
    try:
        assert _wait(lambda: any(r.runs["w0"].status is NodeStatus.OK for r in results))
        assert _wait(lambda: feeds[1].errors >= 3)  # keeps retrying, thread alive
        status = {c["id"]: c for c in runner.cameras()}
        assert status["cam0"]["frames"] > 0 and status["cam0"]["session"] == "cam0#1"
        assert status["cam1"]["frames"] == 0 and "crashed" in status["cam1"]["error"]
        assert all(r.runs["w1"].status is NodeStatus.SKIPPED for r in results)
        assert runner.running and not runner.source_finished
    finally:
        runner.stop(2.0)
    assert not runner.running


def test_station_runner_refuses_duplicate_cameras():
    engine = Engine(compile_graph(parse_graph(TWO_WINDOWS), default_registry), Services())
    feed = CameraFeed("cam0", LiveFake("cam0"), FrameBuffer("cam0"))
    with pytest.raises(ValueError):
        StationRunner([feed, feed], engine)


# --- offline station timeline ----------------------------------------------------------------


def _offline(tmp_path: Path, offsets=(0.0, 0.5)) -> list[tuple[float, str, float | None]]:
    video = write_test_video(tmp_path / "v.avi", frames=30)
    feeds = [CameraFeed(c, VideoFileSource(video, camera_id=c), FrameBuffer(c), offset_s=o)
             for c, o in zip(("cam0", "cam1"), offsets, strict=True)]
    engine = Engine(compile_graph(parse_graph(TWO_WINDOWS), default_registry),
                    Services(frames={f.camera_id: f.buffer for f in feeds}))
    seen = []

    def on_tick(result) -> None:
        for node in ("w0", "w1"):
            clip = result.outputs.get(node, {}).get("clip")
            seen.append((round(result.tick_ts, 3), node,
                         None if clip is None else round(clip.t_end, 3)))

    OfflineStationRunner(feeds, engine, stride_s=0.25, on_tick=on_tick).run()
    return seen


def test_recordings_play_on_one_timeline_with_explicit_offsets(tmp_path):
    first, second = _offline(tmp_path), _offline(tmp_path)
    assert first == second  # same files and offsets: same result
    cam1 = [t_end for _, node, t_end in first if node == "w1" and t_end is not None]
    cam0 = [t_end for _, node, t_end in first if node == "w0" and t_end is not None]
    assert min(cam1) > min(cam0) and max(cam1) == pytest.approx(max(cam0) + 0.5, abs=0.05)


# --- scheduling ------------------------------------------------------------------------------


def test_a_burst_keeps_the_model_queue_bounded_and_counted(monkeypatch):
    gate = threading.Event()
    fake = FakeVision(gate=gate)
    models = dict(default_catalog._entries["ask_image"])
    for model_id, entry in models.items():
        models[model_id] = dataclasses.replace(entry, build=lambda params, v=fake: v)
    monkeypatch.setitem(default_catalog._entries, "ask_image", models)
    reg = Registry()
    reg.register(default_registry.get("inference.observe"))  # max_pending 4, worker mode below

    @reg.node("src", stage=Stage.INPUT, title="Src", outputs=(Port("evidence", PortType.EVIDENCE),))
    def src(ctx, inputs, params):
        item = EvidenceItem(f"e{ctx.tick_ts}", f"r{ctx.tick_ts}", "lid", "st", "item", "cam0",
                            "s", (), ctx.tick_ts, ctx.tick_ts, images=(IMAGE,))
        return {"evidence": EvidenceBatch((item,))}

    compiled = compile_graph(parse_graph({"nodes": [{"id": "s", "type": "src"},
                                                    {"id": "o", "type": "inference.observe"}],
                                          "edges": [{"source": "s", "source_port": "evidence",
                                                     "target": "o",
                                                     "target_port": "evidence"}]}), reg)
    engine = Engine(compiled, Services(), ExecutionMode.DEPLOYED, async_inline=False)
    try:
        for k in range(10):
            engine.tick(float(k))
        stats = engine.async_stats()["o"]
        assert stats["pending"] <= 4 and stats["rejected"] >= 5 and stats["submitted"] == 10
        assert stats["oldest_age_s"] is not None
        gate.set()

        def drained() -> bool:
            engine.tick(20.0)  # takes finished jobs out
            return engine.async_stats()["o"]["completed"] >= 4

        assert _wait(drained)
    finally:
        gate.set()
        engine.close()


# --- live manager ----------------------------------------------------------------------------


def test_live_config_keeps_the_single_camera_path_and_checks_cameras():
    assert LiveConfig().cameras == [] and LiveConfig().warmup is False
    config = LiveConfig(cameras=[{"id": "cam0", "source": "0"}, {"id": "cam1", "source": "1"}])
    assert [c.id for c in config.cameras] == ["cam0", "cam1"]
    with pytest.raises(ValueError):
        LiveConfig(cameras=[{"id": "cam0", "source": "0"}, {"id": "cam0", "source": "1"}])
    with pytest.raises(ValueError):
        LiveConfig(cameras=[{"id": "cam0", "source": "C:/x.mp4"}])
    # an older settings file without the new keys still loads
    assert LiveConfig.model_validate_json('{"source": "0"}').cameras == []


def _upload(client, video: Path) -> str:
    with video.open("rb") as fh:
        return client.post("/v1/videos", files={"file": ("v.avi", fh, "video/x-msvideo")}
                           ).json()["id"]


def test_live_runs_a_two_camera_station_with_warm_up(tmp_path, vision):
    video = write_test_video(tmp_path / "v.avi", frames=60)
    graph = json.loads((REPO / "configs/graphs/lid-two-cameras.json").read_text("utf-8"))
    with TestClient(create_app(Settings(data_dir=tmp_path / "data"))) as client:
        video_id = _upload(client, video)
        assert client.post("/v1/deployments", json={"graph": graph}).status_code == 201
        bad = {"source": "0", "cameras": [{"id": "cam0", "source": f"video:{video_id}"}]}
        client.put("/v1/live/config", json=bad)
        refused = client.post("/v1/live/start")
        assert refused.status_code == 409 and "cam1" in refused.json()["detail"]
        client.post("/v1/live/stop")
        config = {"source": "0", "stride_s": 0.25, "warmup": True, "max_side": None,
                  "cameras": [{"id": "cam0", "source": f"video:{video_id}", "max_side": None},
                              {"id": "cam1", "source": f"video:{video_id}", "max_side": None}]}
        assert client.put("/v1/live/config", json=config).status_code == 200
        started = client.post("/v1/live/start").json()
        assert started["running"]
        assert _wait(lambda: len([c for c in client.get("/v1/live").json()["cameras"]
                                  if c["frames"] > 0]) == 2)
        status = client.get("/v1/live").json()
        assert [c["id"] for c in status["cameras"]] == ["cam0", "cam1"]
        assert status["camera"]["id"] == "cam0"  # older pages read the first camera
        assert all(c["session"].startswith(status["run_id"]) for c in status["cameras"])
        assert _wait(lambda: set(client.get("/v1/live").json()["models"].values()) == {"ready"})
        assert _wait(lambda: client.get("/v1/live").json()["async"].get("observe-cam1", {})
                     .get("completed", 0) > 0)
        frame = client.get("/v1/live/frame.jpg", params={"camera": "cam1"})
        assert frame.status_code == 200
        assert client.get("/v1/live/frame.jpg", params={"camera": "nope"}).status_code == 404
        first_run = status["run_id"]
        client.post("/v1/live/stop")
        restarted = client.post("/v1/live/start").json()
        assert restarted["run_id"] != first_run  # new sessions: old evidence cannot be reused
        client.post("/v1/live/stop")


# --- CLI -------------------------------------------------------------------------------------


def test_run_station_cli_exports_observations_for_replay(tmp_path, vision, capsys):
    video = write_test_video(tmp_path / "v.avi", frames=60)
    out = tmp_path / "obs.jsonl"
    graph = REPO / "configs/graphs/lid-two-cameras.json"
    code = main(["run-station", str(graph), "--video", f"cam0={video}",
                 "--video", f"cam1={video}@0.2", "--preview",
                 "--database", f"sqlite:///{tmp_path / 'e.db'}",
                 "--export-observations", str(out)])
    assert code == 0
    summary = json.loads(capsys.readouterr().err.strip().splitlines()[-1])["summary"]
    assert set(summary["cameras"]) == {"cam0", "cam1"} and summary["observations"] > 0
    recorded = load_observations(out)
    assert not recorded.synthetic
    assert {o.camera_id for o in recorded.observations} == {"cam0", "cam1"}
    assert all(o.provenance.model_id == "fake-vlm" for o in recorded.observations)


def test_run_station_cli_needs_every_camera(tmp_path, capsys):
    video = write_test_video(tmp_path / "v.avi", frames=10)
    graph = REPO / "configs/graphs/lid-two-cameras.json"
    assert main(["run-station", str(graph), "--video", f"cam0={video}", "--preview",
                 "--database", f"sqlite:///{tmp_path / 'e.db'}"]) == 2
    assert "cam1" in capsys.readouterr().err
