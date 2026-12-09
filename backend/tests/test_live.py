import json
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from videos import FPS, write_test_video

from app.core.settings import Role, Settings
from app.main import create_app
from app.runtime.live import LiveConfig, LiveManager
from app.runtime.sources import CameraSource

REPO = Path(__file__).resolve().parents[2]
MOTION = json.loads((REPO / "configs/graphs/motion-demo.json").read_text("utf-8"))


def test_a_video_file_plays_as_an_endless_paced_camera(tmp_path):
    camera = CameraSource(str(write_test_video(tmp_path / "v.avi", frames=10)))
    camera.open()
    started = time.monotonic()
    frames = [camera.read() for _ in range(15)]  # more than the file holds: it loops
    elapsed = time.monotonic() - started
    camera.close()

    stamps = [f.ts for f in frames if f is not None]
    assert len(stamps) == 15 and stamps == sorted(stamps) and len(set(stamps)) == 15
    assert abs(stamps[0] - time.time()) < 5  # wall-clock times
    assert elapsed >= 12 / FPS  # paced, not as fast as decoding


def test_a_missing_camera_keeps_retrying_until_interrupted(tmp_path):
    camera = CameraSource(str(tmp_path / "nothing-here.mp4"), max_backoff_s=0.2)
    camera.open()
    threading.Timer(0.5, camera.interrupt).start()
    started = time.monotonic()

    assert camera.read() is None
    assert 0.4 < time.monotonic() - started < 3
    assert not camera.status.connected and "cannot open" in camera.status.last_error


def test_live_config_refuses_file_paths():
    assert LiveConfig(source=" 0 ").source == "0"
    assert LiveConfig(source="rtsp://cam/stream").source == "rtsp://cam/stream"
    with pytest.raises(ValueError):
        LiveConfig(source="C:/Windows/win.ini")


def _wait(predicate, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def test_live_runs_the_deployed_graph_stores_events_and_follows_redeploys(tmp_path):
    video = write_test_video(tmp_path / "v.avi")
    with TestClient(create_app(Settings(data_dir=tmp_path / "data"))) as client:
        assert client.post("/v1/live/start").status_code == 409  # nothing deployed yet
        with video.open("rb") as fh:
            video_id = client.post("/v1/videos", files={"file": ("v.avi", fh, "video/x-msvideo")}
                                   ).json()["id"]
        assert client.post("/v1/deployments", json={"graph": MOTION}).status_code == 201
        config = {"source": f"video:{video_id}", "max_side": None, "stride_s": 0.25}
        assert client.put("/v1/live/config", json=config).status_code == 200
        started = client.post("/v1/live/start").json()
        assert started["running"] and started["revision"] == 1

        assert _wait(lambda: client.get("/v1/live").json()["last_seq"] >= 8)
        frame = client.get("/v1/live/frame.jpg")
        assert frame.status_code == 200 and frame.content[:2] == b"\xff\xd8"
        ticks = client.get("/v1/live/ticks", params={"after": 0}).json()
        assert ticks["ticks"] and ticks["ticks"][0]["seq"] == 1
        assert ticks["ticks"][-1]["nodes"]["store"]["status"] == "ok"  # deployed: stores

        changed = json.loads(json.dumps(MOTION))
        changed["nodes"][2]["params"]["threshold"] = 9.0
        assert client.post("/v1/deployments", json={"graph": changed}).status_code == 201
        assert _wait(lambda: client.get("/v1/live").json()["revision"] == 2)

        assert _wait(lambda: any(e["category"] == "motion_started"
                                 for e in client.get("/v1/events").json()), timeout=8)
        live = client.app.state.live
        engine = live._engine
        assert engine is not None and not engine.async_inline  # slow models never hold a tick
        stopped = client.post("/v1/live/stop").json()
        assert not stopped["running"] and stopped["camera"] is None
        assert engine.closed and live._engine is None  # pending async jobs dropped
        motion = [e for e in client.get("/v1/events").json() if e["category"] == "motion_started"]
        assert {e["node_id"] for e in motion} == {"change"}  # the node that emitted them
        now = datetime.now(UTC)
        minutes = client.app.state.records.node_stats_between(now - timedelta(hours=1), now
                                                              + timedelta(minutes=1))
        assert {"motion", "change", "store"} <= {m["node_id"] for m in minutes}  # on stop
        assert {m["deployment_revision"] for m in minutes} <= {1, 2}


class FakeCapture:
    """Stands in for cv2.VideoCapture: opens, then serves the given frames (None = fail)."""

    script: list = []
    opened = 0

    def __init__(self, *args, **kwargs):
        FakeCapture.opened += 1

    def isOpened(self):  # noqa: N802 - OpenCV name
        return True

    def get(self, prop):
        return 30.0

    def read(self):
        image = FakeCapture.script.pop(0) if FakeCapture.script else None
        return (image is not None), image

    def release(self):
        pass

    def set(self, *args):
        pass


@pytest.fixture
def fake_capture(monkeypatch):
    import app.runtime.sources as sources
    FakeCapture.script, FakeCapture.opened = [], 0
    monkeypatch.setattr(sources.cv2, "VideoCapture", FakeCapture)
    return FakeCapture


def test_camera_drop_and_return_are_recorded_as_they_happen(fake_capture):
    image = np.zeros((48, 64, 3), np.uint8)
    fake_capture.script = [image, None, image]  # works, fails once, works again
    camera = CameraSource("0", max_backoff_s=0.05)
    camera._backoff = 0.01
    camera.open()
    frames = [camera.read(), camera.read()]

    assert all(f is not None for f in frames)
    assert [c.connected for c in camera.drain_changes()] == [False, True]
    assert camera.status.reconnects == 1


def test_a_camera_that_gives_no_frames_is_not_reopened_in_a_tight_loop(fake_capture):
    camera = CameraSource("0", max_backoff_s=10.0)
    camera.open()
    threading.Timer(1.5, camera.interrupt).start()

    assert camera.read() is None
    assert fake_capture.opened <= 3  # waits 1 s, then 2 s: not hundreds of reopens


def test_frame_times_survive_a_backwards_clock_step(fake_capture, monkeypatch):
    import app.runtime.sources as sources
    image = np.zeros((48, 64, 3), np.uint8)
    fake_capture.script = [image] * 3
    camera = CameraSource("0")
    camera.open()
    first = camera.read().ts
    real = time.time
    monkeypatch.setattr(sources.time, "time", lambda: real() - 300)  # clock steps back 5 min
    time.sleep(0.05)
    second = camera.read().ts

    assert second > first and second - first >= 0.04  # real elapsed time, not 1 microsecond


def test_frames_keep_the_first_size_after_a_resolution_change(fake_capture):
    fake_capture.script = [np.zeros((48, 64, 3), np.uint8), np.zeros((96, 160, 3), np.uint8)]
    camera = CameraSource("0")
    camera.open()

    assert camera.read().image.shape == camera.read().image.shape == (48, 64, 3)


class _Store:
    def __init__(self):
        self.events = []

    def write(self, events, **_):
        self.events += events


def test_camera_changes_are_stored_as_events(fake_capture, tmp_path):
    live = LiveManager(tmp_path, deployments=None, registry=None, events=_Store(),  # type: ignore[arg-type]
                       videos=None, station_id="s1")  # type: ignore[arg-type]
    image = np.zeros((48, 64, 3), np.uint8)
    fake_capture.script = [image, None, image]
    camera = CameraSource("0", max_backoff_s=0.05)
    camera._backoff = 0.01
    camera.open()
    camera.read()
    camera.read()
    live._store_camera_changes(camera)

    assert [e.category.value for e in live.events.events] == ["camera_disconnected",
                                                             "camera_reconnected"]


def test_ticks_of_a_replaced_run_are_dropped_and_failures_reported(tmp_path):
    from app.platform.engine import NodeRun, NodeStatus, TickResult

    live = LiveManager(tmp_path, deployments=None, registry=None, events=_Store(),  # type: ignore[arg-type]
                       videos=None, station_id="s1")  # type: ignore[arg-type]
    live._run_id = "boot-2"
    failed = TickResult(1.0)
    failed.runs["model"] = NodeRun(NodeStatus.FAILED, message="no GPU")
    live._on_tick("boot-1", failed)  # old run: ignored
    assert live.last_seq == 0
    live._on_tick("boot-2", failed)

    assert live.last_seq == 1 and live._failing == {"model": "no GPU"}
    page = live.ticks_after(0)
    assert page["run_id"] == "boot-2" and page["ticks"] == [live._ticks[0]] and not page["more"]


def test_start_keeps_retrying_until_a_graph_is_deployed(tmp_path, monkeypatch):
    import app.runtime.live as live_module
    monkeypatch.setattr(live_module, "RETRY_S", 0.2)
    monkeypatch.setattr(live_module, "WATCH_S", 0.2)
    video = write_test_video(tmp_path / "v.avi")
    with TestClient(create_app(Settings(data_dir=tmp_path / "data"))) as client:
        with video.open("rb") as fh:
            video_id = client.post("/v1/videos", files={"file": ("v.avi", fh, "video/x-msvideo")}
                                   ).json()["id"]
        client.put("/v1/live/config", json={"source": f"video:{video_id}", "stride_s": 0.1})
        refused = client.post("/v1/live/start")
        assert refused.status_code == 409
        assert client.get("/v1/live").json()["want_running"] is True

        client.post("/v1/deployments", json={"graph": MOTION})
        assert _wait(lambda: client.get("/v1/live").json()["running"], timeout=5)
        first_run = client.get("/v1/live").json()["run_id"]
        client.put("/v1/live/config", json={"source": f"video:{video_id}", "stride_s": 0.2})
        assert client.get("/v1/live").json()["run_id"] != first_run  # settings restart
        client.post("/v1/live/stop")
        assert client.get("/v1/live").json()["want_running"] is False


def test_a_cloud_server_has_no_live_monitoring(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, role=Role.CLOUD))) as client:
        assert client.get("/v1/live").status_code == 409


def test_stop_returns_quickly_while_ticks_are_running(tmp_path):
    video = write_test_video(tmp_path / "v.avi")
    with TestClient(create_app(Settings(data_dir=tmp_path / "data"))) as client:
        with video.open("rb") as fh:
            video_id = client.post("/v1/videos", files={"file": ("v.avi", fh, "video/x-msvideo")}
                                   ).json()["id"]
        client.post("/v1/deployments", json={"graph": MOTION})
        client.put("/v1/live/config", json={"source": f"video:{video_id}", "stride_s": 0.1})
        client.post("/v1/live/start")
        assert _wait(lambda: client.get("/v1/live").json()["last_seq"] >= 5)
        started = time.monotonic()
        client.post("/v1/live/stop")

        assert time.monotonic() - started < 2.0  # no join timeout: ticks never wait for stop


def test_open_stays_are_tracked_from_every_tick(tmp_path):
    from app.platform.engine import TickResult
    from app.platform.types import Event, EventCategory

    live = LiveManager(tmp_path, deployments=None, registry=None, events=_Store(),  # type: ignore[arg-type]
                       videos=None, station_id="s1")  # type: ignore[arg-type]
    live._run_id = "boot-1"

    def tick(ts, *events):
        result = TickResult(ts)
        result.outputs["zones"] = {"events": list(events)}
        live._on_tick("boot-1", result)

    hand = {"subject": "hand:left", "track_id": "1", "zone_id": "spot"}
    tick(1.0, Event(EventCategory.ZONE_ENTERED, 0.9, "cam0", **hand))
    for i in range(200):  # many ticks: a page asking for the newest ones only would miss it
        tick(2.0 + i)
    page = live.ticks_after(0, limit=120)

    assert page["more"] and page["ticks"][0]["seq"] == 1  # oldest first, in pages
    assert page["open_stays"] == [{"node": "zones", "zone_id": "spot", "subject": "hand:left",
                                   "track_id": "1", "since": 0.9}]
    tick(300.0, Event(EventCategory.ZONE_EXITED, 299.0, "cam0", **hand))
    assert live.ticks_after(0)["open_stays"] == []


def test_a_throwing_capture_backend_is_read_again_and_live_keeps_its_run(tmp_path,
                                                                        monkeypatch):
    import app.runtime.camera_hub as camera_hub
    import app.runtime.live as live_module
    monkeypatch.setattr(live_module, "WATCH_S", 0.2)
    monkeypatch.setattr(camera_hub, "RETRY_S", 0.05)

    def explode(self):
        raise RuntimeError("capture backend crashed")

    video = write_test_video(tmp_path / "v.avi")
    with TestClient(create_app(Settings(data_dir=tmp_path / "data"))) as client:
        with video.open("rb") as fh:
            video_id = client.post("/v1/videos", files={"file": ("v.avi", fh, "video/x-msvideo")}
                                   ).json()["id"]
        client.post("/v1/deployments", json={"graph": MOTION})
        client.put("/v1/live/config", json={"source": f"video:{video_id}", "stride_s": 0.1})
        import app.runtime.sources as sources  # after the upload, which decodes with cv2
        monkeypatch.setattr(sources.cv2, "VideoCapture", FakeCapture)
        monkeypatch.setattr(FakeCapture, "read", explode)
        first = client.post("/v1/live/start").json()["run_id"]

        def failing() -> bool:
            camera = client.get("/v1/live").json()["camera"]
            return camera is not None and camera["backend_errors"] >= 3
        assert _wait(failing, timeout=5)  # the hub keeps reading it again
        status = client.get("/v1/live").json()
        assert status["run_id"] == first and status["running"]
        assert "capture backend crashed" in status["camera"]["error"]
        client.post("/v1/live/stop")


def test_the_camera_thread_counts_as_ended_even_if_closing_fails():
    from app.runtime.runner import LiveRunner

    class Broken:
        camera_id = "cam0"
        nominal_fps = 30.0

        def open(self):
            pass

        def read(self):
            return None

        def close(self):
            raise RuntimeError("driver error on close")

    from app.platform.context import Services
    from app.platform.engine import Engine
    from app.platform.graph import compile_graph, parse_graph
    from app.platform.registry import default_registry
    from app.runtime.frame_buffer import FrameBuffer

    engine = Engine(compile_graph(parse_graph(MOTION), default_registry), Services())
    runner = LiveRunner(Broken(), FrameBuffer("cam0"), engine)
    runner.start()

    assert runner.wait_for_source(2.0)
    runner.stop()
