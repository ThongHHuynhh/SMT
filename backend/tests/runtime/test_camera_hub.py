"""The camera hub: only it opens and closes cameras; Live and the editor read views of it."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from videos import write_test_video

from app.core.settings import Settings
from app.main import create_app
from app.platform.types import Frame
from app.runtime.camera_hub import CameraBusy, CameraClosed, CameraHub
from app.runtime.frame_buffer import FrameBuffer

MOTION = {"schema_version": 1, "name": "motion", "nodes": [
    {"id": "motion", "type": "input.window", "params": {"seconds": 1.0, "sample_fps": 8}},
    {"id": "change", "type": "inference.motion"},
], "edges": [{"source": "motion", "source_port": "clip", "target": "change",
              "target_port": "clip"}]}


def wait(predicate, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def hub(tmp_path):
    video = write_test_video(tmp_path / "v.avi", frames=60)
    paths = {"v": video}

    def path(video_id: str):
        if video_id not in paths:
            raise LookupError(f"no video {video_id}")
        return paths[video_id]
    h = CameraHub(path)
    yield h
    h.close_all()


def test_a_buffer_can_grow_and_shrink_and_skip_old_frames():
    buffer = FrameBuffer("c", max_seconds=1.0, max_frames=3)
    image = np.zeros((4, 4, 3), np.uint8)
    for i in range(3):
        buffer.append(Frame("c", i, float(i) * 0.1, image))
    buffer.set_limits(5.0, 10)
    for i in range(3, 8):
        buffer.append(Frame("c", i, float(i) * 0.1, image))
    assert len(buffer) == 8 and buffer.max_seconds == 5.0
    clip = buffer.window(5.0, after_ts=0.45)
    assert clip is not None and clip.timestamps.tolist() == pytest.approx([0.5, 0.6, 0.7])
    buffer.set_limits(0.25, 10)
    assert len(buffer) == 3  # 0.5 .. 0.7


def test_only_open_cameras_can_be_read_and_views_are_the_readers_own(hub):
    with pytest.raises(CameraClosed, match="open it in Cameras"):
        hub.lease("video:v", camera_id="cam0", user="editor", seconds=2.0)
    hub.open("video:v", max_side=None)
    assert wait(lambda: (hub.latest("video:v") is not None))
    view = hub.lease("video:v", camera_id="cam0", user="editor", seconds=9.0,
                     session_prefix="run1:")
    assert view.max_seconds == 9.0  # the buffer grows to what its reader needs
    assert wait(lambda: view.window(1.0) is not None)
    clip = view.window(1.0)
    assert clip.camera_id == "cam0" and clip.session.startswith("run1:hub")
    frame = view.latest()
    assert frame is not None and frame.camera_id == "cam0"
    view.clear()  # from now on, only newer frames
    assert view.latest() is None and view.frames == 0
    assert wait(lambda: view.latest() is not None and view.frames > 0)
    [status] = hub.status()
    assert status["users"] == ["editor"] and status["source"] == "video:v"
    with pytest.raises(CameraBusy, match="the editor's test run: stop it first"):
        hub.close("video:v")
    view.release()
    view.release()  # twice is harmless
    assert hub.status()[0]["seconds"] == 4.0  # back to the default
    hub.close("video:v")
    assert hub.status() == [] and not hub.holds("video:v")


def test_live_opens_what_it_needs_and_close_names_live_first(hub):
    live = hub.lease("video:v", camera_id="cam0", user="live", seconds=2.0, open_closed=True)
    editor = hub.lease("video:v", camera_id="x", user="editor", seconds=2.0)
    with pytest.raises(CameraBusy, match="used by Live: stop Live first; the editor"):
        hub.close("video:v")
    live.release()
    editor.release()
    hub.close("video:v")
    with pytest.raises(Exception, match="no video gone"):
        hub.open("video:gone")
    with pytest.raises(ValueError):
        hub.open("C:/Windows/win.ini")  # only camera sources, never a path


def test_one_usb_camera_has_one_name_and_the_number_open_is_bounded(hub, monkeypatch):
    import app.runtime.camera_hub as camera_hub
    from app.runtime.camera_hub import valid_source
    assert valid_source(" 00 ") == "0"
    monkeypatch.setattr(camera_hub, "MAX_OPEN", 2)
    monkeypatch.setattr(camera_hub.CameraSource, "read",
                        lambda self: self._interrupted.wait(5) and None)  # no device opened
    hub.open("00")
    view = hub.lease("0", camera_id="cam0", user="live", seconds=1.0)  # the same camera
    with pytest.raises(CameraBusy, match="used by Live"):
        hub.close("000")
    hub.open("rtsp://10.0.0.1/a")
    with pytest.raises(CameraBusy, match="2 cameras are open already"):
        hub.open("rtsp://10.0.0.1/b")
    assert sorted(c["source"] for c in hub.status()) == ["0", "rtsp://10.0.0.1/a"]
    view.release()


def test_live_auto_opens_its_camera_keeps_it_open_after_stop_and_close_waits_for_stop(tmp_path):
    video = write_test_video(tmp_path / "v.avi", frames=60)
    with TestClient(create_app(Settings(data_dir=tmp_path / "data"))) as client:
        with video.open("rb") as fh:
            video_id = client.post("/v1/videos", files={"file": ("v.avi", fh, "video/x-msvideo")}
                                   ).json()["id"]
        source = f"video:{video_id}"
        client.post("/v1/deployments", json={"graph": MOTION})
        client.put("/v1/live/config", json={"source": source, "stride_s": 0.2,
                                            "max_side": None})
        assert client.post("/v1/live/start").json()["running"]
        [opened] = client.get("/v1/camera-setup/open").json()
        assert opened["source"] == source and opened["users"] == ["live"]
        refused = client.post("/v1/camera-setup/close", json={"source": source})
        assert refused.status_code == 409 and "stop Live first" in refused.json()["detail"]
        assert wait(lambda: client.get("/v1/live").json()["last_seq"] >= 3)
        picture = client.get("/v1/camera-setup/picture", params={"source": source})
        assert picture.status_code == 200 and picture.headers["X-Picture"] == "live"
        client.post("/v1/live/stop")
        [still] = client.get("/v1/camera-setup/open").json()
        assert still["users"] == [] and still["connected"]  # Live leaves it open
        assert client.post("/v1/camera-setup/close", json={"source": source}).json() == []
        bad = client.post("/v1/camera-setup/open", json={"source": "C:/x.mp4"})
        assert bad.status_code == 422


def test_a_camera_the_hub_holds_is_never_opened_again_for_a_picture(tmp_path, monkeypatch):
    import app.runtime.camera_hub as camera_hub
    import app.runtime.cameras as cameras
    grabbed: list = []
    monkeypatch.setattr(cameras, "_grab", lambda target, *a, **k: grabbed.append(target))
    monkeypatch.setattr(camera_hub.CameraSource, "read",
                        lambda self: self._interrupted.wait(5) and None)  # no frame yet
    with TestClient(create_app(Settings(data_dir=tmp_path))) as client:
        client.put("/v1/camera-setup/cameras/door", json={"source": "rtsp://10.0.0.9/x"})
        client.post("/v1/camera-setup/open", json={"source": "rtsp://10.0.0.9/x"})
        r = client.get("/v1/camera-setup/picture", params={"source": "rtsp://10.0.0.9/x"})
        assert r.status_code == 404 and grabbed == []
        client.post("/v1/camera-setup/close", json={"source": "rtsp://10.0.0.9/x"})


def test_live_reports_a_camera_that_was_open_and_down_when_it_starts(tmp_path, monkeypatch):
    import app.runtime.camera_hub as camera_hub
    import app.runtime.sources as sources

    class Dead:
        def __init__(self, *a, **k):
            pass

        def isOpened(self):  # noqa: N802 - OpenCV name
            return False

        def release(self):
            pass
    monkeypatch.setattr(sources.cv2, "VideoCapture", Dead)
    monkeypatch.setattr(camera_hub, "RETRY_S", 0.05)
    with TestClient(create_app(Settings(data_dir=tmp_path))) as client:
        client.post("/v1/camera-setup/open", json={"source": "5"})
        assert wait(lambda: client.get("/v1/camera-setup/open").json()[0]["error"])
        client.post("/v1/deployments", json={"graph": MOTION})
        client.put("/v1/live/config", json={"source": "5", "stride_s": 0.2})
        client.post("/v1/live/start")
        events = client.get("/v1/events").json()
        assert [e["category"] for e in events] == ["camera_disconnected"]
        client.post("/v1/live/stop")
