import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.settings import Role, Settings
from app.main import create_app
from app.runtime.cameras import Camera, CameraStore, Probed, camera_for
from app.runtime.live import CameraConfig, LiveConfig


def frame(w: int, h: int) -> np.ndarray:
    return np.full((h, w, 3), 128, np.uint8)


def fake_probe(present: dict[int, np.ndarray | None]):
    calls: list[int] = []

    def probe(index: int):
        calls.append(index)
        return Probed(present[index]) if index in present else None
    return probe, calls


def test_cameras_and_stations_round_trip_and_keep_one_station_per_camera(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path))) as client:
        assert client.get("/v1/camera-setup").json() == {"schema_version": 1, "cameras": [],
                                                          "stations": [], "scan": None}
        line1 = client.put("/v1/camera-setup/stations/line1", json={"name": "Line 1"})
        assert line1.status_code == 200
        r = client.put("/v1/camera-setup/cameras/webcam", json={"source": "0", "station": "line1"})
        assert r.status_code == 200, r.text
        assert r.json()["cameras"][0] == {"id": "webcam", "name": "", "source": "0",
                                          "max_side": 960, "station": "line1"}
        # Moving a camera is one write of its station field: it can never be in two.
        client.put("/v1/camera-setup/stations/line2", json={})
        r = client.put("/v1/camera-setup/cameras/webcam", json={"source": "0", "station": "line2"})
        assert [c["station"] for c in r.json()["cameras"]] == ["line2"]
        # Same PUT twice: same result.
        again = client.put("/v1/camera-setup/cameras/webcam",
                           json={"source": "0", "station": "line2"})
        assert again.json() == r.json()


def test_bad_setups_are_refused_with_a_reason(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path))) as client:
        client.put("/v1/camera-setup/cameras/a", json={"source": "0"})
        same = client.put("/v1/camera-setup/cameras/b", json={"source": "0"})
        assert same.status_code == 422 and "same source" in same.json()["detail"]
        nowhere = client.put("/v1/camera-setup/cameras/b", json={"source": "1", "station": "x"})
        assert nowhere.status_code == 422 and "no station x" in nowhere.json()["detail"]
        for camera_id, source in [("b", "C:/x.mp4"), ("con", "1"), ("A", "1")]:  # A: a, on Windows
            put = client.put(f"/v1/camera-setup/cameras/{camera_id}", json={"source": source})
            assert put.status_code == 422
        assert [c["id"] for c in client.get("/v1/camera-setup").json()["cameras"]] == ["a"]


def test_deleting_a_station_keeps_its_cameras_in_no_station(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path))) as client:
        client.put("/v1/camera-setup/stations/s1", json={})
        client.put("/v1/camera-setup/cameras/a", json={"source": "0", "station": "s1"})
        r = client.delete("/v1/camera-setup/stations/s1").json()
        assert r["stations"] == [] and r["cameras"][0]["station"] is None
        assert client.delete("/v1/camera-setup/stations/s1").status_code == 200  # already gone
        assert client.delete("/v1/camera-setup/cameras/a").json()["cameras"] == []


def test_a_cloud_server_has_no_camera_setup(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, role=Role.CLOUD))) as client:
        assert client.get("/v1/camera-setup").status_code == 409


def test_scan_probes_usb_until_two_misses_and_never_opens_an_open_camera(tmp_path):
    probe, calls = fake_probe({0: frame(1280, 720), 2: None})
    store = CameraStore(tmp_path, probe=probe)
    found = store.scan([("v1", "line.mp4"), ("v2", "b.mp4")], in_use={"1", "video:v2"})
    assert calls == [0, 2, 3, 4]  # 1 is open; 3 and 4 are absent
    assert [(f.source, f.state, f.width) for f in found.found] == [
        ("0", "free", 1280), ("1", "in_use", None), ("2", "busy", None), ("video:v1", "free", None),
        ("video:v2", "in_use", None)]
    assert [(p.name, p.count) for p in found.providers] == [("USB", 3), ("Library videos", 2)]
    assert store.last_scan() == found


def test_a_probe_error_is_reported_and_videos_are_still_listed(tmp_path):
    def broken(index: int):
        raise RuntimeError("driver crashed")
    found = CameraStore(tmp_path, probe=broken).scan([("v1", "a.mp4")], in_use=set())
    assert found.providers[0].status == "error" and "driver crashed" in found.providers[0].message
    assert [f.source for f in found.found] == ["video:v1"]


def test_scan_marks_sources_already_set_up(tmp_path):
    probe, _ = fake_probe({0: frame(640, 480)})
    store = CameraStore(tmp_path, probe=probe)
    store.put_camera(Camera(id="webcam", source="0"))
    assert store.scan([], in_use=set()).found[0].camera == "webcam"


def test_a_workflow_camera_is_found_in_live_settings_then_cameras_then_live_source(tmp_path):
    store = CameraStore(tmp_path, probe=lambda i: None)
    store.put_camera(Camera(id="webcam", source="3", max_side=640))
    one = LiveConfig(source="0", max_side=800)
    assert camera_for("webcam", one, store) == ("3", 640)  # set up under that name
    assert camera_for("cam0", one, store) == ("0", 800)  # Live's one source
    listed = LiveConfig(source="0", cameras=[CameraConfig(id="webcam", source="2")])
    assert camera_for("webcam", listed, store) == ("2", 960)  # Live's list comes first
    assert camera_for("cam9", listed, store) is None  # a camera list has no catch-all


def test_a_usb_camera_picture_comes_from_its_last_scan_only(tmp_path):
    probe, calls = fake_probe({0: frame(1280, 720), 1: None})
    store = CameraStore(tmp_path, probe=probe)
    no_video = lambda video_id: tmp_path / "none.mp4"  # noqa: E731
    assert store.picture("0", no_video) is None  # before a scan: nothing, and no open
    assert calls == []
    store.scan([], in_use=set())
    shot = store.picture("0", no_video)
    picture = cv2.imdecode(np.frombuffer(shot.jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape[:2] == (180, 320)  # longest side 320
    assert store.picture("1", no_video) is None  # busy: no picture
    probed = len(calls)
    store.picture("0", no_video)
    assert len(calls) == probed  # asking again never opens the camera


def test_a_video_picture_is_read_from_its_file(tmp_path, test_video):
    store = CameraStore(tmp_path, probe=lambda i: None)
    shot = store.picture("video:abc", lambda video_id: test_video)
    assert shot is not None and shot.jpeg.startswith(bytes([0xFF, 0xD8]))  # JPEG
    def gone(video_id: str):
        raise LookupError(video_id)
    assert CameraStore(tmp_path, probe=lambda i: None).picture("video:x", gone) is None


def test_the_picture_route_says_where_the_picture_came_from(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path))) as client:
        probe, _ = fake_probe({0: frame(640, 480)})
        client.app.state.cameras = CameraStore(tmp_path / "cameras", probe=probe)
        assert client.get("/v1/camera-setup/picture", params={"source": "0"}).status_code == 404
        client.post("/v1/camera-setup/scan")
        r = client.get("/v1/camera-setup/picture", params={"source": "0"})
        assert r.status_code == 200 and r.headers["X-Picture"] == "scan"
        assert r.headers["content-type"] == "image/jpeg"
        missing = client.get("/v1/camera-setup/picture", params={"source": "video:nope"})
        assert missing.status_code == 404


def test_only_streams_set_up_as_cameras_are_ever_opened_for_a_picture(tmp_path, monkeypatch):
    import app.runtime.cameras as cameras
    opened: list = []
    monkeypatch.setattr(cameras, "_grab", lambda target, *a, **k: opened.append(target))
    store = CameraStore(tmp_path, probe=lambda i: None)
    no_video = lambda video_id: tmp_path / "none.mp4"  # noqa: E731
    for source in ["rtsp://10.0.0.9/x", "C:/Windows/win.ini", "file:///etc/passwd", "../x.avi"]:
        assert store.picture(source, no_video) is None
    assert opened == []
    store.put_camera(Camera(id="door", source="rtsp://10.0.0.9/x"))
    store.picture("rtsp://10.0.0.9/x", no_video)
    assert opened == ["rtsp://10.0.0.9/x"]
