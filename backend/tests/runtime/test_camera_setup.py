from fastapi.testclient import TestClient

from app.core.settings import Role, Settings
from app.main import create_app
from app.runtime.cameras import Camera, CameraStore, live_sources


def fake_probe(present: dict[int, tuple[bool, int, int]]):
    calls: list[int] = []

    def probe(index: int):
        calls.append(index)
        return present.get(index)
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


def test_scan_probes_usb_until_two_misses_and_never_opens_a_camera_live_uses(tmp_path):
    probe, calls = fake_probe({0: (True, 1280, 720), 2: (False, 0, 0)})
    store = CameraStore(tmp_path, probe=probe)
    found = store.scan([("v1", "line.mp4")], in_use={"1"})
    assert calls == [0, 2, 3, 4]  # 1 is Live's; 3 and 4 are absent
    assert [(f.source, f.state, f.width) for f in found.found] == [
        ("0", "free", 1280), ("1", "in_use", None), ("2", "busy", None), ("video:v1", "free", None)]
    assert [(p.name, p.count) for p in found.providers] == [("USB", 3), ("Library videos", 1)]
    assert store.last_scan() == found


def test_a_probe_error_is_reported_and_videos_are_still_listed(tmp_path):
    def broken(index: int):
        raise RuntimeError("driver crashed")
    found = CameraStore(tmp_path, probe=broken).scan([("v1", "a.mp4")], in_use=set())
    assert found.providers[0].status == "error" and "driver crashed" in found.providers[0].message
    assert [f.source for f in found.found] == ["video:v1"]


def test_scan_marks_sources_already_set_up(tmp_path):
    probe, _ = fake_probe({0: (True, 640, 480)})
    store = CameraStore(tmp_path, probe=probe)
    store.put_camera(Camera(id="webcam", source="0"))
    assert store.scan([], in_use=set()).found[0].camera == "webcam"


def test_live_sources_are_its_cameras_or_its_one_source_while_running():
    def status(running: bool, **config):
        return {"running": running, "config": config}
    assert live_sources(status(True, source="0", cameras=[])) == {"0"}
    two = [{"source": "2"}, {"source": "video:x"}]
    assert live_sources(status(True, source="0", cameras=two)) == {"2", "video:x"}
    assert live_sources(status(False, source="0")) == set()
