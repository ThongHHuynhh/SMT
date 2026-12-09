"""The editor's own run of the canvas, Video / image nodes, Probe nodes and peeks."""
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from videos import write_test_video

from app.core.settings import Settings
from app.main import create_app
from app.platform.graph import compile_graph, parse_graph
from app.platform.registry import default_registry
from app.platform.types import Clip, Event, EventCategory
from app.runtime.graph_inputs import GraphInputError, media_cameras
from app.runtime.peek import PROBE, picture_of, summarize


def graph(video: str, *, probe_on: str = "motion", port: str = "motion") -> dict:
    return {"schema_version": 1, "name": "t", "nodes": [
        {"id": "cam", "type": "input.media", "params": {"video": video, "seconds": 1.0,
                                                         "sample_fps": 8}},
        {"id": "motion", "type": "inference.motion"},
        {"id": "change", "type": "logic.event_on_change"},
        {"id": "store", "type": "result.event_store"},
        {"id": "probe", "type": "result.probe"},
    ], "edges": [
        {"source": "cam", "source_port": "clip", "target": "motion", "target_port": "clip"},
        {"source": "motion", "source_port": "motion", "target": "change", "target_port": "signal"},
        {"source": "change", "source_port": "events", "target": "store", "target_port": "events"},
        {"source": probe_on, "source_port": port, "target": "probe", "target_port": "value"},
    ]}


def wait(predicate, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.1)
    return False


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path))) as c:
        yield c


def upload(client, path, name):
    with path.open("rb") as fh:
        r = client.post("/v1/videos", files={"file": (name, fh, "application/octet-stream")})
    assert r.status_code == 201, r.text
    return r.json()


def test_play_once_runs_the_canvas_on_its_video_and_shows_every_node(client, tmp_path):
    video = upload(client, write_test_video(tmp_path / "v.avi", frames=120), "v.avi")["id"]
    started = client.post("/v1/editor/run", json={"graph": graph(video), "mode": "once",
                                                    "stride_s": 0.2})
    assert started.status_code == 200, started.text
    assert wait(lambda: not client.get("/v1/editor/run").json()["running"])
    s = client.get("/v1/editor/run").json()
    assert s["error"] is None and s["sources"] == {"cam0": f"video:{video}"}
    nodes = s["nodes"]
    assert nodes["cam"]["status"] == "ok" and nodes["cam"]["picture"] is True
    assert nodes["cam"]["summary"]["clip"]["type"] == "Clip"
    assert nodes["store"]["status"] == "preview_blocked"  # nothing is stored
    assert nodes["probe"]["summary"]["value"]["type"] == "Signal"
    pic = client.get("/v1/editor/picture/cam", params={"side": 64})
    assert pic.status_code == 200 and pic.content[:2] == b"\xff\xd8"
    assert client.get("/v1/editor/picture/motion").status_code == 404  # no picture there
    assert client.get("/v1/events").json() == []


def test_continuous_runs_until_stopped(client, tmp_path):
    video = upload(client, write_test_video(tmp_path / "v.avi", frames=120), "v.avi")["id"]
    client.post("/v1/editor/run", json={"graph": graph(video), "mode": "continuous",
                                        "stride_s": 0.1})
    assert wait(lambda: client.get("/v1/editor/run").json()["seq"] >= 3)
    stopped = client.post("/v1/editor/stop").json()
    assert stopped["running"] is False and stopped["seq"] >= 3


def test_a_camera_without_a_picture_is_refused_with_how_to_fix_it(client):
    g = {"schema_version": 1, "nodes": [{"id": "w", "type": "input.window"}], "edges": []}
    r = client.post("/v1/editor/run", json={"graph": g})
    detail = r.json()["detail"]
    assert r.status_code == 422 and "camera 0 is closed: open it in Cameras" in detail
    assert "add a Video / image node" in detail
    assert client.get("/v1/camera-setup/open").json() == []  # the editor never opens one
    bad = client.post("/v1/editor/run", json={"graph": {"schema_version": 1, "nodes": [
        {"id": "x", "type": "no.such"}], "edges": []}})
    assert bad.status_code == 422 and bad.json()["detail"]["issues"]


def test_a_picture_uploads_as_a_short_looping_video(client, tmp_path):
    image = np.zeros((40, 60, 3), np.uint8)
    image[:, :30] = (0, 200, 0)
    path = tmp_path / "still.png"
    cv2.imwrite(str(path), image)
    v = upload(client, path, "still.png")
    assert (v["name"], v["width"], v["height"]) == ("still.png", 60, 40)
    assert (v["frames"], v["fps"]) == (10, 5.0)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a picture")
    with bad.open("rb") as fh:
        r = client.post("/v1/videos", files={"file": ("bad.png", fh, "image/png")})
    assert r.status_code == 422


def test_live_plays_the_video_of_a_video_image_node(client, tmp_path):
    video = upload(client, write_test_video(tmp_path / "v.avi", frames=120), "v.avi")["id"]
    assert client.post("/v1/deployments", json={"graph": graph(video)}).status_code == 201
    client.put("/v1/live/config", json={"source": "7", "max_side": None, "stride_s": 0.2})
    client.post("/v1/live/start")
    assert wait(lambda: client.get("/v1/live").json()["last_seq"] >= 2)  # USB 7 never opened
    assert client.get("/v1/live/frame.jpg").status_code == 200
    assert client.get("/v1/camera-setup/open").json() == []  # a Video / image node's file
    client.post("/v1/live/stop")


def test_the_editor_reads_a_camera_opened_in_cameras_and_never_closes_it(client, tmp_path):
    video = upload(client, write_test_video(tmp_path / "v.avi", frames=120), "v.avi")["id"]
    source = f"video:{video}"
    client.put("/v1/camera-setup/cameras/cam0", json={"source": source, "max_side": None})
    g = {"schema_version": 1, "nodes": [{"id": "w", "type": "input.window",
                                         "params": {"seconds": 1.0}}], "edges": []}
    closed = client.post("/v1/editor/run", json={"graph": g, "mode": "once"})
    assert closed.status_code == 422 and "open it in Cameras" in closed.json()["detail"]
    opened = client.post("/v1/camera-setup/open", json={"source": source})
    assert [c["source"] for c in opened.json()] == [source]
    assert wait(lambda: client.get("/v1/camera-setup/open").json()[0]["frames"] > 10)
    r = client.post("/v1/editor/run", json={"graph": g, "mode": "continuous", "stride_s": 0.2})
    assert r.status_code == 200, r.text
    assert wait(lambda: client.get("/v1/editor/run").json()["nodes"].get("w", {})
                .get("status") == "ok")
    assert client.get("/v1/camera-setup/open").json()[0]["users"] == ["editor"]
    busy = client.post("/v1/camera-setup/close", json={"source": source})
    assert busy.status_code == 409 and "editor" in busy.json()["detail"]
    s = client.post("/v1/editor/stop").json()
    assert s["sources"] == {"cam0": f"camera:{source}"}
    status = client.get("/v1/camera-setup/open").json()
    assert status[0]["users"] == [] and status[0]["connected"]  # still open after the run
    assert client.post("/v1/camera-setup/close", json={"source": source}).json() == []


def test_two_videos_on_one_camera_are_refused():
    g = parse_graph({"schema_version": 1, "nodes": [
        {"id": "a", "type": "input.media", "params": {"video": "a" * 12}},
        {"id": "b", "type": "input.media", "params": {"video": "b" * 12}}], "edges": []})
    with pytest.raises(GraphInputError, match="two different videos"):
        media_cameras(compile_graph(g, default_registry))


def test_summaries_stay_small_and_pictures_are_found():
    clip = Clip("cam0", np.zeros((3, 4, 5, 3), np.uint8), np.array([0.0, 0.5, 1.0]))
    s = summarize(clip)
    assert s["frames"] == 3 and s["size"] == [5, 4]
    many = summarize(list(range(50)))
    assert many["len"] == 50 and len(many["first"]) == 5
    assert len(summarize(list(range(50)), PROBE)["first"]) == 20
    e = summarize(Event(EventCategory.COUNTED, 1.0, "cam0", evidence={"n": float("nan")}))
    assert e["category"] == "counted" and e["evidence"]["n"] == "nan"
    assert summarize("x" * 500).endswith("…")
    assert picture_of([None, clip]) is not None and picture_of({"a": 1}) is None


def test_a_run_that_ends_by_itself_drops_its_async_work(client, tmp_path):
    video = upload(client, write_test_video(tmp_path / "v.avi", frames=120), "v.avi")["id"]
    client.post("/v1/editor/run", json={"graph": graph(video), "mode": "once", "stride_s": 0.2})
    assert wait(lambda: not client.get("/v1/editor/run").json()["running"])
    run = client.app.state.editor._last_run
    assert run is not None and run.engine.closed
