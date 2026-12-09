import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.settings import Settings
from app.main import REPO_ROOT, create_app
from app.runtime.jobs import RunManager

DEMO = json.loads((REPO_ROOT / "configs" / "graphs" / "motion-demo.json").read_text())


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path))) as test_client:
        yield test_client


def upload(client: TestClient, path: Path, name: str = "square.avi") -> dict:
    with path.open("rb") as handle:
        response = client.post("/v1/videos", files={"file": (name, handle, "video/x-msvideo")})
    assert response.status_code == 201, response.text
    return response.json()


def wait_for(client: TestClient, run_id: str, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = client.get(f"/v1/runs/{run_id}").json()
        if run["status"] in ("done", "failed"):
            return run
        time.sleep(0.1)
    raise AssertionError(f"run {run_id} did not finish")


def test_upload_probe_stream_and_delete_video(client, test_video):
    video = upload(client, test_video)

    assert (video["fps"], video["frames"], video["width"]) == (30.0, 120, 64)
    assert client.get("/v1/videos").json()[0]["id"] == video["id"]
    partial = client.get(f"/v1/videos/{video['id']}/file", headers={"Range": "bytes=0-99"})
    assert partial.status_code == 206 and len(partial.content) == 100
    assert client.delete(f"/v1/videos/{video['id']}").status_code == 204
    assert client.get(f"/v1/videos/{video['id']}/file").status_code == 404


def test_upload_rejects_non_video(client, tmp_path):
    fake = tmp_path / "notes.mp4"
    fake.write_bytes(b"not a video")
    with fake.open("rb") as handle:
        response = client.post("/v1/videos", files={"file": ("notes.mp4", handle, "video/mp4")})

    assert response.status_code == 422
    assert client.get("/v1/videos").json() == []


def test_labels_are_validated_against_procedure_and_duration(client, test_video):
    video = upload(client, test_video)
    procedure = {"id": "glasses", "name": "Fold glasses",
                 "steps": [{"id": "pick", "name": "Pick"}, {"id": "fold", "name": "Fold"}]}
    assert client.put("/v1/procedures/glasses", json=procedure).status_code == 200
    url = f"/v1/videos/{video['id']}/labels"

    def put(segments):
        return client.put(url, json={"video_id": video["id"], "procedure_id": "glasses",
                                     "role": "test", "segments": segments})

    bad = put([{"step_id": "pick", "start_s": 0.0, "end_s": 2.0},
               {"step_id": "fold", "start_s": 1.5, "end_s": 3.0},
               {"step_id": "nope", "start_s": 3.0, "end_s": 9.0}])
    good = put([{"step_id": "fold", "start_s": 2.0, "end_s": 3.5},
                {"step_id": "pick", "start_s": 0.5, "end_s": 2.0}])

    assert bad.status_code == 422
    assert all(word in bad.json()["detail"] for word in ("overlaps", "unknown step", "after"))
    assert good.status_code == 200
    assert [s["step_id"] for s in client.get(url).json()["segments"]] == ["pick", "fold"]


def test_graph_library_is_seeded_and_saves_drafts(client):
    assert "motion-demo" in [g["name"] for g in client.get("/v1/graphs").json()]
    draft = {"nodes": [{"id": "x", "type": "not-a-node"}]}

    assert client.put("/v1/graphs/draft-1", json=draft).status_code == 200
    assert client.get("/v1/graphs/draft-1").json()["nodes"][0]["type"] == "not-a-node"
    assert client.put("/v1/graphs/bad name", json=draft).status_code == 422
    assert client.delete("/v1/graphs/draft-1").status_code == 204



def test_a_deleted_example_graph_stays_deleted_after_a_restart(tmp_path):
    from app.library.graphs import GraphLibrary

    seed = REPO_ROOT / "configs" / "graphs"
    library = GraphLibrary(tmp_path, seed_dir=seed)
    assert "motion-demo" in [g["name"] for g in library.list()]
    library.delete("motion-demo")
    again = GraphLibrary(tmp_path, seed_dir=seed)  # the server starting again
    names = [g["name"] for g in again.list()]
    assert "motion-demo" not in names and "zones-hands" in names  # others still seeded
    assert ".removed-examples" not in " ".join(names)

def test_run_replays_video_and_returns_a_timeline(client, test_video):
    video = upload(client, test_video)

    started = client.post("/v1/runs", json={"video_id": video["id"], "graph_name": "motion-demo",
                                            "stride_s": 0.25, "max_side": None})
    assert started.status_code == 202
    run = wait_for(client, started.json()["id"])

    assert run["status"] == "done", run["error"]
    assert run["progress"] == 1.0
    categories = [e["category"] for tick in run["ticks"]
                  for e in tick["outputs"].get("change", {}).get("events", [])]
    assert categories == ["motion_started", "motion_stopped"]
    assert {"value", "score"} <= set(run["ticks"][-1]["outputs"]["motion"]["motion"])
    assert client.get("/v1/events").json() == []  # preview runs store nothing
    assert "ticks" not in client.get("/v1/runs").json()[0]


def test_run_rejects_bad_requests(client, test_video):
    video = upload(client, test_video)

    assert client.post("/v1/runs", json={"video_id": "ffffffffffff",
                                         "graph_name": "motion-demo"}).status_code == 404
    assert client.post("/v1/runs", json={"video_id": video["id"],
                                         "graph": {"nodes": []}}).status_code == 422
    assert client.post("/v1/runs", json={"video_id": video["id"],
                                         "graph_name": "missing"}).status_code == 404


def test_runs_interrupted_by_a_restart_are_marked_failed(tmp_path, test_video):
    with TestClient(create_app(Settings(data_dir=tmp_path))) as client:
        video = upload(client, test_video)
    root = tmp_path / "runs"
    stale = {"id": "abc123abc123", "status": "running", "progress": 0.4,
             "video_id": video["id"], "graph": DEMO, "stride_s": 0.5, "max_side": 640,
             "store_events": False, "created_at": "2026-11-30T00:00:00Z"}
    (root / "abc123abc123.json").write_text(json.dumps(stale), encoding="utf-8")

    with TestClient(create_app(Settings(data_dir=tmp_path))) as client:
        run = client.get("/v1/runs/abc123abc123").json()

    assert run["status"] == "failed" and "restart" in run["error"]
    assert isinstance(RunManager, type)


def test_reserved_and_malformed_names_are_rejected(client):
    graph = {"nodes": [{"id": "x", "type": "input.window"}]}
    procedure = {"id": "CON", "name": "x", "steps": []}

    assert client.put("/v1/graphs/CON", json=graph).status_code == 422
    assert client.put("/v1/graphs/ok%0A", json=graph).status_code == 422
    assert client.put("/v1/procedures/CON", json=procedure).status_code == 422


def test_still_image_renamed_as_video_is_rejected(client, tmp_path):
    import cv2
    import numpy as np

    image = tmp_path / "photo.png"
    cv2.imwrite(str(image), np.full((32, 32, 3), 200, np.uint8))
    with image.open("rb") as handle:
        response = client.post("/v1/videos", files={"file": ("photo.mp4", handle, "video/mp4")})

    assert response.status_code == 422


def test_upload_over_the_limit_is_413_and_leaves_nothing(tmp_path, test_video):
    with TestClient(create_app(Settings(data_dir=tmp_path, max_upload_mb=0))) as client:
        with test_video.open("rb") as handle:
            response = client.post("/v1/videos", files={"file": ("a.avi", handle, "video/avi")})
        assert response.status_code == 413
        assert client.get("/v1/videos").json() == []
    assert list((tmp_path / "videos").iterdir()) == []


def test_tiny_stride_and_tick_budget_are_rejected(client, test_video):
    video = upload(client, test_video)
    body = {"video_id": video["id"], "graph_name": "motion-demo"}

    assert client.post("/v1/runs", json={**body, "stride_s": 1e-300}).status_code == 422
    from app.runtime import jobs
    original = jobs.MAX_TICKS
    jobs.MAX_TICKS = 3
    try:
        assert client.post("/v1/runs", json={**body, "stride_s": 0.5}).status_code == 422
    finally:
        jobs.MAX_TICKS = original


def test_worker_keeps_going_after_a_run_crashes(client, test_video, monkeypatch):
    video = upload(client, test_video)
    manager = client.app.state.runs
    real = manager._execute
    calls = {"n": 0}

    def flaky(run):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("disk full")
        real(run)

    monkeypatch.setattr(manager, "_execute", flaky)
    body = {"video_id": video["id"], "graph_name": "motion-demo", "stride_s": 0.5}
    client.post("/v1/runs", json=body)
    second = client.post("/v1/runs", json=body).json()

    assert wait_for(client, second["id"])["status"] == "done"
