"""F3: teach from labelled demos, recognise steps, score against labelled tests.

The pipeline test uses generated videos with two visibly different actions and
the classical baseline encoder, so it checks the plumbing, not model quality.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.nodes  # noqa: F401 - registers built-in nodes
from app import cli
from app.core.settings import Settings, get_settings
from app.learning.benchmark import (
    Span,
    edit_score,
    evaluate_video,
    segment_counts,
    segmental_f1,
)
from app.learning.matching import Matcher, Method
from app.learning.prototypes import PrototypeSet, upstream_graph, window_label
from app.library.annotations import Segment
from app.main import create_app
from app.platform.context import ExecutionMode, NodeContext, Services
from app.platform.graph import parse_graph
from app.platform.registry import default_registry
from app.platform.types import IDLE, UNKNOWN, ActionScores

FPS = 30
# (step, seconds): idle, slide (red, horizontal), idle, lift (blue, vertical), idle
SCRIPT = [(IDLE, 1.5), ("slide", 2.5), (IDLE, 1.5), ("lift", 2.5), (IDLE, 1.5)]


def write_action_video(path: Path, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), FPS, (96, 72))
    segments, t = [], 0.0
    for step, seconds in SCRIPT:
        n = int(seconds * FPS)
        speed = rng.uniform(2.0, 3.0)
        for i in range(n):
            frame = np.full((72, 96, 3), 40, np.uint8)
            if step == "slide":
                x = int(5 + (i * speed) % 70)
                frame[30:45, x:x + 15] = (0, 0, 230)
            elif step == "lift":
                y = int(5 + (i * speed) % 50)
                frame[y:y + 15, 40:55] = (230, 0, 0)
            writer.write(frame)
        if step != IDLE:
            segments.append({"step_id": step, "start_s": t, "end_s": t + n / FPS})
        t += n / FPS
    writer.release()
    return segments


GRAPH = {
    "name": "steps",
    "nodes": [
        {"id": "win", "type": "input.window", "params": {"seconds": 1.0, "sample_fps": 10}},
        {"id": "model", "type": "inference.video_embed", "params": {"model": "color-motion"}},
        {"id": "match", "type": "inference.match_action",
         "params": {"prototypes": "toy", "unknown_threshold": 0.3}},
        {"id": "acts", "type": "logic.action_events"},
    ],
    "edges": [
        {"source": "win", "source_port": "clip", "target": "model", "target_port": "clip"},
        {"source": "model", "source_port": "embedding", "target": "match",
         "target_port": "embedding"},
        {"source": "match", "source_port": "scores", "target": "acts", "target_port": "scores"},
    ],
}


@pytest.fixture
def library(tmp_path, monkeypatch):
    """A data folder with 2 demo and 1 test video, labelled through the API."""
    monkeypatch.setenv("VI_DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    with TestClient(create_app(Settings(data_dir=tmp_path / "data"))) as client:
        procedure = {"id": "toy", "name": "Toy", "steps": [{"id": "slide", "name": "Slide"},
                                                           {"id": "lift", "name": "Lift"}]}
        client.put("/v1/procedures/toy", json=procedure)
        ids = {}
        for role, seed in (("demo", 1), ("demo", 2), ("test", 3)):
            path = tmp_path / f"{role}{seed}.avi"
            segments = write_action_video(path, seed)
            with path.open("rb") as handle:
                video = client.post("/v1/videos", files={"file": (path.name, handle)}).json()
            labels = {"video_id": video["id"], "procedure_id": "toy", "role": role,
                      "segments": segments}
            assert client.put(f"/v1/videos/{video['id']}/labels", json=labels).status_code == 200
            ids[f"{role}{seed}"] = video["id"]
    graph_path = tmp_path / "steps.json"
    graph_path.write_text(json.dumps(GRAPH))
    yield {"data": tmp_path / "data", "graph": graph_path, "ids": ids}
    get_settings.cache_clear()


def test_teach_then_benchmark_recognises_both_steps(library, capsys, tmp_path):
    assert cli.main(["teach", "toy", "--graph", str(library["graph"]), "--procedure", "toy"]) == 0
    taught = json.loads(capsys.readouterr().out)
    assert set(taught["references"]) == {"slide", "lift", IDLE}

    report_path = tmp_path / "report.json"
    assert cli.main(["benchmark", "--graph", str(library["graph"]), "--procedure", "toy",
                     "--out", str(report_path)]) == 0
    overall = json.loads(report_path.read_text())["overall"]
    assert overall["videos"] == 1
    assert overall["macro_f1"] >= 80, overall
    assert overall["edit"] >= 80, overall


def test_swapping_the_model_node_after_teaching_fails_clearly(library, capsys):
    cli.main(["teach", "toy", "--graph", str(library["graph"]), "--procedure", "toy"])
    swapped = json.loads(json.dumps(GRAPH))
    swapped["nodes"][1]["params"] = {"size": 64}  # different settings -> different vectors
    path = library["graph"].with_name("swapped.json")
    path.write_text(json.dumps(swapped))

    assert cli.main(["benchmark", "--graph", str(path), "--procedure", "toy"]) == 2
    assert "different window, crop or model settings" in capsys.readouterr().err


def test_benchmark_refuses_demo_videos_and_wrong_roles(library, capsys):
    graph = str(library["graph"])
    cli.main(["teach", "toy", "--graph", graph, "--procedure", "toy"])
    capsys.readouterr()

    assert cli.main(["benchmark", "--graph", graph, "--procedure", "toy",
                     "--videos", library["ids"]["demo1"]]) == 2
    assert "labelled demo" in capsys.readouterr().err


def test_runs_refuse_prototypes_from_another_pipeline(library):
    cli.main(["teach", "toy", "--graph", str(library["graph"]), "--procedure", "toy"])
    changed = json.loads(json.dumps(GRAPH))
    changed["nodes"][0]["params"]["seconds"] = 1.5  # other window -> other vectors
    with TestClient(create_app(Settings(data_dir=library["data"]))) as client:
        video_id = library["ids"]["test3"]
        refused = client.post("/v1/runs", json={"video_id": video_id, "graph": changed})
        accepted = client.post("/v1/runs", json={"video_id": video_id, "graph": GRAPH})

    assert refused.status_code == 422 and "teach it again" in refused.json()["detail"]
    assert accepted.status_code == 202


def test_window_labels_follow_coverage():
    segments = [Segment(step_id="a", start_s=1.0, end_s=3.0)]

    assert window_label(segments, 1.5, 2.5) == "a"
    assert window_label(segments, 3.5, 4.5) == IDLE
    assert window_label(segments, 2.6, 3.6) is None  # straddles the boundary


def test_matcher_knn_prototype_and_unknown():
    vectors = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    protos = PrototypeSet("p", "enc", "proc", ["a", "a", "b", "b"], vectors)

    for method in (Method.KNN, Method.PROTOTYPE):
        matcher = Matcher(protos, method=method, k=2, unknown_threshold=0.8)
        assert matcher.label(matcher.scores(np.array([1, 0], np.float32))) == "a"
        assert matcher.label(matcher.scores(np.array([0.7071, -0.7071], np.float32))) == UNKNOWN


def test_metrics_on_known_sequences():
    truth = [Span("a", 0, 2), Span(IDLE, 2, 3), Span("b", 3, 5)]

    assert edit_score(truth, truth) == 100.0
    assert segmental_f1(truth, truth, 0.5) == 100.0
    assert edit_score([Span("b", 0, 5)], truth) == 50.0
    report = evaluate_video([(t + 0.5, "a" if t < 2 else IDLE) for t in np.arange(0, 5, 0.5)],
                            [Segment(step_id="a", start_s=0, end_s=2),
                             Segment(step_id="b", start_s=3, end_s=5)],
                            window_s=0.5, stride_s=0.5, duration_s=5.0)
    assert report["per_class_f1"]["a"] == 100.0
    assert report["per_class_f1"]["b"] == 0.0


def test_benchmark_counts_the_tail_and_missing_predictions():
    segments = [Segment(step_id="a", start_s=0.0, end_s=1.0),
                Segment(step_id="b", start_s=4.2, end_s=5.0)]  # after the last prediction
    report = evaluate_video([(1.0, "a"), (1.5, IDLE), (2.0, IDLE)], segments,
                            window_s=1.0, stride_s=0.5, duration_s=5.0)

    assert report["missing_rate"] > 50
    assert report["per_class_f1"]["b"] == 0.0
    assert report["f1@50"] < 100


def test_segment_f1_pools_counts_over_videos_like_ms_tcn():
    from app.learning.benchmark import summarise

    one = [Span("a", 0, 1)]
    nine = [Span(f"s{i}", i, i + 1) for i in range(9)]

    def video(pred, truth):
        counts = {k: segment_counts(pred, truth, t) for k, t in
                  (("f1@10", 0.1), ("f1@25", 0.25), ("f1@50", 0.5))}
        return {"truth": [], "pred": [], "edit": 0.0, "segment_counts": counts,
                "live_macro_f1": 0.0}

    pooled = summarise({"v1": video(one, one), "v2": video([], nine)})
    assert pooled["f1@50"] == pytest.approx(18.18, abs=0.01)


def test_action_events_smooth_and_report_transitions():
    spec = default_registry.get("logic.action_events")
    assert spec is not None
    params = spec.params.model_validate({"confirm_ticks": 2})
    ctx = NodeContext("a", 0, ExecutionMode.PREVIEW, Services(), spec.state_factory(params))
    emitted = []
    labels = ["a", "b", "a", "a", "a", UNKNOWN, UNKNOWN, "a", "a",  # occlusion, same step back
              UNKNOWN, UNKNOWN, "b", "b", IDLE, IDLE]  # occlusion, then another step
    for t, label in enumerate(labels):
        out = spec.handler(ctx, {"scores": ActionScores(float(t), "cam0", label, {})}, params)
        emitted += [(e.category.value, e.observed_action, e.verification.value)
                    for e in out["events"]]

    assert emitted == [("action_started", "a", "not_applicable"),
                       ("action_uncertain", "a", "unknown"),
                       ("action_uncertain", "a", "unknown"),
                       ("action_completed", "a", "unknown"),
                       ("action_started", "b", "not_applicable"),
                       ("action_completed", "b", "not_applicable")]


def test_baseline_size_must_fit_the_motion_grid():
    spec = default_registry.get("inference.video_embed")
    assert spec is not None
    with pytest.raises(ValueError):
        spec.params.model_validate({"model": "color-motion", "size": 33})


def test_upstream_graph_keeps_only_what_the_model_needs():
    sub = upstream_graph(parse_graph(GRAPH), "model")

    assert [n.id for n in sub.nodes] == ["win", "model"]
    assert len(sub.edges) == 1


@pytest.mark.skipif("not __import__('importlib').util.find_spec('torch')",
                    reason="needs the ml extra")
def test_vjepa2_encodes_a_real_clip_when_available(test_video):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache("facebook/vjepa2-vitl-fpc64-256", "config.json"),
                      str):
        pytest.skip("V-JEPA 2 weights not downloaded")
    from app.models.video_encoder.vjepa2 import VJepa2Encoder

    cap = cv2.VideoCapture(str(test_video))
    frames = [cap.read()[1] for _ in range(16)]
    vectors = VJepa2Encoder("vitl").encode([np.stack(frames)])

    assert vectors.shape == (1, 1024)
    assert np.linalg.norm(vectors[0]) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.skipif("not __import__('importlib').util.find_spec('torch')",
                    reason="needs the ml extra")
def test_vjepa2_preprocessing_keeps_the_frame_edges():
    pytest.importorskip("torchvision")
    from transformers import AutoVideoProcessor

    from app.models.video_encoder.vjepa2 import CHECKPOINTS, INPUT_SIZE, _resample
    repo, revision = CHECKPOINTS["vitl"]
    try:
        processor = AutoVideoProcessor.from_pretrained(repo, revision=revision,
                                                       local_files_only=True)
    except OSError:
        pytest.skip("V-JEPA 2 processor not downloaded")
    clip = np.zeros((4, 90, 160, 3), np.uint8)
    clip[:, :, :4] = 255  # bright bar on the left edge
    clip[:, :, -4:] = 255  # and the right edge
    video = np.ascontiguousarray(_resample(clip, 4))
    pixels = processor([video], return_tensors="pt", do_center_crop=False,
                       size={"height": INPUT_SIZE, "width": INPUT_SIZE})["pixel_values_videos"]
    middle_row = pixels[0, 0, 0, INPUT_SIZE // 2]

    assert float(middle_row[0]) > 1.0 and float(middle_row[-1]) > 1.0


def _wait_job(client, job_id, timeout=60.0):
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/v1/learning/jobs/{job_id}").json()
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} did not finish: {job}")


def test_teach_and_benchmark_through_the_api(library):
    with TestClient(create_app(Settings(data_dir=library["data"]))) as client:
        assert client.put("/v1/graphs/steps", json=GRAPH).status_code == 200
        assert client.get("/v1/prototypes").json() == []

        job = client.post("/v1/learning/teach", json={
            "name": "toy", "graph_name": "steps", "procedure_id": "toy"})
        assert job.status_code == 202, job.text
        taught = _wait_job(client, job.json()["id"])
        assert taught["status"] == "done", taught
        assert taught["progress"] == 1.0
        assert set(taught["result"]["references"]) == {"slide", "lift", IDLE}

        sets = client.get("/v1/prototypes").json()
        assert [s["name"] for s in sets] == ["toy"]
        assert sets[0]["procedure_id"] == "toy" and sets[0]["references"]["slide"] > 0
        assert {s["video_id"] for s in sets[0]["sources"]} == {
            library["ids"]["demo1"], library["ids"]["demo2"]}

        job = client.post("/v1/learning/benchmark", json={"graph_name": "steps",
                                                         "procedure_id": "toy"})
        assert job.status_code == 202, job.text
        scored = _wait_job(client, job.json()["id"])
        assert scored["status"] == "done", scored
        assert scored["result"]["overall"]["macro_f1"] >= 80
        listed = client.get("/v1/learning/jobs").json()
        assert [j["kind"] for j in listed] == ["benchmark", "teach"]


def test_learning_jobs_refuse_bad_requests_up_front(library):
    with TestClient(create_app(Settings(data_dir=library["data"]))) as client:
        client.put("/v1/graphs/steps", json=GRAPH)
        no_graph = client.post("/v1/learning/teach", json={
            "name": "toy", "graph_name": "nope", "procedure_id": "toy"})
        no_demos = client.post("/v1/learning/teach", json={
            "name": "toy", "graph_name": "steps", "procedure_id": "other"})
        bad_name = client.post("/v1/learning/teach", json={
            "name": "a b", "graph_name": "steps", "procedure_id": "toy"})
        unset = dict(GRAPH, nodes=[dict(n, params={}) if n["id"] == "match" else n
                                   for n in GRAPH["nodes"]])
        client.put("/v1/graphs/unset", json=unset)
        no_set = client.post("/v1/learning/benchmark", json={"graph_name": "unset",
                                                            "procedure_id": "toy"})
        missing = client.get("/v1/learning/jobs/abc123")

    assert no_graph.status_code == 422 and "not found" in no_graph.json()["detail"]
    assert no_demos.status_code == 422 and "no demo videos" in no_demos.json()["detail"]
    assert bad_name.status_code == 422
    assert no_set.status_code == 422 and "prototypes" in no_set.json()["detail"]
    assert missing.status_code == 404


def test_learning_job_cancel_and_restart_marks(library, tmp_path):
    import threading

    from app.learning.jobs import JobStatus, LearningJobs, TeachRequest
    from app.learning.service import Library
    from app.library.graphs import GraphLibrary

    graphs = GraphLibrary(tmp_path / "graphs")
    graphs.put("steps", parse_graph(GRAPH))
    lock = threading.Lock()
    jobs = LearningJobs(tmp_path / "jobs", registry=default_registry,
                        library=Library.at(library["data"]), load_graph=graphs.get,
                        gpu_lock=lock)
    request = TeachRequest(name="toy", graph_name="steps", procedure_id="toy")
    with lock:  # a run holds the GPU: the jobs stay queued
        jobs.start()
        first, second = jobs.submit_teach(request), jobs.submit_teach(request)
        assert jobs.cancel(second.id).status is JobStatus.CANCELLED
    import time
    deadline = time.monotonic() + 60
    while jobs.get(first.id).status not in (JobStatus.DONE, JobStatus.FAILED):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert jobs.get(first.id).status is JobStatus.DONE
    assert jobs.get(second.id).status is JobStatus.CANCELLED  # never ran
    jobs.stop()

    # A job left queued by a crash is failed at the next start.
    third = jobs.get(first.id).model_copy(update={"id": "crashed1", "status": JobStatus.QUEUED})
    (tmp_path / "jobs" / "crashed1.json").write_text(third.model_dump_json())
    again = LearningJobs(tmp_path / "jobs", registry=default_registry,
                         library=Library.at(library["data"]), load_graph=graphs.get)
    assert again.get("crashed1").status is JobStatus.FAILED


def test_cancel_stops_a_running_teach_without_saving(library, tmp_path):
    import threading

    from app.learning.service import Cancelled, Library, teach

    cancel = threading.Event()
    seen: list[float] = []

    def progress(fraction: float) -> None:
        seen.append(fraction)
        cancel.set()  # cancel on the first tick

    with pytest.raises(Cancelled):
        teach("toy", parse_graph(GRAPH), default_registry, Library.at(library["data"]),
              procedure="toy", progress=progress, cancel=cancel)
    assert seen and 0 < seen[0] < 1
    assert not (library["data"] / "prototypes" / "toy").exists()


def test_prototype_saves_swap_atomically_and_old_sets_still_load(tmp_path):
    def make(n: int) -> PrototypeSet:
        return PrototypeSet(name="s", encoder_id="e", procedure_id="p", labels=["a"] * n,
                            vectors=np.ones((n, 4), np.float32))

    folder = make(2).save(tmp_path)
    make(3).save(tmp_path)
    make(5).save(tmp_path)
    index = json.loads((folder / "index.json").read_text())
    versioned = sorted(p.name for p in folder.glob("vectors-*.npy"))
    assert index["vectors"] in versioned and len(versioned) == 3  # old files kept 10 min
    assert len(PrototypeSet.load(tmp_path, "s").labels) == 5
    assert np.load(folder / "vectors.npy").shape == (5, 4)  # for older releases

    # A set written before versioned files (no "vectors" key) still loads.
    del index["vectors"]
    (folder / "index.json").write_text(json.dumps(index))
    assert len(PrototypeSet.load(tmp_path, "s").vectors) == 5
    index["vectors"] = "../x.npy"
    (folder / "index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="bad vectors file name"):
        PrototypeSet.load(tmp_path, "s")


def test_recipe_follows_recognised_steps_on_a_real_video(library):
    """Teach, then run steps + the process node on the test video: one verified product."""
    graph = json.loads(json.dumps(GRAPH))
    graph["nodes"].append({"id": "recipe", "type": "logic.process",
                           "params": {"name": "toy", "steps": [{"id": "slide"}, {"id": "lift"}]}})
    graph["edges"].append({"source": "acts", "source_port": "events", "target": "recipe",
                           "target_port": "events"})
    with TestClient(create_app(Settings(data_dir=library["data"]))) as client:
        client.put("/v1/graphs/steps", json=GRAPH)
        job = client.post("/v1/learning/teach", json={
            "name": "toy", "graph_name": "steps", "procedure_id": "toy"}).json()
        assert _wait_job(client, job["id"])["status"] == "done"
        run = client.post("/v1/runs", json={"video_id": library["ids"]["test3"], "graph": graph,
                                            "max_side": None}).json()
        import time
        deadline = time.monotonic() + 60
        while (state := client.get(f"/v1/runs/{run['id']}").json())["status"] not in (
                "done", "failed"):
            assert time.monotonic() < deadline
            time.sleep(0.1)
    assert state["status"] == "done", state.get("error")
    emitted = [e for t in state["ticks"] for e in t["outputs"].get("recipe", {}).get("events", [])]
    assert [e["category"] for e in emitted] == ["cycle_started", "product_completed"], emitted
