"""F4: draft step labels with a vision model. The model here is a scripted test double
(answers by frame time) so the sampling, parsing, smoothing and segments are checked;
the real model is checked by hand (HANDOFF)."""

import threading

import pytest
from fastapi.testclient import TestClient
from test_recognition import FPS, SCRIPT, library, write_action_video  # noqa: F401

from app.core.settings import Settings
from app.learning.draft import draft_labels, question, read_choice, smooth_labels, to_segments
from app.learning.service import Cancelled
from app.library.annotations import Procedure
from app.main import create_app
from app.models.vlm import Reply

PROC = Procedure(id="toy", name="Toy", steps=[{"id": "slide", "name": "Slide",
                                               "description": "a red square"},
                                              {"id": "lift", "name": "Lift"}])


class Scripted:
    """Answers from the toy video's script by frame time; one unreadable reply at 0 s."""
    model_id = "scripted"

    def __init__(self) -> None:
        self.t = 0.0
        self.questions: list[str] = []

    def ask(self, image, question, timeout_s):
        self.questions.append(question)
        t, at = self.t, 0.0
        self.t += 1.0
        if t == 0.0:
            return Reply("I am not sure", self.model_id, 0.1)
        for step, seconds in SCRIPT:
            if at <= t < at + seconds:
                return Reply({"slide": "1", "lift": "Step 2."}.get(step, "0"), self.model_id, 0.1)
            at += seconds
        return Reply("0", self.model_id, 0.1)


def test_question_lists_steps_and_answers_are_read():
    q = question(PROC)
    assert "1. Slide: a red square" in q and "2. Lift" in q and "0. None" in q
    assert read_choice("2", 2) == 2 and read_choice("Step 1.", 2) == 1
    assert read_choice("0", 2) == 0
    assert read_choice("7", 2) is None and read_choice("no idea", 2) is None


def test_smoothing_and_segments():
    assert smooth_labels(["a", "b", "a", "a"], 3) == ["a", "a", "a", "a"]
    assert smooth_labels(["a", "b", "c"], 3) == ["a", "b", "c"]  # ties keep their own
    segs = to_segments([0, 1, 2, 3, 4, 5], ["", "a", "a", "", "b", "b"], every_s=1.0,
                       duration_s=5.2, min_s=1.0)
    assert segs == [{"step_id": "a", "start_s": 0.5, "end_s": 2.5},
                    {"step_id": "b", "start_s": 3.5, "end_s": 5.2}]
    assert to_segments([0, 1], ["a", ""], every_s=1.0, duration_s=2, min_s=1.5) == []
    # Uneven frame times (29.97 fps) leave no gap between steps; one step fills the video.
    segs = to_segments([0, 1.001, 2.002, 3.003], ["a", "a", "b", "b"], every_s=1.0,
                       duration_s=4.0, min_s=0.5)
    assert segs[0]["end_s"] == segs[1]["start_s"] == pytest.approx(1.5015, abs=1e-3)
    assert segs[1]["end_s"] == 4.0
    assert to_segments([0, 1, 9], ["a"] * 3, every_s=1.0, duration_s=10, min_s=1) == [
        {"step_id": "a", "start_s": 0.0, "end_s": 10.0}]


def test_draft_finds_both_steps_on_the_toy_video(tmp_path):
    path = tmp_path / "v.avi"
    write_action_video(path, seed=3)
    duration = sum(s for _, s in SCRIPT)
    model = Scripted()
    seen: list[float] = []
    out = draft_labels(path, duration, PROC, model, every_s=1.0, smooth=3, min_s=1.0,
                       progress=seen.append)
    assert [s["step_id"] for s in out["segments"]] == ["slide", "lift"]
    slide, lift = out["segments"]
    assert slide["start_s"] <= 2.0 and slide["end_s"] >= 3.5  # truth 1.5-4.0
    assert lift["start_s"] <= 6.5 and lift["end_s"] >= 7.5  # truth 5.5-8.0
    assert out["unreadable"] == 1 and out["samples"] == len(model.questions) == 10
    assert seen and seen == sorted(seen) and seen[-1] <= 1.0


def test_draft_cancel_stops_and_raises(tmp_path):
    path = tmp_path / "v.avi"
    write_action_video(path, seed=3)
    cancel = threading.Event()
    with pytest.raises(Cancelled):
        draft_labels(path, 9.5, PROC, Scripted(), progress=lambda f: cancel.set(), cancel=cancel)


def test_draft_stopped_during_the_last_answer_is_cancelled(tmp_path):
    path = tmp_path / "v.avi"
    write_action_video(path, seed=3)
    cancel = threading.Event()

    class StopAtLast(Scripted):
        def ask(self, image, question, timeout_s):
            if self.t >= 9.0:  # last frame sampled at 1 per second
                cancel.set()
            return super().ask(image, question, timeout_s)

    with pytest.raises(Cancelled):
        draft_labels(path, 9.5, PROC, StopAtLast(), cancel=cancel)


def test_draft_api_refuses_bad_requests(library):  # noqa: F811
    with TestClient(create_app(Settings(data_dir=library["data"]))) as client:
        client.put("/v1/procedures/empty", json={"id": "empty", "name": "Empty", "steps": []})
        vid = library["ids"]["test3"]
        no_video = client.post("/v1/learning/draft", json={"video_id": "nope",
                                                           "procedure_id": "toy"})
        no_proc = client.post("/v1/learning/draft", json={"video_id": vid,
                                                          "procedure_id": "other"})
        no_steps = client.post("/v1/learning/draft", json={"video_id": vid,
                                                           "procedure_id": "empty"})
        bad_model = client.post("/v1/learning/draft", json={"video_id": vid,
                                                            "procedure_id": "toy",
                                                            "model": "gpt"})
    assert no_video.status_code == 422 and "not found" in no_video.json()["detail"]
    assert no_proc.status_code == 422
    assert no_steps.status_code == 422 and "no steps" in no_steps.json()["detail"]
    assert bad_model.status_code == 422


def test_a_draft_job_keeps_the_procedure_it_was_queued_with(library, tmp_path):  # noqa: F811
    from app.learning.jobs import DraftRequest, LearningJobs
    from app.learning.service import Library
    from app.platform.registry import default_registry

    lib = Library.at(library["data"])
    jobs = LearningJobs(tmp_path / "jobs", registry=default_registry, library=lib,
                        load_graph=lambda name: None)  # type: ignore[arg-type,return-value]
    job = jobs.submit_draft(DraftRequest(video_id=library["ids"]["test3"], procedure_id="toy"))
    assert lib.procedures is not None
    queued = lib.procedures.get("toy").model_dump(mode="json")
    assert job.request["procedure"] == queued and job.graph is None
    assert jobs.get(job.id).request["procedure"] == queued  # kept in the job file


def test_a_draft_stopped_after_its_last_frame_is_cancelled(library, tmp_path, monkeypatch):  # noqa: F811
    from app.learning.jobs import DraftRequest, JobStatus, LearningJobs
    from app.learning.service import Library
    from app.platform.registry import default_registry

    jobs = LearningJobs(tmp_path / "jobs", registry=default_registry,
                        library=Library.at(library["data"]),
                        load_graph=lambda name: None)  # type: ignore[arg-type,return-value]
    job = jobs.submit_draft(DraftRequest(video_id=library["ids"]["test3"], procedure_id="toy"))

    def finished_then_stopped(job, progress):
        jobs.cancel(job.id)  # Stop arrives after the model answered the last frame
        return {"segments": []}

    monkeypatch.setattr(jobs, "_run", finished_then_stopped)
    jobs._execute(job.id)
    done = jobs.get(job.id)
    assert done.status is JobStatus.CANCELLED and done.result is None
