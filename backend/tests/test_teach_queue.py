"""F8c: teach jobs through a job queue run by a worker, and taught sets pulled by the edge.

Server and worker are two LearningJobs on one data folder with one in-process queue (in
production: SQS and a shared volume). The edge part reuses the in-process cloud of
test_control_plane."""

import threading
import time
from datetime import UTC, datetime

import numpy as np
import pytest
from test_control_plane import Edge, add_device, cloud  # noqa: F401
from test_recognition import GRAPH, library, write_action_video  # noqa: F401

import app.nodes  # noqa: F401 - registers built-in nodes
from app.core.settings import Settings
from app.learning.jobs import JobStatus, LearningJobs, TeachRequest, run_worker
from app.learning.prototypes import (
    PrototypeError,
    PrototypeSet,
    from_bundle,
    set_version,
    to_bundle,
)
from app.learning.service import Library
from app.main import create_app
from app.platform.graph import parse_graph
from app.platform.registry import default_registry
from app.storage.queue import MemoryQueue, Message


def pair(data, q: MemoryQueue) -> tuple[LearningJobs, LearningJobs]:
    def load(name: str):
        return parse_graph(GRAPH)

    common = {"registry": default_registry, "library": Library.at(data), "load_graph": load}
    server = LearningJobs(data / "learning", mode="remote", job_queue=q, **common)
    worker = LearningJobs(data / "learning", mode="worker", job_queue=q, **common)
    return server, worker


def wait(jobs: LearningJobs, job_id: str, statuses: set[JobStatus], timeout: float = 60):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        job = jobs.get(job_id)
        if job.status in statuses:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} stayed {jobs.get(job_id).status}")


class Worker:
    def __init__(self, jobs: LearningJobs) -> None:
        self.stop = threading.Event()
        self.thread = threading.Thread(target=run_worker, args=(jobs, self.stop),
                                       kwargs={"wait_s": 0.2, "visibility_s": 30})
        self.thread.start()

    def close(self) -> None:
        self.stop.set()
        self.thread.join(30)


def test_the_server_queues_and_a_worker_teaches(library):  # noqa: F811
    q = MemoryQueue()
    server, worker = pair(library["data"], q)
    server.start()  # remote: no thread of its own
    job = server.submit_teach(TeachRequest(name="toy", graph_name="steps", procedure_id="toy"))
    assert server.get(job.id).status is JobStatus.QUEUED
    w = Worker(worker)
    try:
        done = wait(server, job.id, {JobStatus.DONE, JobStatus.FAILED})
    finally:
        w.close()
    assert done.status is JobStatus.DONE, done.error
    assert set(PrototypeSet.load(library["data"] / "prototypes", "toy").classes) >= {"slide"}
    assert q.receive() is None  # acked


def test_cancel_reaches_a_job_queued_or_running_in_a_worker(library, monkeypatch):  # noqa: F811
    from app.learning.service import Cancelled

    q = MemoryQueue()
    server, worker = pair(library["data"], q)
    queued = server.submit_teach(TeachRequest(name="a", graph_name="steps", procedure_id="toy"))
    assert server.cancel(queued.id).status is JobStatus.CANCELLED

    def slow(job, progress):  # a long teach: reports progress until it is cancelled
        for i in range(500):
            progress(i / 500)
            if worker._cancel.is_set():
                raise Cancelled("cancelled")
            time.sleep(0.01)
        return {}

    monkeypatch.setattr(worker, "_run", slow)
    running = server.submit_teach(TeachRequest(name="b", graph_name="steps", procedure_id="toy"))
    w = Worker(worker)
    try:
        wait(server, running.id, {JobStatus.RUNNING})
        assert server.cancel(running.id).status is JobStatus.RUNNING  # the worker decides
        stopped = wait(server, running.id, {JobStatus.CANCELLED, JobStatus.DONE})
    finally:
        w.close()
    assert stopped.status is JobStatus.CANCELLED
    assert not list((library["data"] / "learning").glob("*.cancel"))


def test_a_job_whose_worker_died_runs_again_then_fails(library):  # noqa: F811
    q = MemoryQueue()
    server, worker = pair(library["data"], q)
    job = server.submit_teach(TeachRequest(name="c", graph_name="steps", procedure_id="toy"))
    q.receive()  # the first worker took it ...
    stuck = server.get(job.id)
    stuck.status = JobStatus.RUNNING  # ... started, and died
    server._save(stuck)
    assert worker.work_on(Message("m", {"job_id": job.id}, "r2", 2)) == "ack"
    assert server.get(job.id).status is JobStatus.DONE

    again = server.submit_teach(TeachRequest(name="d", graph_name="steps", procedure_id="toy"))
    assert worker.work_on(Message("m", {"job_id": again.id}, "r4", 4)) == "ack"
    failed = server.get(again.id)
    assert failed.status is JobStatus.FAILED and "3 times" in (failed.error or "")
    assert worker.work_on(Message("m", {"job_id": "nope"}, "r", 1)) == "ack"  # dropped


def test_a_stopping_worker_gives_its_job_back(library):  # noqa: F811
    q = MemoryQueue()
    server, worker = pair(library["data"], q)
    job = server.submit_teach(TeachRequest(name="e", graph_name="steps", procedure_id="toy"))
    worker.stop()
    assert worker.work_on(Message("m", {"job_id": job.id}, "r", 1)) == "release"
    assert server.get(job.id).status is JobStatus.QUEUED


def test_queue_mode_needs_a_shared_queue(tmp_path):
    with pytest.raises(RuntimeError, match="VI_QUEUE_BACKEND=sqs"):
        create_app(Settings(data_dir=tmp_path, teach_worker="queue"))
    with pytest.raises(ValueError, match="job queue"):
        LearningJobs(tmp_path, registry=default_registry, library=Library.at(tmp_path),
                     load_graph=lambda name: parse_graph(GRAPH), mode="worker")


# -- taught sets on the edge -----------------------------------------------------------

def taught(name: str = "toy", seed: int = 0) -> PrototypeSet:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(3, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return PrototypeSet(name=name, encoder_id="baseline", procedure_id="toy",
                        labels=["slide", "lift", "idle"], vectors=vectors, pipeline_hash="p",
                        created_at=datetime(2026, 12, 5, 12, seed, tzinfo=UTC))


def test_bundles_round_trip_and_refuse_changes():
    s = taught()
    back = from_bundle(to_bundle(s))
    assert set_version(back) == set_version(s) and back.labels == s.labels
    bundle = to_bundle(s)
    bundle["labels"] = ["lift", "slide", "idle"]
    with pytest.raises(PrototypeError, match="version"):
        from_bundle(bundle)
    with pytest.raises(PrototypeError):
        from_bundle({**to_bundle(s), "vectors_npy": "not base64!"})


def test_the_edge_fetches_the_sets_its_deployment_uses(tmp_path, cloud):  # noqa: F811
    cloud_sets = tmp_path / "cloud" / "prototypes"
    taught(seed=1).save(cloud_sets)
    edge = Edge(tmp_path / "edge", cloud)
    edge.sync.prototypes_dir = tmp_path / "edge" / "prototypes"
    changes: list[str] = []
    edge.sync.on_sets_changed = changes.append
    edge.enroll(add_device(cloud))
    cloud.post("/v1/stations/line-1/deployments", json={"graph": GRAPH})
    edge.sync.run_once()
    assert edge.sync.status()["error"] is None
    local = PrototypeSet.load(edge.sync.prototypes_dir, "toy")
    assert set_version(local) == set_version(taught(seed=1))
    assert changes == []  # fetched with the new deployment: live restarts on that anyway

    edge.sync.run_once()  # unchanged: nothing fetched
    assert changes == []
    taught(seed=2).save(cloud_sets)  # taught again on the cloud, same name
    edge.sync.run_once()
    assert changes == ["taught set updated from the cloud"]
    assert set_version(PrototypeSet.load(edge.sync.prototypes_dir, "toy")) == \
        set_version(taught(seed=2))


def test_a_deployment_whose_set_is_nowhere_is_not_deployed(tmp_path, cloud):  # noqa: F811
    edge = Edge(tmp_path / "edge", cloud)
    edge.sync.prototypes_dir = tmp_path / "edge" / "prototypes"
    edge.enroll(add_device(cloud))
    cloud.post("/v1/stations/line-1/deployments", json={"graph": GRAPH})
    edge.sync.run_once()
    assert "on neither the cloud nor this edge" in edge.sync.status()["error"]
    assert edge.deployments.active() is None
    taught().save(edge.sync.prototypes_dir)  # taught on the edge itself: that is enough
    edge.sync.run_once()
    assert edge.deployments.active() is not None


def test_only_sets_the_station_uses_are_served(tmp_path, cloud):  # noqa: F811
    taught(name="secret").save(tmp_path / "cloud" / "prototypes")
    edge = Edge(tmp_path / "edge", cloud)
    edge.enroll(add_device(cloud))
    from app.edge.sync import load_identity
    identity = load_identity(edge.root)
    assert identity is not None
    reply = cloud.get("/v1/edge/prototypes/secret",
                      headers={"Authorization": f"Bearer {identity.token}"})
    assert reply.status_code == 404
    assert cloud.get("/v1/edge/prototypes/secret").status_code == 401


# -- audit fixes -------------------------------------------------------------------------

def test_a_worker_that_lost_its_job_never_overwrites_the_new_run(library, monkeypatch):  # noqa: F811
    q = MemoryQueue()
    server, worker = pair(library["data"], q)
    job = server.submit_teach(TeachRequest(name="f", graph_name="steps", procedure_id="toy"))

    def taken_over(j, progress):  # meanwhile another worker took the job over
        other = server._load(j.id)
        other.attempt = "someone-else"
        server._save(other)
        return {}

    monkeypatch.setattr(worker, "_run", taken_over)
    assert worker._execute(job.id) is None
    assert server.get(job.id).status is JobStatus.RUNNING  # the new run's file, untouched


def test_a_failed_send_fails_the_job_and_queued_jobs_are_sent_again(library):  # noqa: F811
    from app.learning.jobs import JobError

    class Down(MemoryQueue):
        def send(self, body):
            raise ConnectionError("queue unreachable")

    server, _ = pair(library["data"], Down())
    with pytest.raises(JobError, match="could not queue"):
        server.submit_teach(TeachRequest(name="g", graph_name="steps", procedure_id="toy"))
    [failed] = server.list()
    assert failed.status is JobStatus.FAILED

    q = MemoryQueue()
    server, _ = pair(library["data"], q)
    job = server.submit_teach(TeachRequest(name="h", graph_name="steps", procedure_id="toy"))
    q.receive(visibility_s=600)  # its message is gone with a crashed server
    restarted, _ = pair(library["data"], q)
    restarted.start()
    m = q.receive()
    assert m is not None and m.body == {"job_id": job.id}


def test_cancel_of_a_queued_job_shows_at_once_and_a_worker_finishes_it(library):  # noqa: F811
    q = MemoryQueue()
    server, worker = pair(library["data"], q)
    job = server.submit_teach(TeachRequest(name="i", graph_name="steps", procedure_id="toy"))
    assert server.cancel(job.id).status is JobStatus.CANCELLED
    assert server._load(job.id).status is JobStatus.QUEUED  # only the worker writes it
    assert [j.status for j in server.list()] == [JobStatus.CANCELLED]
    m = q.receive()
    assert m is not None and worker.work_on(m) == "ack"
    assert server._load(job.id).status is JobStatus.CANCELLED


def test_an_unexpected_worker_error_gives_the_job_back(library, monkeypatch):  # noqa: F811
    q = MemoryQueue()
    server, worker = pair(library["data"], q)
    job = server.submit_teach(TeachRequest(name="j", graph_name="steps", procedure_id="toy"))

    def broken(message):
        raise OSError("shared volume unavailable")

    monkeypatch.setattr(worker, "work_on", broken)
    stop = threading.Event()
    t = threading.Thread(target=run_worker, args=(worker, stop),
                         kwargs={"wait_s": 0.1, "visibility_s": 30})
    t.start()
    time.sleep(0.5)
    stop.set()
    t.join(10)
    m = q.receive()
    assert m is not None and m.body == {"job_id": job.id}  # released, not lost


def test_a_reload_owed_by_a_failed_round_is_not_forgotten(tmp_path, cloud):  # noqa: F811
    import httpx

    cloud_sets = tmp_path / "cloud" / "prototypes"
    taught(seed=1).save(cloud_sets)
    taught(name="toy2", seed=1).save(cloud_sets)
    graph = {**GRAPH, "nodes": [*GRAPH["nodes"], {"id": "match2", "type": "inference.match_action",
                                                   "params": {"prototypes": "toy2"}}],
             "edges": [*GRAPH["edges"], {"source": "model", "source_port": "embedding",
                                         "target": "match2", "target_port": "embedding"}]}
    edge = Edge(tmp_path / "edge", cloud)
    edge.sync.prototypes_dir = tmp_path / "edge" / "prototypes"
    changes: list[str] = []
    edge.sync.on_sets_changed = changes.append
    edge.enroll(add_device(cloud))
    assert cloud.post("/v1/stations/line-1/deployments", json={"graph": graph}).status_code == 201
    edge.sync.run_once()
    assert edge.deployments.active() is not None
    taught(seed=2).save(cloud_sets)
    taught(name="toy2", seed=2).save(cloud_sets)

    real = edge.network.handle_request

    def fail_toy2(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/toy2"):
            raise httpx.ConnectError("blip", request=request)
        return real(request)

    edge.network.handle_request = fail_toy2  # type: ignore[method-assign]
    edge.sync.run_once()  # toy saved, toy2 failed: no reload yet
    assert changes == []
    edge.network.handle_request = real  # type: ignore[method-assign]
    edge.sync.run_once()
    assert changes == ["taught set updated from the cloud"]


def test_a_worker_that_lost_its_lease_writes_nothing(library, monkeypatch):  # noqa: F811
    q = MemoryQueue()
    server, worker = pair(library["data"], q)
    job = server.submit_teach(TeachRequest(name="k", graph_name="steps", procedure_id="toy"))

    def lease_lost(j, progress):  # the heartbeat found the message taken back
        worker.lose()
        from app.learning.service import Cancelled
        raise Cancelled("cancelled")

    monkeypatch.setattr(worker, "_run", lease_lost)
    m = q.receive()
    assert m is not None and worker.work_on(m) == "drop"
    assert server._load(job.id).status is JobStatus.RUNNING  # redelivery runs it again
    m2 = Message(m.id, m.body, "r2", 2)
    monkeypatch.undo()
    worker.begin_delivery()
    assert worker.work_on(m2) == "ack" and server._load(job.id).status is JobStatus.DONE


def test_queue_errors_do_not_stop_the_worker(library):  # noqa: F811
    class Flaky(MemoryQueue):
        fails = 2

        def receive(self, wait_s=0.0, visibility_s=300.0):
            if self.fails:
                self.fails -= 1
                raise ConnectionError("queue unreachable")
            return super().receive(wait_s, visibility_s)

    import app.learning.jobs as jobs_module

    q = Flaky()
    server, worker = pair(library["data"], q)
    job = server.submit_teach(TeachRequest(name="l", graph_name="steps", procedure_id="toy"))
    old = jobs_module.RETRY_S
    jobs_module.RETRY_S = 0.05
    w = Worker(worker)
    try:
        done = wait(server, job.id, {JobStatus.DONE, JobStatus.FAILED})
    finally:
        w.close()
        jobs_module.RETRY_S = old
    assert done.status is JobStatus.DONE


def test_a_loss_before_the_run_starts_is_kept(library):  # noqa: F811
    q = MemoryQueue()
    server, worker = pair(library["data"], q)
    job = server.submit_teach(TeachRequest(name="m", graph_name="steps", procedure_id="toy"))
    m = q.receive()
    assert m is not None
    worker.begin_delivery()
    worker.lose()  # the heartbeat lost the message while the GPU lock was busy
    assert worker.work_on(m) == "drop"
    assert server._load(job.id).status is JobStatus.QUEUED  # untouched for the new owner


def test_a_failed_job_fences_out_its_old_worker(library):  # noqa: F811
    q = MemoryQueue()
    server, worker = pair(library["data"], q)
    job = server.submit_teach(TeachRequest(name="n", graph_name="steps", procedure_id="toy"))
    stale = server._load(job.id)
    stale.status, stale.attempt = JobStatus.RUNNING, "old-run"
    server._save(stale)
    assert worker.work_on(Message("m", {"job_id": job.id}, "r9", 9)) == "ack"
    after = server._load(job.id)
    assert after.status is JobStatus.FAILED and after.attempt is None
    assert not worker._owns(stale)  # the old run can no longer write
