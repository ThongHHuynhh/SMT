"""Background teach and benchmark jobs for the web UI.

One worker thread runs jobs in order. It holds the GPU lock it shares with the
background runs while a job works, so a teach and a run never load models on
the GPU at the same time. A job is one ``<id>.json`` file (request, status,
progress, result). The graph is copied into the job when it is queued, so later
edits of the saved graph do not change it. Jobs left queued or running by a
crash are marked failed at startup.
"""

import logging
import queue
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from app.core.files import replace_atomic
from app.library.annotations import Role, SafeName
from app.platform.graph import GraphError, GraphSpec, compile_graph
from app.platform.registry import Registry

from . import service
from .prototypes import PrototypeError, embedding_node
from .service import Cancelled, Library

log = logging.getLogger(__name__)


class JobKind(StrEnum):
    TEACH = "teach"
    BENCHMARK = "benchmark"
    DRAFT = "draft"  # draft step labels for one video with a vision model


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


FINISHED = (JobStatus.DONE, JobStatus.FAILED, JobStatus.CANCELLED)


class TeachRequest(BaseModel):
    name: SafeName = Field(description="Prototype set name; replaces a set of the same name.")
    graph_name: SafeName
    procedure_id: SafeName
    video_ids: list[str] | None = None
    stride_s: float = Field(default=0.5, ge=0.05, le=10)
    max_side: int | None = Field(default=640, ge=64, le=4096)


class BenchmarkRequest(BaseModel):
    graph_name: SafeName
    procedure_id: SafeName
    video_ids: list[str] | None = None
    stride_s: float = Field(default=0.5, ge=0.05, le=10)
    max_side: int | None = Field(default=640, ge=64, le=4096)


class DraftRequest(BaseModel):
    video_id: str = Field(min_length=1, max_length=64)
    procedure_id: SafeName
    model: Literal["qwen3-vl-2b", "qwen3-vl-2b-ollama"] = "qwen3-vl-2b"
    every_s: float = Field(default=1.0, ge=0.25, le=10, description="Seconds between frames.")
    smooth: int = Field(default=3, ge=1, le=15, description="Frames in the majority vote.")
    min_s: float = Field(default=1.0, ge=0.1, le=60, description="Shortest segment kept.")


class Job(BaseModel):
    id: str
    kind: JobKind
    status: JobStatus
    progress: float = 0.0
    request: dict[str, Any]
    graph: GraphSpec | None = None  # teach and benchmark: the graph copied at queue time
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None
    result: dict[str, Any] | None = None


class JobNotFound(LookupError):
    pass


class JobError(ValueError):
    pass


GraphLoader = Callable[[str], GraphSpec]
PROGRESS_SAVE_S = 1.0  # progress is written to disk at most this often
MAX_DRAFT_FRAMES = 3600  # questions to the vision model per draft (an hour at 1 per second)


class LearningJobs:
    def __init__(self, root: Path, *, registry: Registry, library: Library,
                 load_graph: GraphLoader, gpu_lock: "threading.Lock | None" = None) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.registry, self.library, self.load_graph = registry, library, load_graph
        self.gpu_lock = gpu_lock or threading.Lock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._lock = threading.Lock()  # guards _active and job files written by two threads
        self._active: Job | None = None
        self._cancel = threading.Event()  # cancels the active job
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None
        self._fail_interrupted()

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._work, name="vi-learning", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Cancel the active job; queued jobs are marked interrupted on the next start."""
        with self._lock:  # a job starting now sees the stop (see _execute)
            self._stopping.set()
            self._cancel.set()
        if self._thread and self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout)
            if self._thread.is_alive():
                log.warning("learning worker did not stop within %.0fs", timeout)

    # -- API -----------------------------------------------------------------

    def submit_teach(self, request: TeachRequest) -> Job:
        graph = self._graph(request.graph_name)
        try:
            embedding_node(graph, self.registry)
            service.labelled_videos(self.library, request.procedure_id, Role.DEMO,
                                    request.video_ids)
        except (PrototypeError, LookupError) as exc:
            raise JobError(str(exc)) from exc
        return self._enqueue(JobKind.TEACH, request.model_dump(mode="json"), graph)

    def submit_benchmark(self, request: BenchmarkRequest) -> Job:
        graph = self._graph(request.graph_name)
        if not service.prototype_names(graph):
            raise JobError(f"graph {request.graph_name!r} uses no taught prototype set: "
                           "set 'prototypes' on its step-matching node")
        try:
            service.labelled_videos(self.library, request.procedure_id, Role.TEST,
                                    request.video_ids)
        except (PrototypeError, LookupError) as exc:
            raise JobError(str(exc)) from exc
        return self._enqueue(JobKind.BENCHMARK, request.model_dump(mode="json"), graph)

    def submit_draft(self, request: DraftRequest) -> Job:
        try:
            video = self.library.videos.get(request.video_id)
            procedure = self._procedure(request.procedure_id)
        except LookupError as exc:
            raise JobError(str(exc)) from exc
        if not procedure.steps:
            raise JobError(f"procedure {procedure.id!r} has no steps")
        if video.duration_s / request.every_s > MAX_DRAFT_FRAMES:
            raise JobError(f"{video.duration_s:.0f}s at one frame per {request.every_s}s is more "
                           f"than {MAX_DRAFT_FRAMES} questions; raise every_s")
        # The procedure is copied at queue time, like the graph of a teach job: edits made
        # while the job waits or runs do not change its question.
        return self._enqueue(JobKind.DRAFT, {**request.model_dump(mode="json"),
                                             "procedure": procedure.model_dump(mode="json")},
                             None)

    def _procedure(self, procedure_id: str) -> Any:
        if self.library.procedures is None:
            raise LookupError("no procedure store")
        return self.library.procedures.get(procedure_id)

    def cancel(self, job_id: str) -> Job:
        with self._lock:
            job = self._load(job_id)
            if job.status in FINISHED:
                return job
            if self._active is not None and self._active.id == job_id:
                self._cancel.set()
                return self._active.model_copy()
            job.status, job.finished_at = JobStatus.CANCELLED, datetime.now(UTC)
            self._save(job)
            return job

    def get(self, job_id: str) -> Job:
        with self._lock:
            if self._active is not None and self._active.id == job_id:
                return self._active.model_copy()
            return self._load(job_id)

    def list(self) -> list[Job]:
        jobs = []
        for path in self.root.glob("*.json"):
            try:
                jobs.append(self.get(path.stem))
            except (JobNotFound, ValidationError, ValueError, OSError):
                continue
        return sorted(jobs, key=lambda j: j.created_at, reverse=True)

    # -- worker --------------------------------------------------------------

    def _graph(self, name: str) -> GraphSpec:
        try:
            graph = self.load_graph(name)
        except LookupError as exc:
            raise JobError(f"saved graph {name!r} not found") from exc
        compile_graph(graph, self.registry)  # GraphError for the caller
        return graph

    def _enqueue(self, kind: JobKind, request: dict[str, Any], graph: GraphSpec | None) -> Job:
        if self._stopping.is_set():
            raise JobError("server is shutting down")
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, status=JobStatus.QUEUED,
                  request=request, graph=graph, created_at=datetime.now(UTC))
        with self._lock:
            self._save(job)
        self._queue.put(job.id)
        return job

    def _work(self) -> None:
        while (job_id := self._queue.get()) is not None:
            if self._stopping.is_set():
                break
            try:
                with self.gpu_lock:
                    if self._stopping.is_set():
                        break
                    self._execute(job_id)
            except Exception:  # one broken job (disk full, bad file) must not stop the worker
                log.exception("learning job %s could not be executed or saved", job_id)
            finally:
                with self._lock:
                    self._active = None

    def _execute(self, job_id: str) -> None:
        with self._lock:
            if self._stopping.is_set():
                return  # left queued: marked interrupted at the next start
            job = self._load(job_id)
            if job.status is not JobStatus.QUEUED:
                return
            self._cancel.clear()
            job.status, job.started_at = JobStatus.RUNNING, datetime.now(UTC)
            self._active = job
            self._save(job)
        last_save = [time.monotonic()]

        def progress(fraction: float) -> None:
            with self._lock:
                job.progress = round(fraction, 4)
                if time.monotonic() - last_save[0] >= PROGRESS_SAVE_S:
                    last_save[0] = time.monotonic()
                    self._save(job)

        try:
            result = self._run(job, progress)
            status, error = JobStatus.DONE, None
        except Cancelled:
            result, error = None, None
            status = JobStatus.CANCELLED
        except (PrototypeError, GraphError, LookupError, ValueError) as exc:
            result, status, error = None, JobStatus.FAILED, str(exc)
        except Exception as exc:
            log.exception("learning job %s failed", job.id)
            result, status, error = None, JobStatus.FAILED, f"{type(exc).__name__}: {exc}"
        if status is JobStatus.CANCELLED and self._stopping.is_set():
            status, error = JobStatus.FAILED, "cancelled: server shutting down"
        with self._lock:
            if (status is JobStatus.DONE and job.kind is JobKind.DRAFT and self._cancel.is_set()
                    and not self._stopping.is_set()):  # a finished draft survives shutdown
                status, result = JobStatus.CANCELLED, None  # stopped after the last frame
            job.status, job.error, job.result = status, error, result
            job.finished_at = datetime.now(UTC)
            if status is JobStatus.DONE:
                job.progress = 1.0
            self._save(job)

    def _run(self, job: Job, progress: Callable[[float], None]) -> dict[str, Any]:
        if job.kind is JobKind.DRAFT:
            return self._draft(job, progress)
        assert job.graph is not None
        if job.kind is JobKind.TEACH:
            teach = TeachRequest.model_validate(job.request)
            return service.teach(teach.name, job.graph, self.registry, self.library,
                                 procedure=teach.procedure_id, video_ids=teach.video_ids,
                                 stride_s=teach.stride_s, max_side=teach.max_side,
                                 progress=progress, cancel=self._cancel)
        bench = BenchmarkRequest.model_validate(job.request)
        return service.benchmark(job.graph, self.registry, self.library,
                                 procedure=bench.procedure_id, video_ids=bench.video_ids,
                                 stride_s=bench.stride_s, max_side=bench.max_side,
                                 progress=progress, cancel=self._cancel)

    def _draft(self, job: Job, progress: Callable[[float], None]) -> dict[str, Any]:
        from app.library.annotations import Procedure
        from app.models.catalog import default_catalog
        from app.nodes.ask import AskImageParams

        from .draft import draft_labels

        request = DraftRequest.model_validate(job.request)
        procedure = Procedure.model_validate(job.request["procedure"])
        video = self.library.videos.get(request.video_id)
        model = default_catalog.get("ask_image", request.model).build(
            AskImageParams(model=request.model))
        result = draft_labels(self.library.videos.path(request.video_id), video.duration_s,
                              procedure, model,
                              every_s=request.every_s, smooth=request.smooth,
                              min_s=request.min_s, progress=progress, cancel=self._cancel)
        return {**result, "video_id": request.video_id, "procedure_id": request.procedure_id}

    # -- files ---------------------------------------------------------------

    def _save(self, job: Job) -> None:
        replace_atomic(self.root / f"{job.id}.json", job.model_dump_json(indent=2))

    def _load(self, job_id: str) -> Job:
        path = self.root / f"{job_id}.json"
        if not job_id.isalnum() or not path.is_file():
            raise JobNotFound(f"job {job_id} not found")
        return Job.model_validate_json(path.read_text(encoding="utf-8"))

    def _fail_interrupted(self) -> None:
        for path in self.root.glob("*.json"):
            try:
                job = Job.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, ValidationError):
                continue
            if job.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                job.status, job.error = JobStatus.FAILED, "interrupted by a server restart"
                job.finished_at = datetime.now(UTC)
                self._save(job)
