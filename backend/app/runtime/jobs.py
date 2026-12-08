"""Background runs: replay a library video through a graph and keep a per-tick timeline.

One worker thread runs jobs in order (models share one GPU). Each run is a
small ``<id>.json`` (status, summary) plus ``<id>.ticks.json`` written when the
run ends. While a run is active its live state is served from memory.
Runs left queued or running by a crash are marked failed at startup.
"""

import json
import logging
import math
import queue
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.core.files import replace_atomic
from app.learning.prototypes import PrototypeError, check_prototypes
from app.library.videos import VideoLibrary
from app.platform.context import ExecutionMode, Services
from app.platform.engine import Engine, TickResult
from app.platform.graph import CompiledGraph, GraphSpec, compile_graph
from app.platform.registry import Registry
from app.platform.types import (
    ActionScores,
    Answer,
    BoxEmbeddings,
    Clip,
    Count,
    Crops,
    Detections,
    Embedding,
    Event,
    Points,
    PortType,
    Poses,
    Signal,
)
from app.runtime.evidence import EvidenceWriter
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.graph_inputs import GraphInputError, window_camera, window_seconds
from app.runtime.runner import OfflineRunner
from app.runtime.sources import VideoFileSource
from app.storage.alerts import AlertStore
from app.storage.events import EventStore
from app.storage.records import RecordStore

log = logging.getLogger(__name__)


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class Run(BaseModel):
    id: str
    status: RunStatus
    progress: float = 0.0
    video_id: str
    graph: GraphSpec
    stride_s: float
    max_side: int | None
    store_events: bool
    created_at: datetime
    error: str | None = None
    summary: dict[str, Any] | None = None


class RunRequest(BaseModel):
    video_id: str
    graph: GraphSpec
    stride_s: float = Field(default=0.5, ge=0.05, le=10)
    max_side: int | None = Field(default=640, ge=64, le=4096)
    store_events: bool = False


class RunNotFound(LookupError):
    pass


class RunError(ValueError):
    pass


MAX_TICKS = 20_000  # per run; keeps the timeline small enough to hold and serve
# Pose keypoints and object boxes are kept for every frame looked at (for the overlay):
# 30 min at 10 fps.
MAX_POSE_FRAMES = 18_000
_OVERLAY_PORTS = (PortType.POSE, PortType.DETECTIONS)


def pose_frames(compiled: CompiledGraph, duration_s: float, video_fps: float) -> int:
    """Most frames the graph's pose and detector nodes can look at over the video."""
    total = 0
    for node in compiled.nodes:
        reads_frames = any(port.type == PortType.CLIP for port in node.spec.inputs)
        if reads_frames and any(port.type in _OVERLAY_PORTS for port in node.spec.outputs):
            fps = getattr(node.params, "fps", None)
            total += math.ceil(duration_s * (min(fps, video_fps) if fps else video_fps))
    return total


Summarizer = Callable[[Any], Any]


def _event(e: Event) -> dict[str, Any]:
    out = {"category": e.category.value, "ts": round(e.ts, 3), "score": e.score,
           "observed_action": e.observed_action, "expected_action": e.expected_action,
           "subject": e.subject, "track_id": e.track_id, "zone_id": e.zone_id}
    question = e.evidence.get("question")
    if isinstance(question, str):  # a state check: what was asked and answered, for the timeline
        error = e.evidence.get("error")
        out.update({"verification": e.verification.value, "question": question[:500],
                    "answer": None if error else str(e.evidence.get("answer", ""))[:500],
                    "error": None if error is None else str(error)[:500]})
    return out


def _points(points: Any) -> list[list[float]] | None:
    """Rounded rows; a non-finite row becomes (0, 0, 0): never drawn, and valid JSON."""
    if points is None:
        return None
    return [[round(float(x), 4), round(float(y), 4), round(float(c), 2)]
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(c) else [0.0, 0.0, 0.0]
            for x, y, c in points]


def _poses(p: Poses) -> dict[str, Any]:
    """Every tracked frame with its keypoints, so the UI can draw them over the video."""
    return {"model": p.model_id, "frames": [
        {"ts": round(f.ts, 3), "people": [
            {"body": _points(person.body), "left_hand": _points(person.left_hand),
             "right_hand": _points(person.right_hand)} for person in f.people]}
        for f in p.frames]}


def _box(value: float) -> float:
    return round(float(value), 4) if math.isfinite(value) else 0.0


def _detections(d: Detections) -> dict[str, Any]:
    """Every frame looked at with its boxes, so the UI can draw them over the video."""
    return {"model": d.model_id, "frames": [
        {"ts": round(f.ts, 3), "boxes": [
            {"label": b.label, "score": None if b.score is None else round(b.score, 3),
             "box": [_box(v) for v in b.box]} for b in f.boxes]}
        for f in d.frames]}


def _answer(a: Answer) -> dict[str, Any]:
    return {"question": a.question, "text": a.text[:500], "error": a.error,
            "model": a.model_id, "trigger_ts": round(a.trigger.ts, 3),
            "frame_ts": round(a.frame_ts, 3),
            "latency_s": None if a.latency_s is None else round(a.latency_s, 3)}


# Payload type -> JSON summary for the timeline. Nodes with new payload types add entries.
SUMMARIZERS: dict[type, Summarizer] = {
    Clip: lambda c: {"frames": len(c), "t_start": round(c.t_start, 3), "t_end": round(c.t_end, 3),
                     "width": int(c.frames.shape[2]), "height": int(c.frames.shape[1])},
    Signal: lambda s: {"value": s.value, "score": round(s.score, 4)},
    Event: _event,
    Embedding: lambda e: {"dim": int(e.vector.shape[0]), "encoder": e.encoder_id},
    Poses: _poses,
    Detections: _detections,
    Crops: lambda c: {"items": [{"trigger": i.trigger.category.value,
                                 "trigger_ts": round(i.trigger.ts, 3),
                                 "frame_ts": round(i.frame_ts, 3),
                                 "width": int(i.image.shape[1]),
                                 "height": int(i.image.shape[0])} for i in c.items]},
    Answer: _answer,
    BoxEmbeddings: lambda b: {"model": b.model_id, "frames": len(b.frames),
                              "boxes": sum(len(f.items) for f in b.frames),
                              "dim": next((int(i.vector.shape[0]) for f in b.frames
                                           for i in f.items if i.vector is not None), 0)},
    Count: lambda c: {"value": c.value, "groups": c.groups, "window_s": c.window_s},
    Points: lambda p: {"frames": len(p.frames), "points": sum(len(f.points) for f in p.frames),
                       "subjects": sorted({pt.subject for f in p.frames for pt in f.points}),
                       "tracks": sorted({pt.track_id for f in p.frames for pt in f.points
                                         if pt.track_id is not None})},
    ActionScores: lambda a: {"label": a.label, "unknown": a.unknown,
                             "top": [{"step_id": s, "score": round(v, 4)} for s, v in a.top(5)]},
}


def summarize(value: Any) -> Any:
    if isinstance(value, list):
        return [summarize(item) for item in value]
    summarizer = SUMMARIZERS.get(type(value))
    if summarizer is not None:
        return summarizer(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return {"type": type(value).__name__}


def tick_record(result: TickResult) -> dict[str, Any]:
    return {
        "ts": round(result.tick_ts, 3),
        "nodes": {node_id: {"status": run.status.value, "ms": round(run.duration_ms, 2),
                            "message": run.message} for node_id, run in result.runs.items()},
        "outputs": {node_id: {port: summarize(value) for port, value in outputs.items()}
                    for node_id, outputs in result.outputs.items()},
    }


class RunManager:
    def __init__(self, root: Path, *, videos: VideoLibrary, registry: Registry,
                 events: EventStore, station_id: str, prototypes_dir: Path | None = None,
                 examples_dir: Path | None = None,
                 gpu_lock: "threading.Lock | None" = None,
                 alerts: AlertStore | None = None,
                 evidence: EvidenceWriter | None = None,
                 records: RecordStore | None = None) -> None:
        """``gpu_lock`` is held while a run works; teach and benchmark jobs share it, so
        their models never load on the GPU at the same time as a run's."""
        self.root = root
        self.prototypes_dir, self.examples_dir = prototypes_dir, examples_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.videos, self.registry, self.events = videos, registry, events
        self.alerts = alerts
        self.evidence = evidence
        self.records = records
        self.station_id = station_id
        self.gpu_lock = gpu_lock or threading.Lock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._lock = threading.Lock()
        self._active: Run | None = None
        self._active_ticks: list[dict[str, Any]] = []
        self._thread: threading.Thread | None = None
        self._stopping = threading.Event()
        self._fail_interrupted()

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._work, name="vi-runs", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Cancel the active run, leave queued runs (marked interrupted on next start)."""
        self._stopping.set()
        if self._thread and self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout)
            if self._thread.is_alive():
                log.warning("run worker did not stop within %.0fs", timeout)

    def submit(self, request: RunRequest) -> Run:
        """Queue a run. Raises GraphError for a graph that does not compile."""
        if self._stopping.is_set():
            raise RunError("server is shutting down")
        video = self.videos.get(request.video_id)
        compiled = compile_graph(request.graph, self.registry)
        try:
            window_camera(compiled)
            if self.prototypes_dir is not None:
                check_prototypes(request.graph, self.registry, self.prototypes_dir)
        except (GraphInputError, PrototypeError) as exc:
            raise RunError(str(exc)) from exc
        if video.duration_s / request.stride_s > MAX_TICKS:
            raise RunError(f"{video.duration_s:.0f}s at stride {request.stride_s}s is more than "
                           f"{MAX_TICKS} ticks; raise stride_s")
        if pose_frames(compiled, video.duration_s, video.fps) > MAX_POSE_FRAMES:
            raise RunError(f"{video.duration_s:.0f}s of pose tracking and object finding is "
                           f"more than {MAX_POSE_FRAMES} frames; lower the nodes' fps")
        run = Run(id=uuid.uuid4().hex[:12], status=RunStatus.QUEUED,
                  created_at=datetime.now(UTC), **request.model_dump())
        self._save(run)
        self._queue.put(run.id)
        return run

    def get(self, run_id: str, *, with_ticks: bool = True) -> dict[str, Any]:
        with self._lock:
            if self._active is not None and self._active.id == run_id:
                data = self._active.model_dump(mode="json")
                if with_ticks:
                    data["ticks"] = list(self._active_ticks)
                return data
        run = self._load(run_id)
        data = run.model_dump(mode="json")
        if with_ticks:
            ticks_path = self.root / f"{run_id}.ticks.json"
            data["ticks"] = _read_json_list(ticks_path)
        return data

    def list(self) -> list[dict[str, Any]]:
        rows = []
        for path in self.root.glob("*.json"):
            if path.name.endswith(".ticks.json"):
                continue
            try:
                rows.append(self.get(path.stem, with_ticks=False))
            except (RunNotFound, ValidationError, ValueError):
                continue
        return sorted(rows, key=lambda r: r["created_at"], reverse=True)

    def _work(self) -> None:
        while (run_id := self._queue.get()) is not None:
            if self._stopping.is_set():
                break
            try:
                with self.gpu_lock:  # the run stays queued while a teach job holds the GPU
                    if self._stopping.is_set():
                        break
                    self._execute(self._load(run_id))
            except Exception:  # one broken run (disk full, bad file) must not stop the worker
                log.exception("run %s could not be executed or saved", run_id)
            finally:
                with self._lock:
                    self._active, self._active_ticks = None, []

    def _execute(self, run: Run) -> None:
        run.status = RunStatus.RUNNING
        with self._lock:
            self._active, self._active_ticks = run, []
        self._save(run)
        ticks: list[dict[str, Any]] = []
        try:
            compiled = compile_graph(run.graph, self.registry)
            camera_id = window_camera(compiled)
            video = self.videos.get(run.video_id)
            buffer = FrameBuffer(camera_id, max_seconds=max(4.0, window_seconds(compiled) + 1.0),
                                 max_frames=10_000)
            mode = ExecutionMode.DEPLOYED if run.store_events else ExecutionMode.PREVIEW
            services = Services(station_id=self.station_id, frames={camera_id: buffer},
                                events=self.events, alerts=self.alerts,
                                evidence=self.evidence,
                                prototypes_dir=self.prototypes_dir,
                                examples_dir=self.examples_dir, records=self.records)
            engine = Engine(compiled, services, mode)

            def on_tick(result: TickResult) -> None:
                record = tick_record(result)
                ticks.append(record)
                with self._lock:
                    self._active_ticks.append(record)
                    if video.duration_s > 0:
                        run.progress = min(1.0, result.tick_ts / video.duration_s)

            source = VideoFileSource(self.videos.path(run.video_id), camera_id=camera_id,
                                     max_side=run.max_side)
            stats = OfflineRunner(source, buffer, engine, stride_s=run.stride_s,
                                  on_tick=on_tick, cancel=self._stopping).run()
            run.summary = stats.summary()
            if self._stopping.is_set():
                run.status, run.error = RunStatus.FAILED, "cancelled: server shutting down"
            else:
                run.status, run.progress = RunStatus.DONE, 1.0
        except Exception as exc:
            log.exception("run %s failed", run.id)
            run.status, run.error = RunStatus.FAILED, f"{type(exc).__name__}: {exc}"
        replace_atomic(self.root / f"{run.id}.ticks.json", _dumps(ticks))
        self._save(run)

    def _save(self, run: Run) -> None:
        replace_atomic(self.root / f"{run.id}.json", run.model_dump_json(indent=2))

    def _load(self, run_id: str) -> Run:
        path = self.root / f"{run_id}.json"
        if not run_id.isalnum() or not path.is_file():
            raise RunNotFound(f"run {run_id} not found")
        return Run.model_validate_json(path.read_text(encoding="utf-8"))

    def _fail_interrupted(self) -> None:
        for path in self.root.glob("*.json"):
            if path.name.endswith(".ticks.json"):
                continue
            try:
                run = Run.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, ValidationError):
                continue
            if run.status in (RunStatus.QUEUED, RunStatus.RUNNING):
                self._save(run.model_copy(update={
                    "status": RunStatus.FAILED, "error": "interrupted by a server restart"}))


def _read_json_list(path: Path) -> list[Any]:
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []


def _dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"))
