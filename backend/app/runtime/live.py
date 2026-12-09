"""Live monitoring on the edge PC: the deployed graph on a camera, all day.

One camera per station by default (the graph's window nodes read one camera); with
``cameras`` in the settings, one station with several cameras, each with its own thread,
buffer, reconnects and source session (``app.runtime.station``). The manager runs the
active deployment in deployed mode, so its event store node writes events. It is built to
run unattended:

- ``want_running`` remembers that monitoring should be on (Start, or autostart) until
  Stop is pressed; a failed start or restart is retried every ``RETRY_S`` seconds.
- A new deployment or new settings restart it. Each run has a number (``run_id``);
  ticks from an older run are dropped, and the page resets when the number changes.
- A run whose threads have not finished stopping blocks the next start, so a camera
  is never opened twice.
- Camera drops and returns become events (``camera_disconnected`` / ``_reconnected``),
  from changes the camera records as they happen.
- Nodes failing on the latest tick are reported in the status.
- If the camera thread dies (an exception in the capture backend), the run restarts.
- Open zone stays are tracked here from every tick, so a page that missed ticks still
  shows which zones are occupied.
"""

import logging
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from app.core.files import replace_atomic
from app.library.videos import VideoLibrary, VideoNotFound
from app.platform.context import ExecutionMode, Services
from app.platform.deployments import DeploymentStore
from app.platform.engine import Engine, NodeStatus, TickResult
from app.platform.graph import CompiledGraph, compile_graph
from app.platform.registry import Registry
from app.platform.types import Event, EventCategory, Frame
from app.runtime.call_log import ModelCallLog
from app.runtime.evidence import EvidenceWriter
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.graph_inputs import (
    GraphInputError,
    media_cameras,
    window_camera,
    window_cameras,
    window_seconds,
)
from app.runtime.jobs import tick_record
from app.runtime.node_trace import NodeTrace
from app.runtime.runner import LiveRunner
from app.runtime.sources import CameraSource
from app.runtime.station import CameraFeed, StationRunner
from app.storage.alerts import AlertStore
from app.storage.events import EventStore
from app.storage.node_stats import NodeStatsRollup
from app.storage.records import RecordStore

log = logging.getLogger(__name__)

KEEP_TICKS = 600  # about 5 minutes at the default stride
WATCH_S = 2.0  # how often the watcher checks the deployment, the camera and retries
RETRY_S = 10.0  # wait between automatic start attempts
STOP_TIMEOUT_S = 8.0  # a camera read can block up to the 5 s stream read timeout
MAX_BUFFER_FPS = 60  # buffer frame cap = window seconds x this, bounding memory


class LiveError(RuntimeError):
    pass


def valid_source(value: str) -> str:
    value = value.strip()
    if value.isdigit() or value.startswith(("rtsp://", "rtsps://", "http://", "https://",
                                            "video:")):
        return value
    raise ValueError("use a camera index, an rtsp:// or http(s):// URL, or video:<id>")


class CameraConfig(BaseModel):
    """One camera of a station with several cameras."""

    id: str = Field(pattern=r"^[A-Za-z0-9_\-]{1,64}$",
                    description="Camera id the graph's Camera window nodes read, e.g. cam1.")
    source: str = Field(description="USB index, rtsp:// or http(s):// stream, or video:<id>.")
    max_side: int | None = Field(default=960, ge=64, le=4096,
                                 description="Downscale frames to this longest side.")

    @field_validator("source")
    @classmethod
    def _known_source(cls, value: str) -> str:
        return valid_source(value)


class LiveConfig(BaseModel):
    source: str = Field(default="0", description="USB camera index (0, 1, ...), an rtsp:// or "
                                                 "http(s):// stream, or video:<id> to play a "
                                                 "library video as a camera.")
    max_side: int | None = Field(default=960, ge=64, le=4096,
                                 description="Downscale frames to this longest side.")
    stride_s: float = Field(default=0.5, ge=0.1, le=10, description="Seconds between ticks.")
    autostart: bool = Field(default=False, description="Start when the server starts.")
    cameras: list[CameraConfig] = Field(default_factory=list, max_length=8, description=(
        "Several cameras of one station. Empty: the one camera above (Source, Max side)."))
    warmup: bool = Field(default=False, description=(
        "Load the graph's models (vision model) when monitoring starts instead of at the "
        "first question."))

    @field_validator("source")
    @classmethod
    def _known_source(cls, value: str) -> str:
        return valid_source(value)

    @field_validator("cameras")
    @classmethod
    def _unique(cls, value: list[CameraConfig]) -> list[CameraConfig]:
        if len({c.id for c in value}) != len(value):
            raise ValueError("camera ids must be different")
        return value


class LiveManager:
    def __init__(self, root: Path, *, deployments: DeploymentStore, registry: Registry,
                 events: EventStore, videos: VideoLibrary, station_id: str,
                 prototypes_dir: Path | None = None, examples_dir: Path | None = None,
                 alerts: AlertStore | None = None,
                 evidence: EvidenceWriter | None = None,
                 records: RecordStore | None = None,
                 model_calls: ModelCallLog | None = None) -> None:
        self.root = root
        self.model_calls = model_calls  # in memory only (Results → Model calls)
        self.root.mkdir(parents=True, exist_ok=True)
        self.deployments, self.registry, self.events = deployments, registry, events
        self.alerts = alerts
        self.evidence = evidence
        self.records = records
        self.videos, self.station_id, self.prototypes_dir = videos, station_id, prototypes_dir
        self.examples_dir = examples_dir
        self._lock = threading.RLock()  # start, stop, config; held while threads join
        # Ticks have their own lock: the tick thread's callback must never wait for _lock,
        # or stop() (holding _lock while joining that thread) would deadlock.
        self._tick_lock = threading.Lock()
        self._runner: LiveRunner | StationRunner | None = None
        # stopped, but a thread has not ended yet
        self._retired: LiveRunner | StationRunner | None = None
        self._sources: list[CameraSource] = []  # first: the camera shown by default
        self._engine: Engine | None = None
        self._buffers: dict[str, FrameBuffer] = {}
        self._models: dict[str, str] = {}  # node id -> loading / ready / error (warm-up)
        self._revision: int | None = None
        self._started_at: float | None = None
        self._error: str | None = None
        self._want_running = False
        self._next_try = 0.0
        # Runs are "<boot>-<n>": unique across server restarts, so an open page notices.
        self._boot = uuid.uuid4().hex[:8]
        self._runs = 0
        self._run_id = ""
        self._ticks: deque[dict[str, Any]] = deque(maxlen=KEEP_TICKS)
        self._seq = 0
        self._failing: dict[str, str] = {}  # node id -> message, from the latest tick
        # (node, zone, subject, track) -> entered ts, for stays not yet exited
        self._open_stays: dict[tuple[str, str, str | None, str | None], float] = {}
        self._views: dict[str, Any] = {}  # node id -> what it shows (e.g. procedure state)
        self._node_stats: NodeStatsRollup | None = None  # this run's, under _tick_lock
        # What each node got and gave (Live → Workflow), memory only; kept after a stop
        # until the next start.
        self._trace: NodeTrace | None = None
        self._stop_watch = threading.Event()
        self._watcher: threading.Thread | None = None

    # --- config --------------------------------------------------------------------------

    @property
    def _config_path(self) -> Path:
        return self.root / "config.json"

    def config(self) -> LiveConfig:
        try:
            return LiveConfig.model_validate_json(self._config_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError):
            return LiveConfig()

    def set_config(self, config: LiveConfig) -> dict[str, Any]:
        with self._lock:
            replace_atomic(self._config_path, config.model_dump_json(indent=2))
            if self._want_running:
                self._restart("settings changed")
            return self.status()

    # --- lifecycle -----------------------------------------------------------------------

    def open(self) -> None:
        """Start the watcher; with autostart, monitoring starts on its first check, so a
        slow camera never holds up server start."""
        self._want_running = self.config().autostart
        self._next_try = 0.0
        self._stop_watch.clear()
        self._watcher = threading.Thread(target=self._watch, name="vi-live-watch", daemon=True)
        self._watcher.start()

    def close(self) -> None:
        self._stop_watch.set()
        if self._watcher is not None:
            self._watcher.join(5.0)
        with self._lock:
            self._stop_runner()  # stop without clearing want_running: autostart decides next

    @property
    def running(self) -> bool:
        return self._runner is not None and self._runner.running

    def start(self) -> dict[str, Any]:
        """Start now; if this attempt fails, the watcher keeps retrying until Stop."""
        with self._lock:
            self._want_running = True
            self._try_start()
            if not self.running and self._error:
                raise LiveError(self._error)
            return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._want_running = False
            self._stop_runner()
            return self.status()

    def _try_start(self) -> None:
        self._next_try = time.monotonic() + RETRY_S
        if self.running:
            return
        if self._retired is not None:
            if self._retired.running:  # threads of an earlier run have not ended yet
                self._error = "the previous run is still stopping (camera busy)"
                return
            self._retired = None
        if self._runner is not None:  # its threads ended on their own: clear it
            self._stop_runner()
        try:
            self._start_runner()
            self._error = None
        except LiveError as exc:
            self._error = str(exc)
            log.warning("live start failed: %s", exc)

    def _start_runner(self) -> None:
        deployment = self.deployments.active()
        if deployment is None:
            raise LiveError("nothing is deployed; deploy a graph first")
        config = self.config()
        run_id = f"{self._boot}-{self._runs + 1}"  # frames carry it in their source session
        try:
            compiled = compile_graph(deployment.graph, self.registry)
            media = media_cameras(compiled)  # cameras a Video / image node plays
            if config.cameras:  # a station with several cameras
                wanted = window_cameras(compiled)
                configured = {c.id: c for c in config.cameras}
                missing = [c for c in wanted if c not in configured and c not in media]
                if missing:
                    raise LiveError(f"the graph reads cameras {missing} that are not in the "
                                    "live settings")
                sources = [self._camera(f"video:{media[c]}", c, config.max_side, run_id)
                           if c in media else
                           self._camera(configured[c].source, c, configured[c].max_side,
                                        run_id) for c in wanted]
            else:
                camera_id = window_camera(compiled)
                source = f"video:{media[camera_id]}" if camera_id in media else config.source
                sources = [self._camera(source, camera_id, config.max_side, run_id)]
        except (GraphInputError, VideoNotFound, ValueError) as exc:
            raise LiveError(str(exc)) from exc
        seconds = max(4.0, window_seconds(compiled) + 1.0)
        buffers = {s.camera_id: FrameBuffer(s.camera_id, max_seconds=seconds,
                                            max_frames=int(seconds * MAX_BUFFER_FPS) + 10)
                   for s in sources}
        services = Services(station_id=self.station_id, deployment_revision=deployment.revision,
                            frames=dict(buffers), events=self.events, alerts=self.alerts,
                            evidence=self.evidence,
                            prototypes_dir=self.prototypes_dir, examples_dir=self.examples_dir,
                            records=self.records,
                            model_calls=None if self.model_calls is None else
                            self.model_calls.scope("live", run_id, self.station_id))
        if self.records is not None:  # work open before this start can no longer be judged
            try:
                closed = self.records.close_open(self.station_id, "monitoring restarted")
                if closed:
                    log.info("%d open inspections marked missed (restart)", closed)
            except Exception:
                log.exception("could not close open inspections")
        # Async nodes (slow models) run on a worker so the camera tick never waits.
        engine = Engine(compiled, services, ExecutionMode.DEPLOYED, async_inline=False)
        with self._tick_lock:
            self._runs += 1
            self._run_id = run_id
            self._ticks.clear()
            self._failing = {}
            self._open_stays = {}
            self._views = {}
            self._models = {}
            self._node_stats = NodeStatsRollup(self.station_id, deployment.revision)
            self._trace = NodeTrace(compiled)
        runner: LiveRunner | StationRunner
        if config.cameras:
            runner = StationRunner(
                [CameraFeed(s.camera_id, s, buffers[s.camera_id]) for s in sources], engine,
                stride_s=config.stride_s,
                on_tick=lambda result: self._on_tick(run_id, result, engine))
        else:
            runner = LiveRunner(sources[0], buffers[sources[0].camera_id], engine,
                                stride_s=config.stride_s, pace_to_source=False,
                                on_tick=lambda result: self._on_tick(run_id, result, engine))
        runner.start()  # cameras open in their acquisition threads, not here
        self._runner, self._sources, self._buffers = runner, sources, buffers
        self._engine = engine
        self._revision, self._started_at = deployment.revision, time.time()
        if config.warmup:
            self._warm_up(run_id, compiled)
        log.info("live run %s started: revision %s on cameras %s", run_id,
                 deployment.revision, [s.camera_id for s in sources])

    def _warm_up(self, run_id: str, compiled: CompiledGraph) -> None:
        """Load the graph's models in the background, one after another; the status says
        which are loading, ready or failed. Models with the same settings load once."""
        nodes = [n for n in compiled.nodes if n.spec.warmup is not None]
        with self._tick_lock:
            self._models = {n.id: "loading" for n in nodes}

        def load() -> None:
            for n in nodes:
                assert n.spec.warmup is not None
                try:
                    n.spec.warmup(n.params)
                    state = "ready"
                except Exception as exc:  # reported, never silent; the node fails later
                    log.warning("warm-up of %s failed: %s", n.id, exc)
                    state = f"error: {type(exc).__name__}: {exc}"[:300]
                with self._tick_lock:
                    if self._run_id != run_id:
                        return
                    self._models[n.id] = state

        if nodes:
            threading.Thread(target=load, name="vi-warmup", daemon=True).start()

    def _stop_runner(self) -> None:
        runner, sources = self._runner, self._sources
        if runner is None:
            return
        stats = runner.stop(timeout=STOP_TIMEOUT_S)
        for source in sources:
            self._store_camera_changes(source)
        self._flush_node_stats(None)
        if runner.running:  # a thread is stuck (e.g. inside a camera read): keep owning it
            log.warning("live run did not stop within %.0f s", STOP_TIMEOUT_S)
            self._retired = runner
        self._error = stats.error or self._error
        if self._engine is not None:
            self._engine.close()  # drops pending async jobs; a running one finishes unseen
        self._runner, self._sources, self._engine = None, [], None
        log.info("live stopped")

    def reload(self, reason: str) -> None:
        """Restart a running monitor so it reads files that changed under it (a taught set
        updated from the cloud). Does nothing when monitoring is stopped."""
        with self._lock:
            if self.running:
                self._restart(reason)

    def _restart(self, reason: str) -> None:
        log.info("live restarting: %s", reason)
        self._stop_runner()
        self._try_start()

    def _camera(self, source: str, camera_id: str, max_side: int | None,
                run_id: str) -> CameraSource:
        if source.startswith("video:"):
            source = str(self.videos.path(source.removeprefix("video:")))
        return CameraSource(source, camera_id=camera_id, max_side=max_side,
                            session_prefix=f"{run_id}:")

    # --- watching ------------------------------------------------------------------------

    def _watch(self) -> None:
        while not self._stop_watch.wait(WATCH_S):
            try:
                self._check()
            except Exception:  # the watcher must survive anything one check runs into
                log.exception("live watcher check failed")

    def _check(self) -> None:
        with self._lock:
            if not self._want_running:
                return
            if self.running:
                assert self._runner is not None
                if self._runner.source_finished:  # the camera thread died
                    self._restart(f"camera thread ended: {self._runner.stats.error}")
                    return
                active = self.deployments.active()
                if active is None:
                    self._stop_runner()
                    self._error = "nothing is deployed"
                elif active.revision != self._revision:
                    self._restart(f"revision {active.revision} deployed")
                for source in self._sources:
                    self._store_camera_changes(source)
                self._flush_node_stats(time.time())
            elif time.monotonic() >= self._next_try:
                self._try_start()

    def _store_camera_changes(self, source: CameraSource) -> None:
        events = [Event(EventCategory.CAMERA_RECONNECTED if change.connected
                        else EventCategory.CAMERA_DISCONNECTED, change.at, source.camera_id,
                        evidence={"source": source.source, "error": change.error,
                                  "reconnects": change.reconnects})
                  for change in source.drain_changes()]
        if events:
            try:
                self.events.write(events, station_id=self.station_id,
                                  deployment_revision=self._revision)
            except Exception:
                log.exception("could not store camera events")

    def _flush_node_stats(self, now: float | None) -> None:
        """Store the node minutes finished before ``now`` (all of them, ending the run's
        rollup, when None)."""
        with self._tick_lock:
            rollup = self._node_stats
            rows = rollup.take(now) if rollup is not None else []
            if now is None:
                self._node_stats = None
        if rows and self.records is not None:
            try:
                self.records.write_node_stats(rows)
            except Exception:
                log.exception("could not store node stats")

    def _on_tick(self, run_id: str, result: TickResult, engine: Engine | None = None) -> None:
        record = tick_record(result)
        views = engine.views() if engine is not None else {}
        failing = {node: run.message or "failed" for node, run in result.runs.items()
                   if run.status is NodeStatus.FAILED}
        zone_events = sorted(
            ((node, e) for node, outputs in result.outputs.items()
             for value in outputs.values() if isinstance(value, list)
             for e in value if isinstance(e, Event) and e.zone_id is not None),
            key=lambda item: item[1].ts)
        with self._tick_lock:
            if run_id != self._run_id:  # a slow tick of a run that was replaced
                return
            trace = self._trace
        if trace is not None:
            trace.add(result)  # its own lock: summaries are made outside the tick lock
        with self._tick_lock:
            if run_id != self._run_id:
                return
            self._seq += 1
            self._ticks.append({"seq": self._seq, **record})
            self._failing = failing
            self._views = views
            if self._node_stats is not None:
                self._node_stats.add(time.time(), result.runs, result.outputs)
            for node, e in zone_events:
                key = (node, str(e.zone_id), e.subject, e.track_id)
                if e.category is EventCategory.ZONE_ENTERED:
                    self._open_stays[key] = e.ts
                elif e.category is EventCategory.ZONE_EXITED:
                    self._open_stays.pop(key, None)

    # --- views ---------------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        with self._lock:
            runner, sources, engine = self._runner, self._sources, self._engine
            running = self.running
            stats = runner.stats if runner is not None else None
            with self._tick_lock:
                failing, run_id, seq = dict(self._failing), self._run_id, self._seq
                models = dict(self._models)
            cameras = self._camera_status(runner, sources) if running else []
            return {
                "running": running,
                "want_running": self._want_running,
                "run_id": run_id,
                "revision": self._revision if running else None,
                "started_at": self._started_at if running else None,
                "error": (stats.error if stats is not None and stats.error else self._error),
                "failing_nodes": failing if running else {},
                "camera": cameras[0] if cameras else None,  # the first; kept for older pages
                "cameras": cameras,
                "async": engine.async_stats() if engine is not None and running else {},
                "models": models if running else {},
                "stats": None if stats is None else stats.summary(),
                "last_seq": seq,
                "config": self.config().model_dump(),
            }

    @property
    def last_seq(self) -> int:
        with self._tick_lock:
            return self._seq

    def trace(self) -> tuple[str, int | None, NodeTrace | None]:
        """(run id, revision, what each node got and gave) of the newest run."""
        with self._tick_lock:
            return self._run_id, self._revision, self._trace

    def ticks_after(self, seq: int, limit: int = 120) -> dict[str, Any]:
        """Ticks of the current run newer than ``seq``, oldest first, at most ``limit``
        (``more`` says to ask again), the stays open now (who is in which zone) and what
        nodes with a view show now (e.g. where the procedure stands)."""
        with self._tick_lock:
            newer = [t for t in self._ticks if t["seq"] > seq]
            stays = [{"node": n, "zone_id": z, "subject": su, "track_id": t, "since": since}
                     for (n, z, su, t), since in self._open_stays.items()]
            return {"run_id": self._run_id, "ticks": newer[:limit],
                    "more": len(newer) > limit, "open_stays": stays, "views": self._views}

    def _camera_status(self, runner: LiveRunner | StationRunner | None,
                       sources: list[CameraSource]) -> list[dict[str, Any]]:
        if isinstance(runner, StationRunner):
            return runner.cameras()
        out = []
        for source in sources:
            buffer = self._buffers.get(source.camera_id)
            latest = buffer.latest() if buffer is not None else None
            out.append({"id": source.camera_id, "connected": bool(source.status.connected),
                        "frames": source.status.frames, "reconnects": source.status.reconnects,
                        "error": source.status.last_error, "fps": round(source.nominal_fps, 2),
                        "last_frame_age_s": None if latest is None
                        else round(max(0.0, time.time() - latest.ts), 3),
                        "session": None if latest is None else latest.session})
        return out

    def frame_reader(self, camera_id: str) -> FrameBuffer | None:
        """This run's frame buffer of ``camera_id`` (read only for others), or None."""
        if not self.running:
            return None
        return self._buffers.get(camera_id)

    def latest_frame(self, camera_id: str | None = None) -> Frame | None:
        """The newest frame of ``camera_id`` (default: the first camera)."""
        buffers, sources = self._buffers, self._sources
        if not self.running or not sources:
            return None
        buffer = buffers.get(camera_id or sources[0].camera_id)
        return buffer.latest() if buffer is not None else None
