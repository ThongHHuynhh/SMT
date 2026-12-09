"""The editor's own run of the canvas (Play once / Continuous), for testing and debugging.

One run at a time. It runs the graph as shown, unsaved, in preview mode: nodes that write
outside the run (store events, records, alerts) are skipped, so nothing is stored. Cameras a
Video / image node plays are read from that file; other cameras share Live's frames while
Live runs (read only: Live is not disturbed). After each tick every node's status, run time,
output summary and picture are kept for the node cards, Probe nodes and the Viewer.

A continuous run stops by itself when nobody has asked for its status for ``IDLE_S`` (the
page was closed), and a run once stops after the first tick whose inputs all produced frames.
"""

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from app.platform.context import ExecutionMode, Services
from app.platform.engine import Engine, NodeStatus, TickResult
from app.platform.graph import CompiledGraph, GraphError, compile_graph
from app.platform.registry import Registry
from app.platform.types import PortType
from app.runtime.call_log import ModelCallLog
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.graph_inputs import (
    WINDOW_NODES,
    GraphInputError,
    media_cameras,
    window_cameras,
    window_seconds,
)
from app.runtime.peek import CARD, PROBE, VIEWER_SIDE, jpeg, picture_of, summarize
from app.runtime.sources import CameraSource

log = logging.getLogger(__name__)

Mode = Literal["once", "continuous"]
IDLE_S = 60.0  # a continuous run nobody watches stops after this long
ONCE_TIMEOUT_S = 30.0
MAX_BUFFER_FPS = 60
PROBE_TYPE = "result.probe"


class EditorError(ValueError):
    def __init__(self, message: str, issues: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.issues = issues or []


@dataclass(slots=True)
class _Feed:
    camera_id: str
    buffer: Any  # FrameBuffer we fill, or Live's (read only)
    source: CameraSource | None  # None: Live's camera
    label: str


@dataclass(slots=True)
class _Run:
    run_id: str
    mode: Mode
    engine: Engine
    feeds: list[_Feed]
    inputs: list[str]  # window / media node ids
    probes: set[str]
    stride_s: float
    started_at: float = field(default_factory=time.time)
    stop: threading.Event = field(default_factory=threading.Event)
    threads: list[threading.Thread] = field(default_factory=list)
    seq: int = 0
    tick_ts: float | None = None
    nodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    pictures: dict[str, np.ndarray] = field(default_factory=dict)
    error: str | None = None
    done: bool = False


class EditorSession:
    def __init__(self, registry: Registry, *, video_path: Any, live: Any = None,
                 station_id: str = "station-1", prototypes_dir: Any = None,
                 examples_dir: Any = None, model_calls: ModelCallLog | None = None) -> None:
        self.registry = registry
        self.model_calls = model_calls  # in memory only (Results → Model calls)
        self._video_path = video_path  # video id -> Path (raises LookupError when missing)
        self._live = live
        self.station_id = station_id
        self.prototypes_dir, self.examples_dir = prototypes_dir, examples_dir
        self._lock = threading.Lock()  # start / stop / the run handle
        self._state = threading.Lock()  # what the tick thread publishes
        self._run: _Run | None = None
        self._last_run: _Run | None = None
        self._seen = time.monotonic()

    # --- lifecycle --------------------------------------------------------------------------

    def start(self, graph_json: dict[str, Any], mode: Mode, stride_s: float = 0.5
              ) -> dict[str, Any]:
        from app.platform.graph import parse_graph  # the API parses; tests pass dicts too

        with self._lock:
            self._stop_locked()
            try:
                compiled = compile_graph(parse_graph(graph_json), self.registry)
            except GraphError as exc:
                issues = [i.to_dict() for i in getattr(exc, "issues", [])]
                raise EditorError(str(exc), issues) from exc
            run_id = uuid.uuid4().hex[:8]
            feeds = self._feeds(compiled, run_id)
            services = Services(station_id=self.station_id,
                                frames={f.camera_id: f.buffer for f in feeds},
                                prototypes_dir=self.prototypes_dir,
                                examples_dir=self.examples_dir,
                                model_calls=None if self.model_calls is None else
                                self.model_calls.scope("editor", run_id, self.station_id))
            engine = Engine(compiled, services, ExecutionMode.PREVIEW, async_inline=False)
            run = _Run(run_id, mode, engine, feeds,
                       inputs=[n.id for n in compiled.nodes if n.spec.type in WINDOW_NODES],
                       probes={n.id for n in compiled.nodes if n.spec.type == PROBE_TYPE},
                       stride_s=stride_s)
            for feed in feeds:
                if feed.source is not None:
                    feed.source.open()
                    t = threading.Thread(target=self._acquire, args=(run, feed),
                                         name=f"vi-editor-{feed.camera_id}", daemon=True)
                    run.threads.append(t)
            run.threads.append(threading.Thread(target=self._tick_loop, args=(run,),
                                                name="vi-editor-tick", daemon=True))
            self._run = self._last_run = run
            self._seen = time.monotonic()
            for t in run.threads:
                t.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._stop_locked()
        return self.status()

    def close(self) -> None:
        self.stop()

    def _stop_locked(self) -> None:
        run = self._run
        if run is None:
            return
        run.stop.set()
        for feed in run.feeds:
            if feed.source is not None:
                feed.source.interrupt()
        for t in run.threads:
            if t is not threading.current_thread():
                t.join(5.0)
        run.engine.close()
        self._run = None

    def _feeds(self, compiled: CompiledGraph, run_id: str) -> list[_Feed]:
        if not any(n.spec.type in WINDOW_NODES for n in compiled.nodes):
            return []  # e.g. recorded observations: ticks on the wall clock
        try:
            media = media_cameras(compiled)
        except GraphInputError as exc:
            raise EditorError(str(exc)) from exc
        seconds = max(4.0, window_seconds(compiled) + 1.0)
        feeds = []
        for camera in window_cameras(compiled):
            if camera in media:
                try:
                    path = self._video_path(media[camera])
                except LookupError as exc:
                    raise EditorError(f"camera {camera}: {exc}") from exc
                feeds.append(_Feed(camera, FrameBuffer(camera, max_seconds=seconds,
                                                       max_frames=int(seconds * MAX_BUFFER_FPS)
                                                       + 10),
                                   CameraSource(str(path), camera_id=camera, max_side=960,
                                                session_prefix=f"editor-{run_id}:"),
                                   f"video:{media[camera]}"))
                continue
            shared = self._live.frame_reader(camera) if self._live is not None else None
            if shared is None:
                raise EditorError(f"camera {camera} has no picture: add a Video / image node "
                                  f"for it, or start Live")
            if shared.max_seconds < seconds - 1.0:
                raise EditorError(f"camera {camera}: Live keeps {shared.max_seconds:.0f} s of "
                                  f"frames, this workflow needs {seconds - 1.0:.0f} s")
            feeds.append(_Feed(camera, shared, None, "live"))
        return feeds

    # --- threads ----------------------------------------------------------------------------

    def _acquire(self, run: _Run, feed: _Feed) -> None:
        assert feed.source is not None
        try:
            while not run.stop.is_set():
                frame = feed.source.read()
                if frame is None:
                    break
                feed.buffer.append(frame)
        except Exception as exc:
            log.exception("editor run: reading %s failed", feed.label)
            self._finish(run, f"{feed.camera_id}: {type(exc).__name__}: {exc}")
        finally:
            try:
                feed.source.close()
            except Exception:
                log.exception("closing the editor source failed")

    def _newest(self, run: _Run) -> float | None:
        if not run.feeds:
            return time.time()
        stamps = [t for f in run.feeds if (t := f.buffer.latest_ts()) is not None]
        return max(stamps) if stamps else None

    def _tick_loop(self, run: _Run) -> None:
        deadline = time.monotonic() + ONCE_TIMEOUT_S
        next_wake = time.monotonic()
        last: float | None = None
        while not run.stop.wait(max(0.0, next_wake - time.monotonic())):
            next_wake += run.stride_s
            if time.monotonic() > next_wake:  # overran: drop the missed ticks
                next_wake = time.monotonic() + run.stride_s
            if run.mode == "continuous" and time.monotonic() - self._seen > IDLE_S:
                self._finish(run, None)
                return
            if run.mode == "once" and time.monotonic() > deadline:
                self._finish(run, "no frames from the inputs within "
                                  f"{ONCE_TIMEOUT_S:.0f} s")
                return
            tick_ts = self._newest(run)
            if tick_ts is None or tick_ts == last:
                continue
            last = tick_ts
            try:
                result = run.engine.tick(tick_ts)
            except Exception as exc:  # node errors are caught by the engine
                log.exception("editor tick failed")
                self._finish(run, f"{type(exc).__name__}: {exc}")
                return
            self._publish(run, result)
            if run.mode == "once" and all(
                    (r := result.runs.get(n)) is not None and r.status is NodeStatus.OK
                    for n in run.inputs):
                self._finish(run, None)
                return

    def _finish(self, run: _Run, error: str | None) -> None:
        """A run that ends by itself (once done, idle, failed): stop reading and drop its
        async work at once; threads are joined by the next start or stop."""
        with self._state:
            run.error = run.error or error
            run.done = True
        run.stop.set()
        run.engine.close()  # idempotent; never waits for a tick
        for feed in run.feeds:
            if feed.source is not None:
                feed.source.interrupt()

    def _publish(self, run: _Run, result: TickResult) -> None:
        spec = {n.id: n for n in run.engine.graph.nodes}
        nodes: dict[str, dict[str, Any]] = {}
        pictures: dict[str, np.ndarray] = {}
        for node_id, ran in result.runs.items():
            produced = result.outputs.get(node_id) or {}
            budget = PROBE if node_id in run.probes else CARD
            node = spec.get(node_id)
            ports = {p.name: p.type for p in node.spec.outputs} if node else {}
            summary = {name: summarize(value, budget) for name, value in produced.items()
                       if ports.get(name) is not PortType.EVENTS or value}
            picture = next((p for v in produced.values() if (p := picture_of(v)) is not None),
                           None)
            if picture is not None:
                pictures[node_id] = picture
            nodes[node_id] = {"status": ran.status.value, "ms": round(ran.duration_ms, 2),
                              "message": ran.message, "summary": summary,
                              "picture": picture is not None}
        with self._state:
            run.seq += 1
            run.tick_ts = result.tick_ts
            # A node that skipped keeps showing its last picture.
            run.pictures = {**run.pictures, **pictures}
            for node_id, info in nodes.items():
                if not info["picture"] and node_id in run.pictures:
                    info["picture"] = True
            run.nodes = nodes

    # --- reading ----------------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        self._seen = time.monotonic()
        run = self._last_run
        if run is None:
            return {"running": False, "run_id": None, "mode": None, "seq": 0, "nodes": {},
                    "error": None, "sources": {}}
        with self._state:
            return {"running": self._run is run and not run.done, "run_id": run.run_id,
                    "mode": run.mode, "seq": run.seq, "tick_ts": run.tick_ts,
                    "started_at": run.started_at, "error": run.error,
                    "sources": {f.camera_id: f.label for f in run.feeds},
                    "nodes": run.nodes}

    def picture(self, node_id: str, max_side: int) -> bytes | None:
        run = self._last_run
        if run is None:
            return None
        with self._state:
            image = run.pictures.get(node_id)
        return jpeg(image, min(max_side, VIEWER_SIDE)) if image is not None else None
