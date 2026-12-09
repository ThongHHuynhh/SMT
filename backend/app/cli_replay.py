"""``vi replay-observations`` (recorded observations through a graph, no camera or model) and
``vi run-station`` (recordings of several cameras on one station timeline)."""

import argparse
import json
import sys
import threading
from pathlib import Path
from typing import Any

from app.core.settings import Settings
from app.platform.context import ExecutionMode, Services
from app.platform.engine import Engine, TickResult
from app.platform.graph import GraphError, GraphIssue, Severity, compile_graph, parse_graph
from app.platform.observations import Observation, ObservationBatch, StateBatch
from app.platform.registry import default_registry
from app.platform.types import Event
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.graph_inputs import window_cameras, window_seconds
from app.runtime.replay import ReplayError, dump_observations, load_observations, replay
from app.runtime.sources import VideoFileSource
from app.runtime.station import CameraFeed, OfflineStationRunner
from app.storage.alerts import AlertStore
from app.storage.db import make_engine, upgrade_database
from app.storage.events import EventStore


def _event_line(node_id: str, event: Event, synthetic: bool) -> dict[str, Any]:
    return {"node": node_id, "event": event.category.value, "ts": round(event.ts, 3),
            "camera_id": event.camera_id, "subject": event.subject, "track_id": event.track_id,
            "action": event.observed_action, "verification": event.verification.value,
            "evidence": event.evidence, "synthetic": synthetic}


def cmd_replay_observations(args: argparse.Namespace, settings: Settings) -> int:
    try:
        raw = json.loads(args.graph.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GraphError([GraphIssue(Severity.ERROR, f"cannot read {args.graph}: {exc}")]) from exc
    compiled = compile_graph(parse_graph(raw), default_registry)
    try:
        recorded = load_observations(args.observations)
    except ReplayError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    failures = 0

    def on_tick(result: TickResult) -> None:
        nonlocal failures
        for node_id, outputs in result.outputs.items():
            for value in outputs.values():
                if isinstance(value, StateBatch):
                    for update in value.items:
                        if args.all_states or update.transition.value != "none":
                            print(json.dumps({"node": node_id, "state": update.to_dict()}))
            for event in outputs.get("events") or []:
                print(json.dumps(_event_line(node_id, event, recorded.synthetic)))
        for node_id in result.failed:
            failures += 1
            print(json.dumps({"node": node_id, "tick_ts": round(result.tick_ts, 3),
                              "error": result.runs[node_id].message}), file=sys.stderr)

    ticks = replay(compiled, recorded.observations,
                   services=Services(station_id=args.station or settings.station_id),
                   stride_s=args.stride, tail_s=args.tail, on_tick=on_tick)
    print(json.dumps({"summary": {"ticks": ticks, "observations": len(recorded.observations),
                                  "synthetic": recorded.synthetic, "node_failures": failures}}),
          file=sys.stderr)
    return 1 if failures else 0


def _feeds(specs: list[str], max_side: int | None, buffer_s: float) -> list[CameraFeed]:
    """``cam0=path`` or ``cam1=path@offset_s`` (where the file starts on the timeline)."""
    feeds = []
    for spec in specs:
        camera, sep, rest = spec.partition("=")
        if not sep or not camera or not rest:
            raise ReplayError(f"--video {spec!r}: use camera=path or camera=path@offset_s")
        path, _, offset = rest.rpartition("@") if "@" in rest else (rest, "", "0")
        try:
            offset_s = float(offset)
        except ValueError as exc:
            raise ReplayError(f"--video {spec!r}: offset {offset!r} is not a number") from exc
        feeds.append(CameraFeed(camera, VideoFileSource(path, camera_id=camera,
                                                        max_side=max_side),
                                FrameBuffer(camera, max_seconds=buffer_s,
                                            max_frames=int(buffer_s * 60) + 10),
                                offset_s=offset_s))
    return feeds


def cmd_run_station(args: argparse.Namespace, settings: Settings) -> int:
    """Replay several recordings of one station on one timeline through a graph."""
    try:
        raw = json.loads(args.graph.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GraphError([GraphIssue(Severity.ERROR, f"cannot read {args.graph}: {exc}")]) from exc
    compiled = compile_graph(parse_graph(raw), default_registry)
    feeds = _feeds(args.video, args.max_side, max(4.0, window_seconds(compiled) + 1.0))
    missing = [c for c in window_cameras(compiled) if c not in {f.camera_id for f in feeds}]
    if missing:
        raise ReplayError(f"the graph reads cameras {missing}: give --video for each")
    engine = make_engine(args.database or settings.resolved_database_url)
    upgrade_database(engine)
    store = EventStore(engine)
    mode = ExecutionMode.PREVIEW if args.preview else ExecutionMode.DEPLOYED
    services = Services(station_id=args.station or settings.station_id,
                        frames={f.camera_id: f.buffer for f in feeds}, events=store,
                        alerts=AlertStore(engine))
    runner_engine = Engine(compiled, services, mode)
    observations: list[Observation] = []

    def on_tick(result: TickResult) -> None:
        for node_id, outputs in result.outputs.items():
            for value in outputs.values():
                if isinstance(value, ObservationBatch):
                    observations.extend(o for o in value.items if not o.fused)
            for event in outputs.get("events") or []:
                print(json.dumps(_event_line(node_id, event, False)))
        for node_id in result.failed:
            print(json.dumps({"node": node_id, "tick_ts": round(result.tick_ts, 3),
                              "error": result.runs[node_id].message}), file=sys.stderr)

    stats = OfflineStationRunner(feeds, runner_engine, stride_s=args.stride,
                                 on_tick=on_tick).run()
    if args.export_observations:
        unique = list({o.observation_id: o for o in observations}.values())
        args.export_observations.write_text(
            dump_observations(unique, synthetic=False,
                              description=f"exported by vi run-station from {args.graph.name}"),
            encoding="utf-8")
    print(json.dumps({"summary": {**stats.summary(),
                                  "cameras": {f.camera_id: f.frames for f in feeds},
                                  "observations": len(observations)}}), file=sys.stderr)
    return 1 if stats.ticks_with_failures else 0


def add_replay_commands(sub: Any) -> None:
    cmd = sub.add_parser("replay-observations", help=(
        "run recorded observations (JSON lines) through a graph with input.observations; "
        "preview only, nothing is stored"))
    cmd.add_argument("observations", type=Path)
    cmd.add_argument("--graph", type=Path, required=True)
    cmd.add_argument("--stride", type=float, default=0.5, help="seconds between ticks")
    cmd.add_argument("--tail", type=float, default=5.0,
                     help="seconds to keep ticking after the last observation")
    cmd.add_argument("--station", default=None, help="station id (default: settings)")
    cmd.add_argument("--all-states", action="store_true",
                     help="print every state update, not only transitions")
    cmd.set_defaults(func=cmd_replay_observations)
    add_prune_command(sub)
    add_bench_command(sub)

    station = sub.add_parser("run-station", help=(
        "replay recordings of one station's cameras on one timeline through a graph"))
    station.add_argument("graph", type=Path)
    station.add_argument("--video", action="append", required=True, metavar="CAM=PATH[@OFFSET]",
                         help="a camera's recording and where it starts on the station "
                              "timeline in seconds (repeat per camera)")
    station.add_argument("--stride", type=float, default=0.5, help="seconds between ticks")
    station.add_argument("--max-side", type=int, default=None, help="downscale frames")
    station.add_argument("--station", default=None, help="station id (default: settings)")
    station.add_argument("--database", default=None, help="SQLAlchemy URL (default: settings)")
    station.add_argument("--preview", action="store_true",
                         help="skip nodes with external effects (nothing stored)")
    station.add_argument("--export-observations", type=Path, default=None,
                         help="write every camera observation to this file (JSON lines) for "
                              "vi replay-observations")
    station.set_defaults(func=cmd_run_station)


def cmd_db_prune(args: argparse.Namespace, settings: Settings) -> int:
    """Delete observations, transitions and inspections past their retention."""
    from app.storage.records import RecordStore

    engine = make_engine(args.database or settings.resolved_database_url)
    upgrade_database(engine)
    store = RecordStore(engine, keep_observations_days=settings.keep_observations_days,
                        keep_results_days=settings.keep_results_days)
    print(json.dumps({"pruned": store.prune(),
                      "keep_observations_days": settings.keep_observations_days,
                      "keep_results_days": settings.keep_results_days}))
    return 0


def add_prune_command(sub: Any) -> None:
    prune = sub.add_parser("db-prune", help=(
        "delete observations older than VI_KEEP_OBSERVATIONS_DAYS and transitions and "
        "inspections older than VI_KEEP_RESULTS_DAYS"))
    prune.add_argument("--database", default=None, help="SQLAlchemy URL (default: settings)")
    prune.set_defaults(func=cmd_db_prune)


# Vision task settings per --block name (the names of the older task blocks, kept for scripts)
BLOCKS: dict[str, dict[str, Any]] = {
    "actions": {"task": "actions", "name": "release",
                "thing": "A worker puts an item into the finished-output area.",
                "done_when": "The item rests in the area and the hand has let go.",
                "not_this": "Touching or moving an item that stays in the area; taking one "
                            "out."},
    "condition": {"task": "yes_no", "name": "condition",
                  "thing": "The lid of the item is closed."},
    "state": {"task": "state", "name": "state", "thing": "the lid",
              "states": ["open", "closed"]},
    "measure": {"task": "count", "name": "quantity", "thing": "items in the tray"}}


class _BenchCalls:
    """Keeps the time and picture count of each model call (no pictures, no answers)."""

    def __init__(self) -> None:
        self.latencies: list[float] = []
        self.frames: list[int] = []

    def record(self, *, images: Any, latency_s: float | None, **_: Any) -> str:
        if latency_s is not None:
            self.latencies.append(latency_s)
        self.frames.append(len(images))
        return ""

    def verdict(self, call_id: str, **_: Any) -> None:
        pass


def bench_graph(block: str, model: str, window_s: float, stride_s: float, frames: int,
                camera: str = "cam0") -> dict[str, Any]:
    """Camera window → Continuous windows (complete) → Vision task."""
    return {"nodes": [
        {"id": "win", "type": "input.window",
         "params": {"camera_id": camera, "seconds": min(30.0, window_s + 1.0),
                    "sample_fps": None}},
        {"id": "windows", "type": "select.continuous_window",
         "params": {"window_s": window_s, "stride_s": stride_s, "frames": frames,
                    "min_frames": min(frames, 2 if block == "actions" else 1),
                    "policy": "complete", "max_queue": 64}},
        {"id": "block", "type": "inference.vision_task",
         "params": {**BLOCKS[block], "model": model}}],
        "edges": [{"source": "win", "source_port": "clip", "target": "windows",
                   "target_port": "clip"},
                  {"source": "windows", "source_port": "evidence", "target": "block",
                   "target_port": "evidence"}]}


def cmd_bench_continuous(args: argparse.Namespace, settings: Settings) -> int:
    """Measure the vision model on continuous windows of a recording on this machine:
    seconds per window, how many windows a second it keeps up with, and the shortest stride
    a live monitor could use. Every window runs in order (nothing dropped)."""
    import statistics
    import time

    from app.runtime.runner import OfflineRunner

    compiled = compile_graph(parse_graph(bench_graph(args.block, args.model, args.window,
                                                     args.stride, args.frames)),
                             default_registry)
    buffer = FrameBuffer("cam0", max_seconds=min(30.0, args.window + 1.0) + 1.0,
                         max_frames=4000)
    calls = _BenchCalls()
    engine = Engine(compiled, Services(frames={"cam0": buffer}, model_calls=calls),
                    ExecutionMode.PREVIEW)
    latencies, frames = calls.latencies, calls.frames
    outcomes: dict[str, int] = {}
    windows: set[str] = set()
    cancel = threading.Event()

    def on_tick(result: TickResult) -> None:
        read = result.outputs.get("block", {}).get("observations")
        for o in read.items if read else ():
            if o.request_id not in windows:  # one outcome per window (actions give several)
                windows.add(o.request_id)
                outcomes[o.validity.value] = outcomes.get(o.validity.value, 0) + 1
        if len(windows) >= args.max_windows:
            cancel.set()

    source = VideoFileSource(args.video, camera_id="cam0", max_side=args.max_side)
    started = time.monotonic()
    stats = OfflineRunner(source, buffer, engine, stride_s=min(0.5, args.stride),
                          on_tick=on_tick, cancel=cancel).run()
    wall = time.monotonic() - started
    lat = sorted(latencies)
    p50 = statistics.median(lat) if lat else None
    p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else None
    report = {"block": args.block, "model": args.model, "window_s": args.window,
              "stride_s": args.stride, "windows": len(windows),
              "frames_per_window": statistics.median(frames) if frames else None,
              "latency_s_p50": round(p50, 3) if p50 else None,
              "latency_s_p95": round(p95, 3) if p95 else None,
              "windows_per_s": round(1 / p50, 3) if p50 else None,
              "shortest_live_stride_s": round(p95, 2) if p95 else None,
              "keeps_up_at_this_stride": bool(p95 is not None and p95 <= args.stride),
              "answers": outcomes, "wall_s": round(wall, 1), "ticks": stats.ticks}
    try:
        import torch  # optional: the ml extra

        if torch.cuda.is_available():
            report["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    except ImportError:
        pass
    print(json.dumps(report, indent=2))
    return 0


def add_bench_command(sub: Any) -> None:
    bench = sub.add_parser("bench-continuous", help=(
        "measure the vision model on continuous windows of a recording: seconds per window "
        "and the shortest stride a live monitor keeps up with"))
    bench.add_argument("--video", type=Path, required=True)
    bench.add_argument("--block", choices=sorted(BLOCKS), default="actions")
    bench.add_argument("--model", default="qwen3-vl-2b")
    bench.add_argument("--window", type=float, default=4.0, help="window seconds")
    bench.add_argument("--stride", type=float, default=2.0, help="seconds between windows")
    bench.add_argument("--frames", type=int, default=6, help="pictures per window (at least)")
    bench.add_argument("--max-windows", type=int, default=30)
    bench.add_argument("--max-side", type=int, default=None, help="downscale frames on decode")
    bench.set_defaults(func=cmd_bench_continuous)
