"""``vi replay-observations`` (recorded observations through a graph, no camera or model) and
``vi run-station`` (recordings of several cameras on one station timeline)."""

import argparse
import json
import sys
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
