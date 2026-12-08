"""Command line: ``vi nodes | models | validate | run | deploy | rollback | history | assist``."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import app.nodes  # noqa: F401 - registers built-in nodes
from app.cli_ask import add_ask_commands
from app.cli_assist import add_assist_commands
from app.cli_control import add_control_commands
from app.cli_detect import add_detect_commands
from app.cli_examples import add_example_commands
from app.cli_learning import add_learning_commands
from app.cli_replay import add_replay_commands
from app.core.settings import Settings, get_settings
from app.learning.prototypes import PrototypeError, check_prototypes
from app.models.catalog import default_catalog
from app.platform.context import ExecutionMode, Services
from app.platform.deployments import DeploymentNotFound, DeploymentStore
from app.platform.engine import Engine, TickResult
from app.platform.graph import (
    GraphError,
    GraphIssue,
    GraphSpec,
    Severity,
    compile_graph,
    parse_graph,
)
from app.platform.registry import default_registry
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.replay import ReplayError
from app.runtime.runner import OfflineRunner
from app.runtime.sources import SourceError, VideoFileSource
from app.storage.alerts import AlertStore
from app.storage.db import downgrade_database, make_engine, upgrade_database
from app.storage.events import EventStore


def _load_graph(path: Path) -> GraphSpec:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:  # JSON and Unicode errors are ValueErrors
        raise GraphError([GraphIssue(Severity.ERROR, f"cannot read {path}: {exc}")]) from exc
    return parse_graph(raw)


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, default=str))


def cmd_nodes(args: argparse.Namespace, settings: Settings) -> int:
    _print(default_registry.catalog())
    return 0


def cmd_models(args: argparse.Namespace, settings: Settings) -> int:
    print(f"{'function':12} {'model':18} {'installed':9} {'extra':6} licence | source")
    for entry in default_catalog.entries():
        installed = "yes" if entry.installed() else "no"
        print(f"{entry.function:12} {entry.id:18} {installed:9} {entry.extra or '-':6} "
              f"{entry.licence} | {entry.source}")
    return 0


def cmd_validate(args: argparse.Namespace, settings: Settings) -> int:
    compiled = compile_graph(_load_graph(args.graph), default_registry)
    _print({"valid": True, "hash": compiled.hash,
            "warnings": [w.to_dict() for w in compiled.warnings]})
    return 0


def cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    """Replay a video through a graph on the source clock; write events to the database."""
    graph = _load_graph(args.graph)
    compiled = compile_graph(graph, default_registry)
    check_prototypes(graph, default_registry, settings.data_dir / "prototypes")
    engine = make_engine(args.database or settings.resolved_database_url)
    upgrade_database(engine)
    store = EventStore(engine)
    buffer = FrameBuffer(args.camera, max_seconds=args.buffer_seconds,
                         max_frames=args.buffer_frames)
    mode = ExecutionMode.PREVIEW if args.preview else ExecutionMode.DEPLOYED
    services = Services(station_id=settings.station_id, frames={args.camera: buffer},
                        events=store, alerts=AlertStore(engine),
                        prototypes_dir=settings.data_dir / "prototypes",
                        examples_dir=settings.data_dir / "examples")
    runner_engine = Engine(compiled, services, mode)

    def on_tick(result: TickResult) -> None:
        for node_id, outputs in result.outputs.items():
            for event in outputs.get("events") or []:
                print(json.dumps({"node": node_id, "category": event.category.value,
                                  "ts": round(event.ts, 3), "score": event.score}))
        for node_id in result.failed:
            print(json.dumps({"node": node_id, "tick_ts": round(result.tick_ts, 3),
                              "error": result.runs[node_id].message}), file=sys.stderr)

    source = VideoFileSource(args.video, camera_id=args.camera, max_side=args.max_side)
    stats = OfflineRunner(source, buffer, runner_engine, stride_s=args.stride,
                          on_tick=on_tick).run()
    print(json.dumps({"summary": stats.summary()}), file=sys.stderr)
    return 1 if stats.ticks_with_failures else 0


def _deployments(settings: Settings, station: str | None = None) -> DeploymentStore:
    """This machine's own deployments, or with ``station`` the cloud registry's for it."""
    if station:
        from app.control.stations import StationDeployments

        return StationDeployments(settings.data_dir / "stations", default_registry).store(station)
    return DeploymentStore(settings.deployments_dir, default_registry,
                           station_id=settings.station_id)


def cmd_deploy(args: argparse.Namespace, settings: Settings) -> int:
    deployment, created = _deployments(settings, args.station).deploy(_load_graph(args.graph),
                                                                      note=args.note)
    _print({**deployment.summary(), "created": created})
    return 0


def cmd_rollback(args: argparse.Namespace, settings: Settings) -> int:
    _print(_deployments(settings, args.station).rollback(args.revision).summary())
    return 0


def cmd_history(args: argparse.Namespace, settings: Settings) -> int:
    _print(_deployments(settings, args.station).history())
    return 0


def cmd_db_downgrade(args: argparse.Namespace, settings: Settings) -> int:
    if not args.yes:
        print(json.dumps({"error": "stop the server and every vi run first (they would fail "
                                   "on the old table), then repeat with --yes"}), file=sys.stderr)
        return 2
    downgrade_database(make_engine(args.database or settings.resolved_database_url),
                       args.revision)
    _print({"database": "downgraded", "revision": args.revision})
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vi", description="Visual intelligence platform")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("nodes", help="print the node catalogue").set_defaults(func=cmd_nodes)
    sub.add_parser("models", help="list the models per function block, with licences"
                   ).set_defaults(func=cmd_models)

    validate = sub.add_parser("validate", help="check a graph JSON file")
    validate.add_argument("graph", type=Path)
    validate.set_defaults(func=cmd_validate)

    run = sub.add_parser("run", help="replay a video file through a graph")
    run.add_argument("graph", type=Path)
    run.add_argument("--video", type=Path, required=True)
    run.add_argument("--camera", default="cam0")
    run.add_argument("--stride", type=float, default=0.5, help="seconds between ticks")
    run.add_argument("--max-side", type=int, default=None, help="downscale frames on decode")
    run.add_argument("--buffer-seconds", type=float, default=4.0)
    run.add_argument("--buffer-frames", type=int, default=240)
    run.add_argument("--database", default=None, help="SQLAlchemy URL (default: settings)")
    run.add_argument("--preview", action="store_true", help="skip nodes with external effects")
    run.set_defaults(func=cmd_run)

    deploy = sub.add_parser("deploy", help="activate a graph as a new revision")
    deploy.add_argument("graph", type=Path)
    deploy.add_argument("--note", default="")
    station_help = "cloud: a station's deployments (its edge PC pulls them), not this machine's"
    deploy.add_argument("--station", default=None, help=station_help)
    deploy.set_defaults(func=cmd_deploy)

    rollback = sub.add_parser("rollback", help="redeploy an earlier revision")
    rollback.add_argument("--revision", type=int, default=None)
    rollback.add_argument("--station", default=None, help=station_help)
    rollback.set_defaults(func=cmd_rollback)

    history = sub.add_parser("history", help="list revisions")
    history.add_argument("--station", default=None, help=station_help)
    history.set_defaults(func=cmd_history)

    downgrade = sub.add_parser(
        "db-downgrade", help="undo schema migrations before going back to an older release; "
                             "an older release does not start on a newer schema")
    downgrade.add_argument("revision", help='e.g. "0001"')
    downgrade.add_argument("--database", default=None, help="SQLAlchemy URL (default: settings)")
    downgrade.add_argument("--yes", action="store_true",
                           help="confirm the server and every vi run are stopped")
    downgrade.set_defaults(func=cmd_db_downgrade)
    add_learning_commands(sub)
    add_detect_commands(sub)
    add_ask_commands(sub)
    add_example_commands(sub)
    add_assist_commands(sub)
    add_control_commands(sub)
    add_replay_commands(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        code: int = args.func(args, get_settings())
        return code
    except GraphError as exc:
        print(json.dumps({"error": "invalid graph", "detail": str(exc),
                          "issues": [i.to_dict() for i in exc.issues]}), file=sys.stderr)
    except (SourceError, DeploymentNotFound, PrototypeError, ReplayError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
