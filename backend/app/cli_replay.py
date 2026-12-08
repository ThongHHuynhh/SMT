"""``vi replay-observations``: run recorded observations through a graph, no camera or model."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from app.core.settings import Settings
from app.platform.context import Services
from app.platform.engine import TickResult
from app.platform.graph import GraphError, GraphIssue, Severity, compile_graph, parse_graph
from app.platform.observations import StateBatch
from app.platform.registry import default_registry
from app.platform.types import Event
from app.runtime.replay import ReplayError, load_observations, replay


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
