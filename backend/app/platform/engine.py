"""Runs a compiled graph once per tick.

Each tick runs every node in dependency order. A node whose required input has
no value (upstream failed, skipped, or produced nothing) is skipped, unless the node is
marked ``every_tick`` (then it runs with None for that input). Nodes with
external side effects run only in ``deployed`` mode. Stateful nodes keep their
state between ticks until ``reset_state``.

Not re-entrant across threads: one runner thread drives ``tick``. A lock
guards against misuse.
"""

import dataclasses
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from app.platform.context import ExecutionMode, NodeContext, NodeSkip, Services
from app.platform.graph import CompiledGraph
from app.platform.registry import SideEffect

log = logging.getLogger(__name__)


class NodeStatus(StrEnum):
    OK = "ok"
    SKIPPED = "skipped"
    FAILED = "failed"
    PREVIEW_BLOCKED = "preview_blocked"


@dataclass(frozen=True, slots=True)
class NodeRun:
    status: NodeStatus
    duration_ms: float = 0.0
    message: str = ""


@dataclass(slots=True)
class TickResult:
    tick_ts: float
    runs: dict[str, NodeRun] = field(default_factory=dict)
    outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    duration_ms: float = 0.0

    @property
    def failed(self) -> list[str]:
        return [node_id for node_id, run in self.runs.items() if run.status is NodeStatus.FAILED]


class Engine:
    def __init__(self, graph: CompiledGraph, services: Services,
                 mode: ExecutionMode = ExecutionMode.DEPLOYED) -> None:
        self._graph = graph
        # Preview must not reach outside the run, even from a node not flagged external.
        self.services = (dataclasses.replace(services, events=None)
                         if mode is ExecutionMode.PREVIEW else services)
        self.mode = mode
        self._lock = threading.Lock()
        self._states: dict[str, Any] = {}
        self._last_error: dict[str, str] = {}
        self._init_states()

    @property
    def graph(self) -> CompiledGraph:
        return self._graph

    def _init_states(self) -> None:
        self._states = {node.id: node.spec.state_factory(node.params)
                        for node in self._graph.nodes if node.spec.state_factory is not None}

    def reset_state(self) -> None:
        with self._lock:
            self._init_states()

    def tick(self, tick_ts: float) -> TickResult:
        with self._lock:
            return self._tick(tick_ts)

    def _tick(self, tick_ts: float) -> TickResult:
        started = time.perf_counter()
        result = TickResult(tick_ts)
        for node in self._graph.nodes:
            inputs: dict[str, Any] = {}
            missing: str | None = None
            for port in node.spec.inputs:
                binding = node.inputs.get(port.name)
                value = None
                if binding is not None:
                    value = result.outputs.get(binding.source, {}).get(binding.source_port)
                if value is None and port.required and not node.spec.every_tick:
                    missing = port.name
                    break
                inputs[port.name] = value
            if missing is not None:
                result.runs[node.id] = NodeRun(NodeStatus.SKIPPED,
                                               message=f"no value on input {missing!r}")
                continue
            if node.spec.side_effect is SideEffect.EXTERNAL and self.mode is ExecutionMode.PREVIEW:
                result.runs[node.id] = NodeRun(NodeStatus.PREVIEW_BLOCKED,
                                               message="external effect skipped in preview")
                continue

            ctx = NodeContext(node.id, tick_ts, self.mode, self.services,
                              self._states.get(node.id))
            node_started = time.perf_counter()
            try:
                produced = node.spec.handler(ctx, inputs, node.params)
                if not isinstance(produced, dict):
                    raise TypeError(f"handler returned {type(produced).__name__}, expected dict")
                undeclared = set(produced) - {port.name for port in node.spec.outputs}
                if undeclared:
                    raise RuntimeError(f"handler returned undeclared outputs {sorted(undeclared)}")
            except NodeSkip as skip:
                result.runs[node.id] = NodeRun(NodeStatus.SKIPPED, _elapsed_ms(node_started),
                                               str(skip))
                continue
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                if self._last_error.get(node.id) != message:  # log each new error once
                    log.exception("node %s (%s) failed", node.id, node.spec.type)
                    self._last_error[node.id] = message
                result.runs[node.id] = NodeRun(NodeStatus.FAILED, _elapsed_ms(node_started),
                                               message)
                continue
            self._last_error.pop(node.id, None)
            if node.id in self._states:
                self._states[node.id] = ctx.state  # keeps reassigned immutable state
            result.outputs[node.id] = produced
            result.runs[node.id] = NodeRun(NodeStatus.OK, _elapsed_ms(node_started))
        result.duration_ms = _elapsed_ms(started)
        return result


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0
