"""Runs a compiled graph once per tick.

Each tick runs every node in dependency order. A node whose required input has
no value (upstream failed, skipped, or produced nothing) is skipped, unless the node is
marked ``every_tick`` (then it runs with None for that input). Nodes with
external side effects run only in ``deployed`` mode. Stateful nodes keep their
state between ticks until ``reset_state``.

Async nodes (``NodeSpec.asynchronous``) hand their inputs to a background worker and
return at once; the same or a later tick emits what the job returned, in submission
order (see ``app.platform.async_jobs``). They run on every tick, also without new
input, to emit finished jobs. With ``async_inline`` (the default: file runs, teaching,
tests) the job runs inside the tick with no timeout, so results are repeatable; the live
runner turns it off.

A node marked ``all_events`` (the event manager) runs last and gets every event any
node emitted this tick on its ``events`` input, each event id once, oldest first.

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

from app.platform.async_jobs import AsyncJobs, Job
from app.platform.context import ExecutionMode, NodeContext, NodeSkip, Services
from app.platform.graph import CompiledGraph, CompiledNode
from app.platform.priority import background_work
from app.platform.registry import (
    AsyncPolicy,
    SideEffect,
    check_async_output,
    merge_async_outputs,
)
from app.platform.types import Event, PortType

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
                 mode: ExecutionMode = ExecutionMode.DEPLOYED, *,
                 async_inline: bool = True) -> None:
        self._graph = graph
        self.async_inline = async_inline
        self._nodes = {node.id: node for node in graph.nodes}
        self._async = AsyncJobs(self._run_job, inline=async_inline)
        # Preview must not reach outside the run, even from a node not flagged external.
        self.services = (dataclasses.replace(services, events=None, alerts=None, evidence=None,
                                             records=None)
                         if mode is ExecutionMode.PREVIEW else services)
        if self.services.graph_hash is None:  # provenance of what nodes produce
            self.services = dataclasses.replace(self.services, graph_hash=graph.hash)
        if self.services.async_load is None:
            self.services = dataclasses.replace(self.services, async_load=self._async.pending)
        if not self.services.node_packs:
            packs = {n.id: str(n.ui["pack"]) for n in graph.spec.nodes
                     if isinstance(n.ui.get("pack"), str)}
            if packs:
                self.services = dataclasses.replace(self.services, node_packs=packs)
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
            self._async.reset()

    def close(self) -> None:
        """Stop async work: waiting jobs are dropped, a running job finishes unseen, and
        later ticks emit nothing from async nodes. Returns at once, also while a tick is
        stuck (it never waits for the tick lock). A tick already past its last check may
        still finish. Idempotent."""
        self._async.close()

    @property
    def closed(self) -> bool:
        return self._async.closed

    def pending_jobs(self) -> int:
        return self._async.pending()

    def async_stats(self) -> dict[str, dict[str, Any]]:
        """Queue length, oldest age, counts and run / wait times per async node."""
        return self._async.stats()

    def tick(self, tick_ts: float) -> TickResult:
        with self._lock:
            return self._tick(tick_ts)

    def views(self) -> dict[str, Any]:
        """What nodes with a live view show now, by node id; a view that fails is left out
        (and logged once per new error)."""
        out: dict[str, Any] = {}
        with self._lock:
            for node in self._graph.nodes:
                if node.spec.view is None or node.id not in self._states:
                    continue
                try:
                    out[node.id] = node.spec.view(self._states[node.id], node.params)
                except Exception as exc:
                    message = f"view: {type(exc).__name__}: {exc}"
                    if self._last_error.get(f"view:{node.id}") != message:
                        log.exception("view of node %s failed", node.id)
                        self._last_error[f"view:{node.id}"] = message
        return out

    def _tick(self, tick_ts: float) -> TickResult:
        started = time.perf_counter()
        result = TickResult(tick_ts)
        for node in self._graph.nodes:
            inputs: dict[str, Any] = {}
            missing: str | None = None
            if node.spec.all_events:
                inputs["events"] = self._tick_events(result)
            for port in node.spec.inputs if not node.spec.all_events else ():
                binding = node.inputs.get(port.name)
                value = None
                if binding is not None:
                    value = result.outputs.get(binding.source, {}).get(binding.source_port)
                if value is None and port.required and not node.spec.every_tick:
                    missing = port.name
                    break
                inputs[port.name] = value
            if missing is not None and node.spec.asynchronous is None:
                result.runs[node.id] = NodeRun(NodeStatus.SKIPPED,
                                               message=f"no value on input {missing!r}")
                continue
            if node.spec.side_effect is SideEffect.EXTERNAL and self.mode is ExecutionMode.PREVIEW:
                result.runs[node.id] = NodeRun(NodeStatus.PREVIEW_BLOCKED,
                                               message="external effect skipped in preview")
                continue
            if node.spec.asynchronous is not None:
                self._async_step(node, node.spec.asynchronous,
                                 None if missing is not None else inputs, missing, tick_ts,
                                 result)
                continue

            ctx = NodeContext(node.id, tick_ts, self.mode, self.services,
                              self._states.get(node.id))
            node_started = time.perf_counter()
            try:
                with background_work(self.mode is ExecutionMode.PREVIEW):  # Live goes first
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
            result.outputs[node.id] = stamp_events(node, produced)
            result.runs[node.id] = NodeRun(NodeStatus.OK, _elapsed_ms(node_started))
        result.duration_ms = _elapsed_ms(started)
        return result

    def _tick_events(self, result: TickResult) -> list[Event]:
        """Every event emitted so far this tick, once per event id, oldest first."""
        seen: set[str] = set()
        out: list[Event] = []
        for node in self._graph.nodes:
            produced = result.outputs.get(node.id)
            if not produced:
                continue
            for port in node.spec.outputs:
                if port.type is not PortType.EVENTS:
                    continue
                for event in produced.get(port.name) or ():
                    if isinstance(event, Event) and event.event_id not in seen:
                        seen.add(event.event_id)
                        out.append(event)
        return sorted(out, key=lambda e: e.ts)

    # --- async nodes ---------------------------------------------------------------------

    def _run_job(self, job: Job) -> dict[str, Any]:
        """Runs on the worker thread (or inline): the handler plus output checks only."""
        node = self._nodes[job.node_id]
        assert job.inputs is not None
        with background_work(self.mode is ExecutionMode.PREVIEW):  # Live goes first at models
            produced = node.spec.handler(job.ctx, job.inputs, node.params)
        _check_async_outputs(node, produced)
        return produced

    def _async_step(self, node: CompiledNode, policy: AsyncPolicy,
                    inputs: dict[str, Any] | None, missing: str | None, tick_ts: float,
                    result: TickResult) -> None:
        node_started = time.perf_counter()
        ctx = NodeContext(node.id, tick_ts, self.mode, self.services)
        report_problems: list[tuple[str, Exception | None]] = []

        def report(job: Job, reason: str) -> dict[str, Any] | None:
            if policy.on_failure is None or job.inputs is None:
                return None
            try:
                outputs = policy.on_failure(job.ctx, job.inputs, node.params, reason)
                _check_async_outputs(node, outputs)
                return outputs
            except Exception as exc:  # a broken report must not hide the original problem
                report_problems.append((f"on_failure: {type(exc).__name__}: {exc}", exc))
                return None

        step = self._async.step(node.id, policy, async_timeout(node), ctx, inputs, report)
        step.problems.extend(report_problems)
        if step.closed or self._async.closed:  # close() came first: emit nothing
            result.runs[node.id] = NodeRun(NodeStatus.SKIPPED, _elapsed_ms(node_started),
                                           "the engine is stopping")
            return
        merged = {port.name: merge_async_outputs(
                      port.type, [out[port.name] for out in step.outputs
                                  if out.get(port.name) is not None])
                  for port in node.spec.outputs
                  if any(out.get(port.name) is not None for out in step.outputs)}
        if merged:  # a port no job filled stays absent, so nodes needing it skip
            result.outputs[node.id] = stamp_events(node, merged)
        for message, error in step.problems:
            if self._last_error.get(node.id) != message:  # log each new problem once
                log.error("node %s (%s): %s", node.id, node.spec.type, message, exc_info=error)
                self._last_error[node.id] = message
        if step.succeeded and not step.problems:
            self._last_error.pop(node.id, None)
        waiting = f"{step.pending} pending" if step.pending else ""
        if step.problems:
            status, message = NodeStatus.FAILED, "; ".join(m for m, _ in step.problems)
        elif step.succeeded:
            status, message = NodeStatus.OK, waiting
        elif step.skips:  # a job skipped and none succeeded, even if a new one went out
            status = NodeStatus.SKIPPED
            message = "; ".join([*step.skips, *([waiting] if waiting else [])])
        elif step.submitted:
            status, message = NodeStatus.OK, waiting
        else:
            status = NodeStatus.SKIPPED
            message = waiting or f"no value on input {missing!r}"
        result.runs[node.id] = NodeRun(status, _elapsed_ms(node_started), message)


def stamp_events(node: CompiledNode, produced: dict[str, Any]) -> dict[str, Any]:
    """Name the node on the events it emits first; events it passes on keep their node."""
    out = produced
    for port in node.spec.outputs:
        events = produced.get(port.name)
        if port.type is not PortType.EVENTS or not events:
            continue
        if any(isinstance(e, Event) and e.node_id is None for e in events):
            if out is produced:
                out = dict(produced)
            out[port.name] = [dataclasses.replace(e, node_id=node.id)
                              if isinstance(e, Event) and e.node_id is None else e
                              for e in events]
    return out


def async_timeout(node: CompiledNode) -> float:
    """A node's ``timeout_s`` param, else its policy's. Checked when the graph compiles."""
    policy = node.spec.asynchronous
    assert policy is not None
    value = getattr(node.params, "timeout_s", policy.timeout_s)
    return float(value)


def _check_async_outputs(node: CompiledNode, produced: Any) -> None:
    if not isinstance(produced, dict):
        raise TypeError(f"handler returned {type(produced).__name__}, expected dict")
    undeclared = set(produced) - {port.name for port in node.spec.outputs}
    if undeclared:
        raise RuntimeError(f"handler returned undeclared outputs {sorted(undeclared)}")
    for name, value in produced.items():
        if value is not None:
            port = node.spec.output(name)
            assert port is not None  # undeclared outputs refused above
            try:
                check_async_output(port.type, value)
            except TypeError as exc:
                raise TypeError(f"async output {name!r}: {exc}") from None


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0
