"""What each node of the Live run got and gave, for Live → Workflow. In memory only.

Per tick and node: status, run time, message, a summary of each output and its result rows
(``app.runtime.result_rows``). A node's inputs are read back from the outputs of the nodes
wired into it on the same tick, so nothing is kept twice. The newest picture of each node is
kept as is and encoded only when asked for. Ticks older than ``keep_s`` (or past ``max_ticks``)
are dropped; everything is gone when the run stops.

Model calls behind a result: observations, answers and raw results carry their call id;
an action collects those of its observations, and an event about an action those of the
action (kept in bounded maps here, since stored records never hold call ids).
"""

import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.platform.engine import NodeStatus, TickResult
from app.platform.graph import CompiledGraph
from app.platform.types import PortType
from app.runtime.peek import CARD, Budget, picture_of, summarize
from app.runtime.result_rows import one_per_decision, rows_of

TRACE = Budget(depth=5, items=10, text=1000)
KEEP_S = 120.0
MAX_TICKS = 1200
MAX_LINKS = 4096
MAX_CALLS_PER_RESULT = 16


@dataclass(slots=True)
class _Tick:
    seq: int
    ts: float  # tick time (camera clock)
    at: float  # wall clock
    nodes: dict[str, dict[str, Any]] = field(default_factory=dict)


def _bounded_put(store: "OrderedDict[str, Any]", key: str, value: Any) -> None:
    store[key] = value
    store.move_to_end(key)
    while len(store) > MAX_LINKS:
        store.popitem(last=False)


class NodeTrace:
    def __init__(self, graph: CompiledGraph, *, keep_s: float = KEEP_S,
                 max_ticks: int = MAX_TICKS, clock: Any = time.time) -> None:
        self.graph = graph
        self.keep_s, self._clock = keep_s, clock
        self._nodes = {n.id: n for n in graph.nodes}
        self._lock = threading.Lock()
        self._ticks: deque[_Tick] = deque(maxlen=max_ticks)
        self._latest: dict[str, dict[str, Any]] = {}
        self._pictures: dict[str, np.ndarray] = {}
        self._seq = 0
        self._obs_calls: OrderedDict[str, str] = OrderedDict()
        self._occ_calls: OrderedDict[str, tuple[str, ...]] = OrderedDict()

    # --- writing ----------------------------------------------------------------------------

    def add(self, result: TickResult) -> None:
        """Called on the tick thread after each tick."""
        at = self._clock()
        nodes: dict[str, dict[str, Any]] = {}
        pictures: dict[str, np.ndarray] = {}
        for node_id, ran in result.runs.items():
            produced = result.outputs.get(node_id) or {}
            entry: dict[str, Any] = {"status": ran.status.value, "ms": round(ran.duration_ms, 2),
                                     "message": ran.message}
            if produced:
                entry["outputs"] = {p: summarize(v, TRACE) for p, v in produced.items()}
                entry["card"] = {p: summarize(v, CARD) for p, v in produced.items()}
                rows = one_per_decision([r for v in produced.values() for r in rows_of(v)])
                if rows:
                    entry["rows"] = rows
                picture = next((p for v in produced.values()
                                if (p := picture_of(v)) is not None), None)
                if picture is not None:
                    pictures[node_id] = picture
            nodes[node_id] = entry
        with self._lock:
            self._seq += 1
            for entry in nodes.values():
                for row in entry.get("rows", ()):
                    self._link(row)
            self._ticks.append(_Tick(self._seq, result.tick_ts, at, nodes))
            while self._ticks and at - self._ticks[0].at > self.keep_s:
                self._ticks.popleft()
            self._pictures.update(pictures)
            for node_id, entry in nodes.items():
                if entry["status"] == NodeStatus.SKIPPED.value and node_id in self._latest:
                    continue  # a node that skipped keeps showing what it last did
                self._latest[node_id] = {
                    "status": entry["status"], "ms": entry["ms"], "message": entry["message"],
                    "summary": entry.get("card", {}), "seq": self._seq,
                    "picture": node_id in self._pictures}

    def _link(self, row: dict[str, Any]) -> None:
        """Fill in the calls behind actions and events about them (under the lock)."""
        if row.get("observation_id") and row["call_ids"]:
            _bounded_put(self._obs_calls, row["observation_id"], row["call_ids"][0])
        if row["kind"] == "action":
            calls = [self._obs_calls[o] for o in row.pop("observations", "").split(",")
                     if o in self._obs_calls]
            known = self._occ_calls.get(row["occurrence_id"], ())
            merged = tuple(dict.fromkeys([*known, *calls]))[-MAX_CALLS_PER_RESULT:]
            _bounded_put(self._occ_calls, row["occurrence_id"], merged)
            row["call_ids"] = list(merged)
        elif row.get("occurrence_id") and not row["call_ids"]:
            row["call_ids"] = list(self._occ_calls.get(row["occurrence_id"], ()))

    # --- reading ----------------------------------------------------------------------------

    def nodes(self) -> dict[str, Any]:
        """Newest state of every node, shaped like the editor run (lights and peeks)."""
        with self._lock:
            return {"seq": self._seq, "nodes": {k: dict(v) for k, v in self._latest.items()}}

    def history(self, node_id: str, *, after: int = 0, limit: int = 60,
                include_skipped: bool = False) -> dict[str, Any] | None:
        """The node's ticks newest first: status, inputs (outputs of the nodes wired into it
        on that tick), outputs and result rows."""
        node = self._nodes.get(node_id)
        if node is None:
            return None
        out: list[dict[str, Any]] = []
        with self._lock:
            for tick in reversed(self._ticks):
                if tick.seq <= after or len(out) >= limit:
                    break
                entry = tick.nodes.get(node_id)
                if entry is None or (entry["status"] == NodeStatus.SKIPPED.value
                                     and not include_skipped):
                    continue
                out.append({"seq": tick.seq, "ts": round(tick.ts, 3), "at": tick.at,
                            "status": entry["status"], "ms": entry["ms"],
                            "message": entry["message"], "inputs": self._inputs(node, tick),
                            "outputs": entry.get("outputs", {}),
                            "rows": entry.get("rows", [])})
            seq = self._seq
        return {"node_id": node_id, "type": node.spec.type,
                "asynchronous": node.spec.asynchronous is not None, "seq": seq, "ticks": out}

    def _inputs(self, node: Any, tick: _Tick) -> dict[str, Any]:
        if node.spec.all_events:  # the event manager gets every event of the tick
            events = {}
            for other in self.graph.nodes:
                summary = tick.nodes.get(other.id, {}).get("outputs", {})
                for port in other.spec.outputs:
                    if port.type is PortType.EVENTS and summary.get(port.name):
                        events[f"events ← {other.id}.{port.name}"] = summary[port.name]
            return events
        inputs = {}
        for port, binding in node.inputs.items():
            summary = tick.nodes.get(binding.source, {}).get("outputs", {})
            if binding.source_port in summary:
                inputs[f"{port} ← {binding.source}.{binding.source_port}"] = \
                    summary[binding.source_port]
        return inputs

    def results(self, node_ids: list[str], *, limit: int = 200) -> list[dict[str, Any]]:
        """Result rows of these nodes, newest first, each with its node and tick."""
        wanted = set(node_ids)
        out: list[dict[str, Any]] = []
        with self._lock:
            for tick in reversed(self._ticks):
                for node_id, entry in tick.nodes.items():
                    if node_id not in wanted:
                        continue
                    for row in reversed(entry.get("rows", ())):
                        out.append({**row, "node_id": node_id, "seq": tick.seq, "at": tick.at})
                if len(out) >= limit:
                    break
        return out[:limit]

    def picture(self, node_id: str) -> np.ndarray | None:
        with self._lock:
            return self._pictures.get(node_id)
