"""Graph JSON model, validation and compilation into a run order.

``parse_graph`` is the only way raw JSON becomes a ``GraphSpec``; it is where
older schema versions will be upgraded. ``compile_graph`` checks the graph
against a registry and returns nodes in dependency order, or raises
``GraphError`` listing every problem at once.
"""

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.platform.observations import ValueType
from app.platform.registry import NodeSpec, Registry, valid_timeout
from app.platform.types import ports_compatible

GRAPH_SCHEMA_VERSION: Final = 1


class NodePosition(BaseModel):
    x: float
    y: float


class GraphNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z0-9_\-]{1,64}$")
    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    position: NodePosition | None = None
    ui: dict[str, Any] = Field(default_factory=dict, description="Editor-only data, not run.")


class GraphEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    source_port: str
    target: str
    target_port: str


class GraphSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    name: str = ""
    nodes: list[GraphNode]
    edges: list[GraphEdge] = Field(default_factory=list)
    ui: dict[str, Any] = Field(default_factory=dict, description="Editor-only data, not run.")


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True, slots=True)
class GraphIssue:
    severity: Severity
    message: str
    node_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"severity": self.severity.value, "message": self.message, "node_id": self.node_id}


class GraphError(ValueError):
    """Every issue found, warnings included, so an editor can show all of them."""

    def __init__(self, issues: list[GraphIssue]) -> None:
        self.issues = issues
        errors = [i for i in issues if i.severity is Severity.ERROR] or issues
        super().__init__("; ".join(
            f"{issue.node_id}: {issue.message}" if issue.node_id else issue.message
            for issue in errors))


@dataclass(frozen=True, slots=True)
class Binding:
    source: str
    source_port: str


@dataclass(frozen=True, slots=True)
class CompiledNode:
    id: str
    spec: NodeSpec
    params: BaseModel
    inputs: dict[str, Binding]


@dataclass(frozen=True, slots=True)
class CompiledGraph:
    spec: GraphSpec
    nodes: tuple[CompiledNode, ...]  # dependency order
    warnings: tuple[GraphIssue, ...]

    @property
    def hash(self) -> str:
        return graph_hash(self)


def parse_graph(raw: Any) -> GraphSpec:
    """Raw JSON (already decoded) to a GraphSpec. Raises ``GraphError`` on bad input."""
    if isinstance(raw, dict) and raw.get("schema_version", GRAPH_SCHEMA_VERSION) != 1:
        raise GraphError([GraphIssue(
            Severity.ERROR, f"unsupported graph schema_version {raw.get('schema_version')!r}")])
    try:
        return GraphSpec.model_validate(raw)
    except ValidationError as exc:
        raise GraphError([GraphIssue(Severity.ERROR, _pydantic_message(err))
                          for err in exc.errors()]) from exc


def graph_hash(graph: CompiledGraph) -> str:
    """SHA-256 of what the graph does.

    Built from validated params (defaults filled in, unknown keys dropped), with
    nodes and edges sorted. Name, positions and ``ui`` are not part of it.
    """
    payload = {
        "schema_version": graph.spec.schema_version,
        "nodes": [{"id": n.id, "type": n.spec.type, "params": n.params.model_dump(mode="json")}
                  for n in sorted(graph.nodes, key=lambda n: n.id)],
        "edges": sorted([e.source, e.source_port, e.target, e.target_port]
                        for e in graph.spec.edges),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def validate_graph(graph: GraphSpec, registry: Registry) -> list[GraphIssue]:
    try:
        compiled = compile_graph(graph, registry)
    except GraphError as exc:
        return exc.issues
    return list(compiled.warnings)


def compile_graph(graph: GraphSpec, registry: Registry) -> CompiledGraph:
    issues: list[GraphIssue] = []

    def error(message: str, node_id: str | None = None) -> None:
        issues.append(GraphIssue(Severity.ERROR, message, node_id))

    def warning(message: str, node_id: str) -> None:
        issues.append(GraphIssue(Severity.WARNING, message, node_id))

    if not graph.nodes:
        error("graph has no nodes")

    specs: dict[str, NodeSpec] = {}
    params: dict[str, BaseModel] = {}
    seen: set[str] = set()
    for gnode in graph.nodes:
        if gnode.id in seen:
            error("duplicate node id", gnode.id)
            continue
        seen.add(gnode.id)
        spec = registry.get(gnode.type)
        if spec is None:
            error(f"unknown node type {gnode.type!r}", gnode.id)
            continue
        specs[gnode.id] = spec
        if spec.deprecated:
            warning(f"node type {spec.type!r} is deprecated", gnode.id)
        if spec.all_events and any(specs[other].all_events for other in specs
                                   if other != gnode.id):
            error(f"only one {spec.title!r} node per graph: it already gets every event",
                  gnode.id)
        known = set(spec.params.model_fields)
        unknown = sorted(set(gnode.params) - known)
        if unknown:
            warning(f"unknown params ignored: {', '.join(unknown)}", gnode.id)
        try:
            params[gnode.id] = spec.params.model_validate(
                {key: value for key, value in gnode.params.items() if key in known})
        except ValidationError as exc:
            for err in exc.errors():
                error(f"param {_pydantic_message(err)}", gnode.id)
        else:
            if spec.asynchronous is not None:
                timeout = getattr(params[gnode.id], "timeout_s", spec.asynchronous.timeout_s)
                if not valid_timeout(timeout):
                    error(f"param timeout_s must be a finite number above 0, got {timeout!r}",
                          gnode.id)

    bindings: dict[str, dict[str, Binding]] = {node_id: {} for node_id in specs}
    bad_target_edges: set[str] = set()
    for edge in graph.edges:
        label = f"{edge.source}.{edge.source_port} -> {edge.target}.{edge.target_port}"
        missing = [n for n in (edge.source, edge.target) if n not in specs and n not in seen]
        if missing:
            error(f"edge {label}: unknown node {', '.join(repr(n) for n in missing)}")
            continue
        source_spec, target_spec = specs.get(edge.source), specs.get(edge.target)
        if source_spec is None or target_spec is None:
            continue  # that node already has an error of its own
        out_port = source_spec.output(edge.source_port)
        in_port = target_spec.input(edge.target_port)
        if out_port is None:
            error(f"edge {label}: no output port {edge.source_port!r}", edge.source)
            bad_target_edges.add(edge.target)
            continue
        if in_port is None:
            error(f"edge {label}: no input port {edge.target_port!r}", edge.target)
            bad_target_edges.add(edge.target)
            continue
        if not ports_compatible(out_port.type, in_port.type):
            error(f"edge {label}: {out_port.type.value} cannot feed {in_port.type.value}",
                  edge.target)
            bad_target_edges.add(edge.target)
            continue
        if target_spec.all_events:
            error(f"edge {label}: {target_spec.title!r} gets every event of the graph by "
                  "itself; remove the wire", edge.target)
            bad_target_edges.add(edge.target)
            continue
        problem = _contract_problem(source_spec, params.get(edge.source), target_spec,
                                    in_port.accepts)
        if problem:
            error(f"edge {label}: {problem}", edge.target)
            bad_target_edges.add(edge.target)
            continue
        if edge.target_port in bindings[edge.target]:
            error(f"input {edge.target_port!r} is wired more than once", edge.target)
            continue
        bindings[edge.target][edge.target_port] = Binding(edge.source, edge.source_port)

    for node_id, spec in specs.items():
        if node_id in bad_target_edges:
            continue  # its broken edge is already reported
        for port in spec.inputs:
            if spec.all_events:
                break  # fed by the engine, never by a wire
            if port.required and port.name not in bindings[node_id]:
                error(f"required input {port.name!r} is not connected", node_id)
        # A setting that needs an optional input wired (e.g. a picture that follows a track).
        wiring_problem = getattr(params.get(node_id), "wiring_problem", None)
        if callable(wiring_problem):
            problem = wiring_problem(set(bindings[node_id]))
            if problem:
                error(problem, node_id)

    order, stuck = _topological_order(list(specs), bindings)
    # Every-event nodes run last, after every node that can emit an event this tick.
    order = ([n for n in order if not specs[n].all_events]
             + [n for n in order if specs[n].all_events])
    for node_id in stuck:
        error("part of a cycle", node_id)

    if any(i.severity is Severity.ERROR for i in issues):
        raise GraphError(issues)

    nodes = tuple(CompiledNode(node_id, specs[node_id], params[node_id], bindings[node_id])
                  for node_id in order)
    return CompiledGraph(graph, nodes, tuple(issues))


KIND_NAMES = {ValueType.BOOL: "Yes / No", ValueType.CHOICE: "State",
              ValueType.NUMBER: "Count", ValueType.ACTION: "Actions"}


def _contract_problem(source: NodeSpec, source_params: BaseModel | None, target: NodeSpec,
                      accepts: frozenset[ValueType]) -> str | None:
    """Why the source's answers cannot be used by the target's input, or None. Checked only
    when both sides say what they give and take (a Vision task into Track actions)."""
    gives = getattr(source_params, "observation_types", None)
    if not accepts or not callable(gives):
        return None
    kinds = gives()
    if not kinds or kinds & accepts:
        return None
    given = " / ".join(sorted(KIND_NAMES[k] for k in kinds)) if len(kinds) > 1 else \
        KIND_NAMES[next(iter(kinds))]
    wanted = ", ".join(sorted(KIND_NAMES[k] for k in accepts))
    return (f"{source.title!r} gives {given} answers; {target.title!r} uses only {wanted}: "
            "change the Type or wire another node")


def _topological_order(node_ids: list[str], bindings: dict[str, dict[str, Binding]]
                       ) -> tuple[list[str], list[str]]:
    """Kahn's algorithm, stable on the graph's node order.

    Returns (order, stuck). ``stuck`` lists nodes on or behind a cycle.
    """
    upstream = {node_id: {b.source for b in bindings[node_id].values()} for node_id in node_ids}
    order: list[str] = []
    done: set[str] = set()
    while len(order) < len(node_ids):
        ready = [n for n in node_ids if n not in done and upstream[n] <= done]
        if not ready:
            return order, [n for n in node_ids if n not in done]
        order.extend(ready)
        done.update(ready)
    return order, []


def _pydantic_message(err: Any) -> str:
    location = ".".join(str(part) for part in err.get("loc", ()))
    return f"{location}: {err.get('msg')}" if location else str(err.get("msg"))
