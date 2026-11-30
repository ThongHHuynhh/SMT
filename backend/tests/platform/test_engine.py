from dataclasses import dataclass

import pytest

from app.platform.context import ExecutionMode, NodeSkip, Services
from app.platform.engine import Engine, NodeStatus
from app.platform.graph import compile_graph, parse_graph
from app.platform.registry import Port, Registry, SideEffect, Stage
from app.platform.types import PortType


@dataclass
class Counter:
    count: int = 0


@pytest.fixture
def registry() -> Registry:
    reg = Registry()
    sig = PortType.SIGNAL

    @reg.node("value", stage=Stage.INPUT, title="Value", outputs=(Port("out", sig),))
    def value(ctx, inputs, params):
        return {"out": ctx.tick_ts}

    @reg.node("boom", stage=Stage.LOGIC, title="Boom",
              inputs=(Port("in", sig),), outputs=(Port("out", sig),))
    def boom(ctx, inputs, params):
        raise ValueError("bad input")

    @reg.node("skip", stage=Stage.LOGIC, title="Skip",
              inputs=(Port("in", sig),), outputs=(Port("out", sig),))
    def skip(ctx, inputs, params):
        raise NodeSkip("not enough frames")

    @reg.node("double", stage=Stage.LOGIC, title="Double",
              inputs=(Port("in", sig),), outputs=(Port("out", sig),))
    def double(ctx, inputs, params):
        return {"out": inputs["in"] * 2}

    @reg.node("silent", stage=Stage.LOGIC, title="Silent",
              inputs=(Port("in", sig),), outputs=(Port("out", sig),))
    def silent(ctx, inputs, params):
        return {}

    @reg.node("count", stage=Stage.LOGIC, title="Count", state=lambda params: Counter(),
              inputs=(Port("in", sig),), outputs=(Port("out", sig),))
    def count(ctx, inputs, params):
        ctx.state.count += 1
        return {"out": ctx.state.count}

    @reg.node("send", stage=Stage.RESULT, title="Send", side_effect=SideEffect.EXTERNAL,
              inputs=(Port("in", sig),))
    def send(ctx, inputs, params):
        return {}

    @reg.node("total", stage=Stage.LOGIC, title="Total", state=lambda params: 0,
              inputs=(Port("in", sig),), outputs=(Port("out", sig),))
    def total(ctx, inputs, params):
        ctx.state = ctx.state + 1
        return {"out": ctx.state}

    @reg.node("listy", stage=Stage.LOGIC, title="Listy",
              inputs=(Port("in", sig),), outputs=(Port("out", sig),))
    def listy(ctx, inputs, params):
        return ["out"]

    @reg.node("peek", stage=Stage.LOGIC, title="Peek",
              inputs=(Port("in", sig),), outputs=(Port("out", sig),))
    def peek(ctx, inputs, params):
        return {"out": ctx.services.events is None}

    @reg.node("liar", stage=Stage.LOGIC, title="Liar",
              inputs=(Port("in", sig),), outputs=(Port("out", sig),))
    def liar(ctx, inputs, params):
        return {"other": 1}

    return reg


def engine(registry, chain_edges, nodes, mode=ExecutionMode.DEPLOYED) -> Engine:
    spec = parse_graph({
        "nodes": [{"id": i, "type": t} for i, t in nodes],
        "edges": [{"source": s, "source_port": "out", "target": t, "target_port": "in"}
                  for s, t in chain_edges],
    })
    return Engine(compile_graph(spec, registry), Services(), mode)


def statuses(result) -> dict[str, str]:
    return {node_id: run.status.value for node_id, run in result.runs.items()}


def test_values_flow_downstream(registry):
    eng = engine(registry, [("v", "d")], [("v", "value"), ("d", "double")])

    result = eng.tick(1.5)

    assert result.outputs["d"]["out"] == 3.0
    assert statuses(result) == {"v": "ok", "d": "ok"}


def test_failure_skips_only_its_downstream_branch(registry):
    eng = engine(registry, [("v", "b"), ("b", "d1"), ("v", "d2")],
                 [("v", "value"), ("b", "boom"), ("d1", "double"), ("d2", "double")])

    result = eng.tick(1.0)

    assert statuses(result) == {"v": "ok", "b": "failed", "d1": "skipped", "d2": "ok"}
    assert "bad input" in result.runs["b"].message
    assert result.failed == ["b"]


def test_node_skip_and_missing_output_skip_downstream_without_failing(registry):
    eng = engine(registry, [("v", "s"), ("s", "d1"), ("v", "q"), ("q", "d2")],
                 [("v", "value"), ("s", "skip"), ("d1", "double"),
                  ("q", "silent"), ("d2", "double")])

    result = eng.tick(1.0)

    assert statuses(result) == {"v": "ok", "s": "skipped", "d1": "skipped",
                                "q": "ok", "d2": "skipped"}
    assert result.failed == []


def test_state_persists_between_ticks_until_reset(registry):
    eng = engine(registry, [("v", "c")], [("v", "value"), ("c", "count")])

    assert [eng.tick(t).outputs["c"]["out"] for t in (1, 2, 3)] == [1, 2, 3]
    eng.reset_state()
    assert eng.tick(4).outputs["c"]["out"] == 1


def test_external_nodes_run_only_when_deployed(registry):
    nodes = [("v", "value"), ("x", "send")]

    preview = engine(registry, [("v", "x")], nodes, ExecutionMode.PREVIEW).tick(1)
    deployed = engine(registry, [("v", "x")], nodes, ExecutionMode.DEPLOYED).tick(1)

    assert preview.runs["x"].status is NodeStatus.PREVIEW_BLOCKED
    assert deployed.runs["x"].status is NodeStatus.OK


def test_undeclared_output_is_a_failure(registry):
    eng = engine(registry, [("v", "l")], [("v", "value"), ("l", "liar")])

    result = eng.tick(1)

    assert result.runs["l"].status is NodeStatus.FAILED
    assert "undeclared outputs" in result.runs["l"].message


def test_plain_value_state_is_kept(registry):
    eng = engine(registry, [("v", "t")], [("v", "value"), ("t", "total")])

    assert [eng.tick(t).outputs["t"]["out"] for t in (1, 2, 3)] == [1, 2, 3]


def test_non_dict_return_fails_that_node_without_crashing_the_tick(registry):
    eng = engine(registry, [("v", "l"), ("l", "d")], [("v", "value"), ("l", "listy"),
                                                       ("d", "double")])

    result = eng.tick(1)

    assert statuses(result) == {"v": "ok", "l": "failed", "d": "skipped"}


def test_preview_hides_the_event_store_from_every_node(registry):
    class Store:
        def write(self, events, *, station_id, deployment_revision):
            return len(events)

    spec = parse_graph({"nodes": [{"id": "v", "type": "value"}, {"id": "p", "type": "peek"}],
                        "edges": [{"source": "v", "source_port": "out", "target": "p",
                                   "target_port": "in"}]})
    compiled = compile_graph(spec, registry)

    preview = Engine(compiled, Services(events=Store()), ExecutionMode.PREVIEW).tick(1)
    deployed = Engine(compiled, Services(events=Store()), ExecutionMode.DEPLOYED).tick(1)

    assert preview.outputs["p"]["out"] is True
    assert deployed.outputs["p"]["out"] is False
