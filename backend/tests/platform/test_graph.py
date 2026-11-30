import pytest
from pydantic import BaseModel, Field

from app.platform.graph import (
    GraphError,
    GraphSpec,
    compile_graph,
    graph_hash,
    parse_graph,
    validate_graph,
)
from app.platform.registry import Port, Registry, Stage
from app.platform.types import PortType


class GainParams(BaseModel):
    gain: float = Field(default=1.0, gt=0)


@pytest.fixture
def registry() -> Registry:
    reg = Registry()

    @reg.node("src", stage=Stage.INPUT, title="Source",
              outputs=(Port("out", PortType.SIGNAL),))
    def src(ctx, inputs, params):
        return {"out": 1}

    @reg.node("gain", stage=Stage.LOGIC, title="Gain", params=GainParams,
              inputs=(Port("in", PortType.SIGNAL),), outputs=(Port("out", PortType.SIGNAL),))
    def gain(ctx, inputs, params):
        return {"out": inputs["in"] * params.gain}

    @reg.node("clip_sink", stage=Stage.RESULT, title="Clip sink",
              inputs=(Port("clip", PortType.CLIP),))
    def clip_sink(ctx, inputs, params):
        return {}

    @reg.node("any_sink", stage=Stage.RESULT, title="Any sink",
              inputs=(Port("value", PortType.ANY), Port("extra", PortType.SIGNAL, required=False)))
    def any_sink(ctx, inputs, params):
        return {}

    return reg


def graph(nodes, edges=()) -> GraphSpec:
    return parse_graph({
        "nodes": [{"id": i, "type": t, **({"params": p} if p else {})} for i, t, p in nodes],
        "edges": [{"source": s, "source_port": sp, "target": t, "target_port": tp}
                  for s, sp, t, tp in edges],
    })


def messages(exc: GraphError) -> list[str]:
    return [f"{i.node_id}: {i.message}" for i in exc.issues]


def test_compiles_in_dependency_order_regardless_of_listing(registry):
    g = graph([("b", "gain", None), ("a", "src", None)], [("a", "out", "b", "in")])

    compiled = compile_graph(g, registry)

    assert [n.id for n in compiled.nodes] == ["a", "b"]
    assert compiled.nodes[1].inputs["in"].source == "a"


def test_reports_every_problem_at_once(registry):
    g = graph(
        [("a", "src", None), ("a", "src", None), ("x", "nope", None),
         ("g", "gain", {"gain": -1}), ("c", "clip_sink", None)],
        [("a", "out", "c", "clip"), ("a", "missing", "g", "in"), ("ghost", "out", "g", "in")],
    )

    with pytest.raises(GraphError) as info:
        compile_graph(g, registry)

    text = "\n".join(messages(info.value))
    assert "a: duplicate node id" in text
    assert "unknown node type 'nope'" in text
    assert "param gain" in text
    assert "signal cannot feed clip" in text
    assert "no output port 'missing'" in text
    assert "unknown node 'ghost'" in text
    assert "required input" not in text  # g's broken edge is the one report


def test_unconnected_required_input_is_reported(registry):
    with pytest.raises(GraphError, match="g: required input 'in' is not connected"):
        compile_graph(graph([("g", "gain", None)]), registry)


def test_any_port_accepts_every_type_and_optional_inputs_may_stay_open(registry):
    g = graph([("a", "src", None), ("s", "any_sink", None)], [("a", "out", "s", "value")])

    assert compile_graph(g, registry).warnings == ()


def test_input_wired_twice_is_rejected(registry):
    g = graph([("a", "src", None), ("b", "src", None), ("g", "gain", None)],
              [("a", "out", "g", "in"), ("b", "out", "g", "in")])

    with pytest.raises(GraphError, match="wired more than once"):
        compile_graph(g, registry)


def test_cycle_is_rejected(registry):
    g = graph([("g1", "gain", None), ("g2", "gain", None)],
              [("g1", "out", "g2", "in"), ("g2", "out", "g1", "in")])

    with pytest.raises(GraphError, match="part of a cycle"):
        compile_graph(g, registry)


def test_unknown_params_are_a_warning_so_old_graphs_still_load(registry):
    g = graph([("a", "src", None), ("g", "gain", {"gain": 2, "removed_param": 5})],
              [("a", "out", "g", "in")])

    issues = validate_graph(g, registry)

    assert [(i.severity.value, i.node_id) for i in issues] == [("warning", "g")]
    assert "removed_param" in issues[0].message


def test_parse_rejects_unknown_schema_version_and_bad_shape():
    with pytest.raises(GraphError, match="schema_version"):
        parse_graph({"schema_version": 2, "nodes": []})
    with pytest.raises(GraphError, match="nodes"):
        parse_graph({"edges": []})
    with pytest.raises(GraphError):
        parse_graph({"nodes": [{"id": "bad id!", "type": "src"}]})


def _hash(registry, raw) -> str:
    return compile_graph(parse_graph(raw), registry).hash


def test_hash_ignores_layout_order_name_and_defaults_but_not_behaviour(registry):
    src = {"id": "a", "type": "src"}
    base = {"name": "one", "nodes": [src, {"id": "g", "type": "gain", "params": {"gain": 1}}],
            "edges": [{"source": "a", "source_port": "out", "target": "g", "target_port": "in"}]}
    same = {"name": "two", "ui": {"zoom": 2},
            "nodes": [{"id": "g", "type": "gain", "params": {"removed": 1},
                       "position": {"x": 5, "y": 9}, "ui": {"label": "x"}}, src],
            "edges": base["edges"]}
    retuned = {**base, "nodes": [src, {"id": "g", "type": "gain", "params": {"gain": 3}}]}

    assert _hash(registry, base) == _hash(registry, same)
    assert _hash(registry, base) != _hash(registry, retuned)


def test_warnings_survive_a_failed_compile(registry):
    g = graph([("g", "gain", {"old": 1})])

    with pytest.raises(GraphError) as info:
        compile_graph(g, registry)

    assert {i.severity.value for i in info.value.issues} == {"error", "warning"}


def test_self_loop_and_empty_graph_are_rejected(registry):
    with pytest.raises(GraphError, match="g: part of a cycle"):
        compile_graph(graph([("g", "gain", None)], [("g", "out", "g", "in")]), registry)
    with pytest.raises(GraphError, match="no nodes"):
        compile_graph(parse_graph({"nodes": []}), registry)


def test_misspelled_port_is_reported_once(registry):
    g = graph([("a", "src", None), ("g", "gain", None)], [("a", "out", "g", "inn")])

    with pytest.raises(GraphError) as info:
        compile_graph(g, registry)

    assert messages(info.value) == ["g: edge a.out -> g.inn: no input port 'inn'"]


def test_catalog_lists_ports_and_param_schema(registry):
    catalog = registry.catalog()

    gain = next(n for n in catalog["nodes"] if n["type"] == "gain")
    assert gain["inputs"][0] == {"name": "in", "type": "signal", "required": True,
                                 "description": ""}
    assert gain["params_schema"]["properties"]["gain"]["default"] == 1.0
    assert [n["stage"] for n in catalog["nodes"]] == ["input", "logic", "result", "result"]


def test_duplicate_registration_is_rejected(registry):
    with pytest.raises(ValueError, match="already registered"):
        registry.node("src", stage=Stage.INPUT, title="again")(lambda ctx, i, p: {})
