"""Observation contracts (P0): records, batches, async batch outputs, deterministic replay.

Fixtures here are synthetic observations: they test logic, never model accuracy."""

import json
from pathlib import Path

import pytest
from pydantic import BaseModel

import app.nodes  # noqa: F401 - registers built-in nodes
from app.cli import main
from app.metrics.compute import _number
from app.platform.context import ExecutionMode, NodeContext, Services
from app.platform.engine import Engine, NodeStatus
from app.platform.graph import compile_graph, parse_graph
from app.platform.observations import (
    BATCH_TYPES,
    FUSED_CAMERA,
    EvidenceBatch,
    FrameRef,
    Observation,
    ObservationBatch,
    Prediction,
    PredictionBatch,
    Provenance,
    StateBatch,
    Validity,
    ValueType,
    evidence_id,
    policy_version,
)
from app.platform.registry import (
    AsyncPolicy,
    Port,
    Registry,
    Stage,
    default_registry,
    merge_async_outputs,
)
from app.platform.types import PortType
from app.runtime.replay import (
    ObservationReplay,
    ReplayError,
    dump_observations,
    load_observations,
    parse_observations,
    replay,
)

FIXTURE = Path(__file__).parents[1] / "fixtures" / "observations" / "p0-two-cameras.jsonl"


def obs(oid: str = "o", *, value=True, validity=Validity.VALID, camera="cam0", t=10.0,
        done=None, **kw) -> Observation:
    return Observation(observation_id=oid, request_id="r", monitor_id="lid", station_id="s",
                       entity_id="item-1", camera_id=camera, source_session="s0",
                       predicate="lid_closed", value=value, value_type=ValueType.BOOL,
                       validity=validity, t_start=t, t_end=t + 0.5,
                       completed_ts=t + 1 if done is None else done, **kw)


# --- records -----------------------------------------------------------------------------


def test_only_valid_observations_carry_a_value():
    with pytest.raises(ValueError, match="only a valid"):
        obs(value=False, validity=Validity.INVALID)
    with pytest.raises(ValueError, match="needs a value"):
        obs(value=None)
    assert obs(value=None, validity=Validity.UNOBSERVABLE).value is None
    with pytest.raises(ValueError, match="ends before"):
        Observation(observation_id="o", request_id="r", monitor_id="m", station_id="s",
                    entity_id="e", camera_id="c", source_session="", predicate="p", value=True,
                    value_type=ValueType.BOOL, validity=Validity.VALID, t_start=2, t_end=1,
                    completed_ts=3)


def test_observation_round_trip_keeps_identity_time_lineage_and_provenance():
    frame = FrameRef("cam0", "s0", 10.25, (0.1, 0.2, 0.3, 0.4), seq=7)
    original = obs(frames=(frame,), evidence_ids=(evidence_id([frame]),), cycle_id="c1",
                   inspection_id="i1", uncertainty_s=0.2,
                   provenance=Provenance(node_id="n", model_id="qwen@abc", prompt_version="p1",
                                         answer_schema="bool@1", policy_version="v1"))
    back = Observation.from_dict(json.loads(json.dumps(original.to_dict())))
    assert back == original


def test_from_dict_refuses_wrong_value_types_and_versions():
    raw = obs().to_dict()
    with pytest.raises(ValueError, match="true or false"):
        Observation.from_dict({**raw, "value": "yes"})
    with pytest.raises(ValueError, match="schema_version"):
        Observation.from_dict({**raw, "schema_version": 2})
    with pytest.raises(ValueError, match="finite"):
        Observation.from_dict({**raw, "t_start": float("nan")})
    # an invalid record never turns into a value, whatever the file says
    back = Observation.from_dict({**raw, "validity": "invalid", "value": False})
    assert back.value is None and back.validity is Validity.INVALID


def test_evidence_id_names_the_frames_not_the_analysis():
    a = FrameRef("cam0", "s0", 1.0, (0, 0, 1, 1))
    assert evidence_id([a]) == evidence_id([FrameRef("cam0", "s0", 1.0, (0, 0, 1, 1), seq=3)])
    assert evidence_id([a]) != evidence_id([FrameRef("cam0", "s1", 1.0, (0, 0, 1, 1))])
    assert evidence_id([a]) != evidence_id([FrameRef("cam1", "s0", 1.0, (0, 0, 1, 1))])


def test_policy_version_follows_every_setting():
    class P(BaseModel):
        n: int = 2

    assert policy_version(P()) == policy_version(P(n=2)) != policy_version(P(n=3))


def test_fused_camera_is_not_a_camera_name():
    assert obs(camera=FUSED_CAMERA).fused and not obs().fused


# --- batches -----------------------------------------------------------------------------


def test_batches_merge_in_order_and_refuse_other_kinds_and_versions():
    merged = ObservationBatch.merge([ObservationBatch((obs("a"),)),
                                     ObservationBatch((obs("b"), obs("c")))])
    assert [o.observation_id for o in merged] == ["a", "b", "c"]
    with pytest.raises(TypeError):
        ObservationBatch.merge([StateBatch()])
    with pytest.raises(ValueError, match="schema_version"):
        EvidenceBatch((), schema_version=2)
    assert set(BATCH_TYPES) == {PortType.EVIDENCE, PortType.PREDICTIONS, PortType.OBSERVATIONS,
                                PortType.STATES, PortType.RAW_RESULTS, PortType.OCCURRENCES}


def test_async_merge_joins_lists_and_batches():
    assert merge_async_outputs(PortType.EVENTS, [[1], [2, 3]]) == [1, 2, 3]
    batch = merge_async_outputs(PortType.PREDICTIONS, [PredictionBatch(), PredictionBatch()])
    assert isinstance(batch, PredictionBatch) and len(batch) == 0


def _prediction(ts: float) -> Prediction:
    from app.platform.observations import EvidenceItem

    ev = EvidenceItem("e", "r", "m", "s", "ent", "cam0", "s0", (), ts, ts)
    return Prediction("r", ev, "p", ValueType.BOOL, "yes", "model", "pv", "bool@1", 0.1, ts)


def _async_registry(output: str) -> Registry:
    reg = Registry()

    @reg.node("tick", stage=Stage.INPUT, title="Tick",
              outputs=(Port("out", PortType.SIGNAL),))
    def tick(ctx, inputs, params):
        return {"out": ctx.tick_ts}

    @reg.node("ask", stage=Stage.INFERENCE, title="Ask", inputs=(Port("in", PortType.SIGNAL),),
              outputs=(Port("predictions", PortType.PREDICTIONS),),
              asynchronous=AsyncPolicy(max_pending=2))
    def ask(ctx, inputs, params):
        if output == "batch":
            return {"predictions": PredictionBatch((_prediction(ctx.tick_ts),))}
        return {"predictions": [_prediction(ctx.tick_ts)]}

    return reg


def _graph(reg: Registry):
    return compile_graph(parse_graph({"nodes": [{"id": "t", "type": "tick"},
                                                {"id": "a", "type": "ask"}],
                                      "edges": [{"source": "t", "source_port": "out",
                                                 "target": "a", "target_port": "in"}]}), reg)


def test_async_node_can_output_a_prediction_batch():
    engine = Engine(_graph(_async_registry("batch")), Services())
    result = engine.tick(1.0)
    assert result.runs["a"].status is NodeStatus.OK
    batch = result.outputs["a"]["predictions"]
    assert isinstance(batch, PredictionBatch) and batch.items[0].completed_ts == 1.0


def test_async_batch_output_must_be_a_batch():
    engine = Engine(_graph(_async_registry("list")), Services())
    result = engine.tick(1.0)
    assert result.runs["a"].status is NodeStatus.FAILED
    assert "PredictionBatch" in result.runs["a"].message


def test_states_are_not_an_async_output():
    reg = Registry()
    with pytest.raises(ValueError, match="must be one of"):
        reg.node("x", stage=Stage.LOGIC, title="X", outputs=(Port("s", PortType.STATES),),
                 asynchronous=AsyncPolicy())(lambda ctx, inputs, params: {})


def test_catalog_documents_the_new_port_types_and_their_schema():
    catalog = default_registry.catalog()
    for name in ("evidence", "predictions", "observations", "states"):
        assert name in catalog["port_types"]
        assert catalog["port_schemas"][name] == 1


def test_engine_stamps_the_graph_hash_for_provenance():
    graph = _graph(_async_registry("batch"))
    assert Engine(graph, Services()).services.graph_hash == graph.hash
    assert Engine(graph, Services(graph_hash="given")).services.graph_hash == "given"


# --- replay ------------------------------------------------------------------------------


def test_fixture_file_loads_as_synthetic():
    recorded = load_observations(FIXTURE)
    assert recorded.synthetic and len(recorded.observations) == 4
    assert all(o.synthetic for o in recorded.observations)
    invalid = [o for o in recorded.observations if o.validity is Validity.INVALID]
    assert len(invalid) == 1 and invalid[0].value is None


@pytest.mark.parametrize("lines, message", [
    ([], "empty"),
    (['{"kind": "observation"}'], "header"),
    (['{"kind": "observation-replay"}'], "synthetic"),
    (['{"kind": "observation-replay", "synthetic": true}', '{"kind": "x"}'], "line 2"),
    (['{"kind": "observation-replay", "synthetic": true}', "[1]"], "JSON object"),
])
def test_bad_files_name_the_problem(lines, message):
    with pytest.raises(ReplayError, match=message):
        parse_observations(lines)


def test_dump_and_load_round_trip(tmp_path):
    path = tmp_path / "o.jsonl"
    path.write_text(dump_observations([obs("a"), obs("b", t=12)], synthetic=False),
                    encoding="utf-8")
    recorded = load_observations(path)
    assert not recorded.synthetic and [o.observation_id for o in recorded.observations] == [
        "a", "b"]


def test_replay_hands_out_by_answer_time_once_per_reader():
    reader = ObservationReplay([obs("late", t=1, done=9), obs("early", t=5, done=6)])
    assert [o.observation_id for o in reader.due("n", 6)] == ["early"]
    assert reader.due("n", 8) == []
    assert [o.observation_id for o in reader.due("n", 9)] == ["late"]
    assert [o.observation_id for o in reader.due("other", 9)] == ["early", "late"]


REPLAY_GRAPH = {"nodes": [{"id": "rec", "type": "input.observations"}]}


def _run(graph: dict) -> list[tuple[float, list[str]]]:
    seen: list[tuple[float, list[str]]] = []
    replay(compile_graph(parse_graph(graph), default_registry),
           load_observations(FIXTURE).observations, stride_s=0.5, tail_s=1.0,
           on_tick=lambda r: seen.append((r.tick_ts, [o.observation_id for o in
                                                      r.outputs["rec"]["observations"]])))
    return seen


def test_replay_is_deterministic_and_keeps_late_answers_late():
    first, second = _run(REPLAY_GRAPH), _run(REPLAY_GRAPH)
    assert first == second
    delivered = {oid: ts for ts, ids in first for oid in ids}
    assert delivered == {"o1": 11.0, "o2": 11.5, "o4": 13.0, "o3": 14.0}
    assert first[-1][0] == 15.0  # one second of tail after the last answer


def test_recorded_observations_filter_by_camera():
    graph = {"nodes": [{"id": "rec", "type": "input.observations",
                        "params": {"cameras": ["cam1"]}}]}
    assert {oid for _, ids in _run(graph) for oid in ids} == {"o2", "o3"}


def test_recorded_observations_outside_a_replay_fail_with_a_message():
    graph = compile_graph(parse_graph(REPLAY_GRAPH), default_registry)
    result = Engine(graph, Services()).tick(1.0)
    assert result.runs["rec"].status is NodeStatus.FAILED
    assert "vi replay-observations" in result.runs["rec"].message


def test_cli_replay_prints_a_synthetic_summary(tmp_path, capsys):
    graph = tmp_path / "g.json"
    graph.write_text(json.dumps(REPLAY_GRAPH), encoding="utf-8")
    assert main(["replay-observations", str(FIXTURE), "--graph", str(graph)]) == 0
    summary = json.loads(capsys.readouterr().err.strip().splitlines()[-1])["summary"]
    assert summary["synthetic"] is True and summary["observations"] == 4


def test_cli_replay_refuses_a_broken_file(tmp_path, capsys):
    graph, bad = tmp_path / "g.json", tmp_path / "bad.jsonl"
    graph.write_text(json.dumps(REPLAY_GRAPH), encoding="utf-8")
    bad.write_text("{}\n", encoding="utf-8")
    assert main(["replay-observations", str(bad), "--graph", str(graph)]) == 2
    assert "header" in capsys.readouterr().err


def test_metrics_skip_categories_they_do_not_know():
    row = {"category": "from_a_newer_release", "ts": 1.0, "camera_id": "c", "evidence": {}}
    assert _number(row, "seconds") is None


def test_node_context_unchanged_for_old_nodes():
    # new Services fields go last, so positional construction keeps working
    services = Services("st", 3)
    assert services.observations is None and services.graph_hash is None
    assert NodeContext("n", 0.0, ExecutionMode.DEPLOYED, services).state is None
