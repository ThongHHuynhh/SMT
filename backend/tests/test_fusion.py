"""Association, merge and two-camera fusion against recorded observation streams (V P2).

Synthetic observations: logic only, never model accuracy."""

from pathlib import Path

import pytest
from nodes.test_video_nodes import run

import app.nodes  # noqa: F401 - registers built-in nodes
from app.logic.fusion import MAX_GROUPS, Fuser, FusionPolicy
from app.platform.graph import GraphError, compile_graph, parse_graph
from app.platform.observations import (
    FUSED_CAMERA,
    FusionOutcome,
    Observation,
    ObservationBatch,
    SourceRole,
    Validity,
    ValueType,
)
from app.platform.registry import default_registry
from app.platform.types import Event, EventCategory
from app.runtime.replay import load_observations, replay

FIXTURES = Path(__file__).parent / "fixtures" / "observations"


def ob(camera: str, t: float, value=True, *, validity=Validity.VALID, evidence=None,
       entity="item", oid=None) -> Observation:
    return Observation(
        observation_id=oid or f"{camera}-{t}-{value}", request_id="r", monitor_id="lid",
        station_id="st", entity_id=entity, camera_id=camera, source_session="s",
        predicate="lid_closed", value=value if validity is Validity.VALID else None,
        value_type=ValueType.BOOL, validity=validity, t_start=t, t_end=t, completed_ts=t + 1,
        evidence_ids=(evidence or f"{camera}-f{t}",), synthetic=True)


def roles(decision) -> dict[str, str]:
    return {s.camera_id: s.role.value for s in decision.fused.sources}


def fuser(**kw) -> Fuser:
    return Fuser(FusionPolicy(**kw))


def test_agreement_is_decided_as_soon_as_every_camera_answered():
    f = fuser()
    assert f.feed(1, [ob("cam0", 0)]) == []
    [d] = f.feed(1.5, [ob("cam1", 0.2)])
    assert d.outcome is FusionOutcome.AGREE and d.fused.value is True and d.fused.valid
    assert d.fused.camera_id == FUSED_CAMERA and d.fused.source_session == ""
    assert roles(d) == {"cam0": "supporting", "cam1": "supporting"}
    assert set(d.fused.evidence_ids) == {"cam0-f0", "cam1-f0.2"}
    assert (d.fused.t_start, d.fused.t_end) == (0, 0.2) and d.fused.synthetic


def test_conflict_is_not_a_value():
    [d] = fuser().feed(2, [ob("cam0", 0, True), ob("cam1", 0, False)])
    assert d.outcome is FusionOutcome.CONFLICT and d.fused.value is None
    assert d.fused.validity is Validity.INVALID
    assert roles(d) == {"cam0": "contradicting", "cam1": "contradicting"}


def test_occlusion_waits_then_is_insufficient_under_all_required_agree():
    f = fuser(max_wait_s=3)
    occluded = ob("cam1", 0, validity=Validity.UNOBSERVABLE)
    assert f.feed(1, [ob("cam0", 0), occluded]) == []
    assert f.feed(3.9, []) == []
    [d] = f.feed(4, [])
    assert d.outcome is FusionOutcome.INSUFFICIENT and d.fused.validity is Validity.UNOBSERVABLE
    assert roles(d) == {"cam0": "supporting", "cam1": "unusable"} and "cam1" in d.fused.reason


def test_any_valid_positive_and_negative_coverage():
    occluded = ob("cam1", 0, validity=Validity.UNOBSERVABLE)
    [pos] = fuser(policy="any_valid_positive", max_wait_s=0).feed(1, [ob("cam0", 0), occluded])
    assert pos.outcome is FusionOutcome.AGREE and pos.fused.value is True
    # a camera that could not see is never evidence of absence
    [neg] = fuser(policy="any_valid_positive", max_wait_s=0).feed(
        1, [ob("cam0", 0, False), occluded])
    assert neg.outcome is FusionOutcome.INSUFFICIENT
    [one] = fuser(policy="any_valid_positive", negative_needs="one", max_wait_s=0).feed(
        1, [ob("cam0", 0, False), occluded])
    assert one.outcome is FusionOutcome.AGREE and one.fused.value is False
    [mixed] = fuser(policy="any_valid_positive").feed(1, [ob("cam0", 0, False), ob("cam1", 0)])
    assert mixed.outcome is FusionOutcome.RESOLVED and mixed.fused.value is True
    assert roles(mixed) == {"cam0": "contradicting", "cam1": "supporting"}


def test_preferred_source_decides_and_falls_back():
    [d] = fuser(policy="preferred_source", preferred=("cam1",)).feed(
        1, [ob("cam0", 0, True), ob("cam1", 0, False)])
    assert d.outcome is FusionOutcome.RESOLVED and d.fused.value is False
    [back] = fuser(policy="preferred_source", preferred=("cam1",), max_wait_s=0).feed(
        1, [ob("cam0", 0, True), ob("cam1", 0, validity=Validity.FAILED)])
    assert back.outcome is FusionOutcome.AGREE and back.fused.value is True


def test_skew_within_align_pairs_and_outside_does_not():
    [d] = fuser(align_s=1).feed(2, [ob("cam0", 0), ob("cam1", 0.9)])
    assert d.outcome is FusionOutcome.AGREE
    f = fuser(align_s=1, max_wait_s=1)
    f.feed(2, [ob("cam0", 0), ob("cam1", 1.6)])
    out = f.feed(3, [])
    assert [d.outcome for d in out] == [FusionOutcome.INSUFFICIENT] * 2


def test_the_same_frames_twice_are_not_a_second_camera():
    f = fuser(cameras=("cam0", "cam1"), max_wait_s=1)
    again = ob("cam0", 0, evidence="cam0-f0", oid="again")
    assert f.feed(1, [ob("cam0", 0), again]) == []
    assert f.duplicates == 1
    [d] = f.feed(2, [])
    assert d.outcome is FusionOutcome.INSUFFICIENT and len(d.fused.sources[0].observation_ids) == 1


def test_late_answers_wait_within_budget_and_are_stale_after():
    f = fuser(max_wait_s=3)
    f.feed(1, [ob("cam0", 0)])
    [d] = f.feed(3, [ob("cam1", 0.1)])  # 2 s late, inside the wait: still paired
    assert d.outcome is FusionOutcome.AGREE
    g = fuser(max_wait_s=1)
    g.feed(1, [ob("cam0", 0)])
    [decided] = g.feed(2, [])
    assert decided.outcome is FusionOutcome.INSUFFICIENT
    assert g.feed(5, [ob("cam1", 0.1, False)]) == []  # too late: never changes the result
    g.feed(6, [ob("cam0", 6)])
    [nxt] = g.feed(7.5, [ob("cam1", 6)])
    stale = [s for s in nxt.fused.sources if s.role is SourceRole.STALE]
    assert len(stale) == 1 and stale[0].camera_id == "cam1" and stale[0].value is False


def test_answers_about_old_frames_are_stale():
    f = fuser(stale_s=5)
    assert f.feed(20, [ob("cam0", 10), ob("cam1", 10)]) == []
    assert len(f.memory[("lid", "item", "lid_closed")].stale) == 2


def test_recheck_has_a_strict_budget():
    f = fuser(max_wait_s=1, recheck_max=1, recheck_s=2)
    assert f.feed(1, [ob("cam0", 0, True), ob("cam1", 0, False)]) == []  # conflict: recheck
    [d] = f.feed(2, [ob("cam1", 1.5, True)])  # newer answer inside the recheck window
    assert d.outcome is FusionOutcome.AGREE and d.fused.value is True
    g = fuser(max_wait_s=1, recheck_max=1, recheck_s=2)
    assert g.feed(1, [ob("cam0", 0, True), ob("cam1", 0, False)]) == []
    assert g.feed(2.9, []) == []
    [end] = g.feed(3, [])  # 1 recheck of 2 s, then the outcome stands
    assert end.outcome is FusionOutcome.CONFLICT


def test_open_groups_are_bounded():
    f = fuser(max_wait_s=100)
    out = f.feed(1, [ob("cam0", float(t * 10), entity=f"e{t}") for t in range(MAX_GROUPS + 3)])
    assert len(f.groups) == MAX_GROUPS and len(out) == 3 and f.overflow == 3


def test_other_cameras_and_fused_input_are_ignored():
    f = fuser()
    f.feed(1, [ob("cam9", 0), ob(FUSED_CAMERA, 0)])
    assert f.ignored == 2 and f.groups == []


def test_policy_settings_are_checked():
    with pytest.raises(ValueError):
        FusionPolicy(cameras=("cam0", "cam0"))
    with pytest.raises(ValueError):
        FusionPolicy(preferred=("cam7",))
    with pytest.raises(GraphError):
        compile_graph(parse_graph({"nodes": [{"id": "f", "type": "logic.fuse_evidence",
                                              "params": {"cameras": ["@fused"]}}]}),
                      default_registry)


# --- nodes ---------------------------------------------------------------------------------


def test_associate_maps_each_camera_to_the_station_entity():
    batch = ObservationBatch((ob("cam0", 0, entity="item"), ob("cam1", 0, entity="tray"),
                              ob("cam2", 0, entity="x")))
    params = {"mappings": [{"camera_id": "cam0", "local": "item", "entity_id": "box"},
                           {"camera_id": "cam1", "local": "tr*", "entity_id": "box"}]}
    out, ctx = run("logic.associate_entity", {"observations": batch}, params)
    items = out["observations"].items
    assert [(o.entity_id, o.local_entity_id) for o in items] == [("box", "item"), ("box", "tray")]
    assert ctx.state.dropped == 1
    kept, _ = run("logic.associate_entity", {"observations": batch},
                  {**params, "unmapped": "keep"})
    assert len(kept["observations"].items) == 3


def test_merge_keeps_each_observation_once():
    a = ObservationBatch((ob("cam0", 0), ob("cam0", 1)))
    out, ctx = run("logic.merge_observations", {"a": a, "b": a, "c": None})
    assert len(out["observations"].items) == 2
    again, _ = run("logic.merge_observations", {"a": a}, state=ctx.state)
    assert again["observations"].items == ()


def test_fuse_node_emits_conflict_events_with_sources():
    out, _ = run("logic.fuse_evidence",
                 {"observations": ObservationBatch((ob("cam0", 0, True), ob("cam1", 0, False)))},
                 tick_ts=2)
    [event] = out["events"]
    assert event.category is EventCategory.FUSION_CONFLICT and event.camera_id == FUSED_CAMERA
    assert {s["camera_id"] for s in event.evidence["sources"]} == {"cam0", "cam1"}
    assert out["observations"].items[0].outcome is FusionOutcome.CONFLICT


GRAPH = {"nodes": [{"id": "rec", "type": "input.observations"},
                   {"id": "same", "type": "logic.associate_entity",
                    "params": {"mappings": [{"local": "item", "entity_id": "item"}]}},
                   {"id": "fuse", "type": "logic.fuse_evidence"},
                   {"id": "confirm", "type": "logic.stabilize_state"},
                   {"id": "events", "type": "logic.state_events", "params": {"name": "lid"}}],
         "edges": [{"source": "rec", "source_port": "observations", "target": "same",
                    "target_port": "observations"},
                   {"source": "same", "source_port": "observations", "target": "fuse",
                    "target_port": "observations"},
                   {"source": "fuse", "source_port": "observations", "target": "confirm",
                    "target_port": "observations"},
                   {"source": "confirm", "source_port": "states", "target": "events",
                    "target_port": "states"}]}


def test_two_camera_fixture_gives_one_closing_event_and_keeps_provenance():
    states: list[Event] = []
    fusion: list[Event] = []

    def collect(result) -> None:
        states.extend(result.outputs.get("events", {}).get("events") or [])
        fusion.extend(result.outputs.get("fuse", {}).get("events") or [])

    replay(compile_graph(parse_graph(GRAPH), default_registry),
           load_observations(FIXTURES / "lid-two-cameras.jsonl").observations, on_tick=collect)
    assert [(e.category.value, e.evidence["to"], e.ts) for e in states] == [
        ("state_established", True, 0.0), ("state_changed", False, 6.0),
        ("state_changed", True, 12.0)]
    closing = states[-1]
    assert closing.camera_id == FUSED_CAMERA and closing.evidence["cameras"] == [FUSED_CAMERA]
    assert len(closing.evidence["evidence_ids"]) == 4  # two moments x two cameras
    assert sorted(e.category.value for e in fusion) == ["fusion_conflict",
                                                         "insufficient_evidence"]
