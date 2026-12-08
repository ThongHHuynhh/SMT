"""Single-camera observation -> state -> event pipeline (V P1).

Synthetic observations and a fake vision model test the logic only; they say nothing about
model accuracy."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from nodes.test_ask_nodes import FakeVision, grid_clip
from nodes.test_video_nodes import run

import app.nodes  # noqa: F401 - registers built-in nodes
from app.logic.state import MAX_TRACKERS, Policy, StateMachine
from app.logic.validate import read
from app.models.catalog import default_catalog
from app.platform.context import ExecutionMode, NodeSkip, Services
from app.platform.engine import Engine, NodeStatus
from app.platform.graph import GraphError, compile_graph, parse_graph
from app.platform.observations import (
    EvidenceBatch,
    Observation,
    ObservationBatch,
    StateBatch,
    Transition,
    Validity,
    ValueType,
)
from app.platform.registry import default_registry
from app.platform.types import Answer, Event, EventCategory, Frame
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.replay import load_observations, replay

REPO = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures" / "observations"


@pytest.fixture
def vision(monkeypatch):
    fake = FakeVision("yes")
    models = dict(default_catalog._entries["ask_image"])
    for model_id, entry in models.items():
        models[model_id] = dataclasses.replace(entry, build=lambda params, v=fake: v)
    monkeypatch.setitem(default_catalog._entries, "ask_image", models)
    return fake


def ob(oid: str, t: float, value=True, *, validity=Validity.VALID, evidence=None,
       session="s0", camera="cam0", entity="item", done=None) -> Observation:
    return Observation(
        observation_id=oid, request_id=oid, monitor_id="lid", station_id="st", entity_id=entity,
        camera_id=camera, source_session=session, predicate="lid_closed",
        value=value if validity is Validity.VALID else None, value_type=ValueType.BOOL,
        validity=validity, t_start=t, t_end=t, completed_ts=t + 0.5 if done is None else done,
        evidence_ids=(evidence or f"e{oid}",), synthetic=True)


def transitions(updates) -> list[tuple[str, object]]:
    return [(u.transition.value, u.state) for u in updates if u.transition is not Transition.NONE]


# --- answer reading ----------------------------------------------------------------------


@pytest.mark.parametrize("text, validity, value", [
    ("Yes.", Validity.VALID, True), ("no", Validity.VALID, False), (" NO! ", Validity.VALID, False),
    ("yes, it is closed", Validity.INVALID, None),  # extra words: invalid, never true
    ("The lid is", Validity.INVALID, None),  # cut off by the token limit
    ("", Validity.INVALID, None), ("maybe", Validity.INVALID, None),
    ("Unknown.", Validity.UNOBSERVABLE, None), ("cannot see", Validity.UNOBSERVABLE, None),
])
def test_strict_yes_no(text, validity, value):
    reading = read(text, ValueType.BOOL)
    assert (reading.validity, reading.value) == (validity, value)
    assert reading.validity is Validity.VALID or reading.reason


def test_lenient_reading_matches_the_older_check_answers_rules():
    assert read("Yes it is", ValueType.BOOL, strict=False).value is True
    assert read("No, I cannot see it", ValueType.BOOL, strict=False).validity \
        is Validity.UNOBSERVABLE
    assert read("there are 3", ValueType.NUMBER, strict=False).value == 3.0


def test_strict_choices_and_numbers():
    assert read("Open", ValueType.CHOICE, choices=("open", "closed")).value == "open"
    assert read("half open", ValueType.CHOICE, choices=("open", "closed")).validity \
        is Validity.INVALID
    assert read("3", ValueType.NUMBER).value == 3.0
    assert read("three", ValueType.NUMBER).value == 3.0
    assert read("3 cups", ValueType.NUMBER).validity is Validity.INVALID


# --- state machine ------------------------------------------------------------------------


def test_startup_closed_is_established_not_a_closing_action():
    sm = StateMachine(Policy())
    assert transitions(sm.feed(1, [ob("a", 0)])) == []
    assert transitions(sm.feed(3, [ob("b", 2)])) == [("established", True)]


def test_open_to_closed_gives_exactly_one_change():
    sm = StateMachine(Policy())
    sm.feed(1, [ob("a", 0, False), ob("b", 1, False)])
    out = sm.feed(5, [ob("c", 4), ob("d", 5)]) + sm.feed(7, [ob("e", 6)])
    assert transitions(out) == [("changed", True)]
    changed = [u for u in out if u.transition is Transition.CHANGED][0]
    assert changed.previous is False and changed.effective_ts == 4
    assert changed.confirmed_ts == 5 and changed.supporting == ("c", "d")


def test_duplicate_evidence_cannot_confirm():
    sm = StateMachine(Policy())
    out = sm.feed(2, [ob("a", 1, evidence="same"), ob("b", 1, evidence="same")])
    assert transitions(out) == []
    assert out[-1].progress == 1 and out[-1].needed == 2
    assert "same evidence" in out[-1].reason


def test_unusable_answers_never_vote():
    sm = StateMachine(Policy())
    sm.feed(2, [ob("a", 0), ob("b", 1)])
    out = sm.feed(5, [ob("x", 2, validity=Validity.INVALID), ob("y", 3, validity=Validity.FAILED),
                      ob("z", 4, validity=Validity.UNOBSERVABLE)])
    assert transitions(out) == [] and out[-1].state is True


def test_clearing_rule_makes_it_unknown():
    sm = StateMachine(Policy(clear_n=2, clear_m=3))
    sm.feed(2, [ob("a", 0), ob("b", 1)])
    out = sm.feed(4, [ob("x", 2, validity=Validity.UNOBSERVABLE),
                      ob("y", 3, validity=Validity.INVALID)])
    assert transitions(out) == [("cleared", None)]


def test_expiry_gives_unknown_then_established_not_changed():
    sm = StateMachine(Policy(expire_s=10))
    sm.feed(2, [ob("a", 0), ob("b", 1)])
    assert transitions(sm.feed(11, [])) == []
    out = sm.feed(11.5, [])
    assert transitions(out) == [("expired", None)]
    assert out[0].previous is True
    back = sm.feed(30, [ob("c", 29, False), ob("d", 30, False)])
    assert transitions(back) == [("established", False)]


def test_bridge_counts_a_quick_return_as_a_change():
    sm = StateMachine(Policy(expire_s=5, bridge_s=10))
    sm.feed(2, [ob("a", 0), ob("b", 1)])
    sm.feed(7, [])  # expired at 7
    out = sm.feed(10, [ob("c", 9, False), ob("d", 10, False)])
    assert transitions(out) == [("changed", False)] and out[0].gap_s == 3


def test_reconnect_resets_to_unknown_and_drops_old_evidence():
    sm = StateMachine(Policy())
    sm.feed(2, [ob("a", 0), ob("b", 1)])
    out = sm.feed(4, [ob("c", 3, session="s1")])
    assert transitions(out) == [("reset", None)]
    # the same frames seen before the reconnect do not count either way
    assert transitions(sm.feed(5, [ob("d", 4, session="s1")])) == [("established", True)]


def test_a_gap_resets_progress():
    sm = StateMachine(Policy(max_gap_s=5))
    sm.feed(1, [ob("a", 0)])
    out = sm.feed(20, [ob("b", 20)])
    assert transitions(out) == [] and out[-1].progress == 1
    assert "gap" in out[-1].reason


def test_out_of_order_answers_are_placed_by_their_interval():
    sm = StateMachine(Policy(n=2, m=2, change_n=2, change_m=2))
    sm.feed(3, [ob("a", 0, False), ob("b", 1, False)])
    # the later frame answers first; the order of answers does not change the decision
    assert transitions(sm.feed(6, [ob("d", 5)])) == []
    out = sm.feed(7, [ob("c", 4, done=7)])
    assert transitions(out) == [("changed", True)] and out[0].effective_ts == 4


def test_too_late_answers_are_ignored():
    sm = StateMachine(Policy(n=2, m=2, change_n=2, change_m=2))
    sm.feed(5, [ob("a", 3), ob("b", 4)])
    out = sm.feed(6, [ob("old", 1, False)])
    assert transitions(out) == [] and "late" in out[-1].reason


def test_hold_time_and_stricter_change():
    sm = StateMachine(Policy(n=2, m=3, change_n=3, change_m=3, min_hold_s=1.5))
    assert transitions(sm.feed(1, [ob("a", 0), ob("b", 1)])) == []  # span 1 s < 1.5
    assert transitions(sm.feed(2, [ob("c", 2)])) == [("established", True)]
    assert transitions(sm.feed(4, [ob("d", 3, False), ob("e", 4, False)])) == []
    assert transitions(sm.feed(5, [ob("f", 5, False)])) == [("changed", False)]


def test_trackers_are_bounded():
    sm = StateMachine(Policy())
    sm.feed(1, [ob(f"o{i}", 0, entity=f"item{i}") for i in range(MAX_TRACKERS + 10)])
    assert len(sm.trackers) == MAX_TRACKERS


def test_bad_policies_are_refused():
    with pytest.raises(ValueError):
        Policy(n=4, m=3)
    with pytest.raises(GraphError, match="n <= m"):
        compile_graph(parse_graph({"nodes": [{"id": "s", "type": "logic.stabilize_state",
                                              "params": {"n": 5, "m": 2}}]}), default_registry)


# --- nodes ---------------------------------------------------------------------------------


def test_state_events_name_the_transition_and_filter_by_value():
    sm = StateMachine(Policy())
    ups = sm.feed(2, [ob("a", 0, False), ob("b", 1, False)]) + \
        sm.feed(5, [ob("c", 4), ob("d", 5)])
    batch = StateBatch(tuple(ups))
    out, _ = run("logic.state_events", {"states": batch}, {"name": "lid"})
    kinds = [(e.category, e.evidence["to"]) for e in out["events"]]
    assert kinds == [(EventCategory.STATE_ESTABLISHED, False), (EventCategory.STATE_CHANGED, True)]
    closing = out["events"][1]
    assert closing.ts == 4 and closing.camera_id == "cam0" and closing.track_id == "item"
    assert closing.subject == "state:lid_closed" and closing.observed_action == "lid"
    assert closing.evidence["confirmation_delay_s"] == 1 and closing.evidence["synthetic"]
    only, _ = run("logic.state_events", {"states": batch},
                  {"emit": ["changed"], "changed_to": ["true"]})
    assert [e.category for e in only["events"]] == [EventCategory.STATE_CHANGED]
    again, _ = run("logic.state_events", {"states": batch}, {"name": "lid"})
    assert [e.event_id for e in again["events"]] == [e.event_id for e in out["events"]]


def test_stabilize_node_runs_without_input_so_expiry_fires():
    spec = default_registry.get("logic.stabilize_state")
    params = spec.params.model_validate({"expire_s": 5})
    state = spec.state_factory(params)
    run("logic.stabilize_state", {"observations": ObservationBatch((ob("a", 0), ob("b", 1)))},
        {"expire_s": 5}, state=state, tick_ts=2)
    out, _ = run("logic.stabilize_state", {"observations": None}, {"expire_s": 5}, state=state,
                 tick_ts=7)
    assert [u.transition for u in out["states"]] == [Transition.EXPIRED]
    view = spec.view(state, params)
    assert view["states"][0]["known"] is False and view["states"][0]["decisions"]


def event(ts: float, **kw) -> Event:
    return Event(EventCategory.ZONE_EXITED, ts, "cam0", subject="object:mug", track_id="7",
                 zone_id="station", **kw)


def test_evidence_window_records_frames_regions_session_and_ids():
    clip = dataclasses.replace(grid_clip(0, 30), session="sess-1")
    trigger = event(1.0, cycle_id="cyc", evidence={"inspection_id": "insp-1"})
    params = {"monitor_id": "lid", "where": {"categories": ["zone_exited"]}, "entity": "track",
              "entity_id": "mug", "frames": 2, "span_s": 0.5, "delay_s": 0.2,
              "x": 0.5, "width": 0.5}
    out, ctx = run("select.evidence_window", {"events": [trigger], "clip": clip}, params,
                   services=Services(station_id="st", graph_hash="g"))
    item = out["evidence"].items[0]
    assert item.entity_id == "mug:object:mug#7" and item.monitor_id == "lid"
    assert item.cycle_id == "cyc" and item.inspection_id == "insp-1"
    assert item.trigger_event_id == trigger.event_id and item.source_session == "sess-1"
    assert [f.ts for f in item.frames] == [1.2, 1.7] and item.t_start == 1.2
    assert item.frames[0].region == (0.5, 0.0, 0.5, 1.0) and len(item.images) == 2
    assert item.provenance.graph_hash == "g" and item.provenance.policy_version
    # the same event again takes no second piece of evidence
    with pytest.raises(NodeSkip):
        run("select.evidence_window", {"events": [trigger], "clip": clip}, params,
            state=ctx.state)


def test_evidence_waits_for_its_frames_and_a_reconnect_drops_it():
    params = {"where": {"categories": ["zone_exited"]}, "delay_s": 1.0}
    spec = default_registry.get("select.evidence_window")
    state = spec.state_factory(spec.params.model_validate(params))
    with pytest.raises(NodeSkip):
        run("select.evidence_window", {"events": [event(2.5)], "clip": grid_clip(0, 30)},
            params, state=state)
    assert len(state.waiting) == 1
    reconnected = dataclasses.replace(grid_clip(10, 40), session="new")
    with pytest.raises(NodeSkip):
        run("select.evidence_window", {"events": [], "clip": reconnected}, params, state=state)
    assert state.waiting == [] and state.dropped == 1


def test_interval_evidence_keeps_only_the_newest_waiting():
    params = {"trigger": "interval", "every_s": 0.5}
    spec = default_registry.get("select.evidence_window")
    state = spec.state_factory(spec.params.model_validate(params))
    state.ready = [object()]  # an older piece not yet sent (as if the model were busy)
    out, _ = run("select.evidence_window", {"clip": grid_clip(0, 30)}, params, state=state)
    assert out["evidence"].items[0].t_end == pytest.approx(2.9) and state.dropped == 1
    with pytest.raises(NodeSkip):  # not due again until 0.5 s later
        run("select.evidence_window", {"clip": grid_clip(0, 31)}, params, state=state)


def test_evidence_settings_that_need_wires_are_checked():
    with pytest.raises(GraphError, match="events input"):
        compile_graph(parse_graph({"nodes": [
            {"id": "w", "type": "input.window"}, {"id": "e", "type": "select.evidence_window"}],
            "edges": [{"source": "w", "source_port": "clip", "target": "e",
                       "target_port": "clip"}]}), default_registry)
    with pytest.raises(GraphError, match="interval"):
        compile_graph(parse_graph({"nodes": [{"id": "e", "type": "select.evidence_window",
                                              "params": {"trigger": "interval",
                                                         "entity": "track"}}]}),
                      default_registry)


def evidence_batch() -> EvidenceBatch:
    out, _ = run("select.evidence_window", {"events": [event(1.0)], "clip": grid_clip(0, 30)},
                 {"where": {"categories": ["zone_exited"]}, "delay_s": 0.2})
    return out["evidence"]


def test_observe_adds_the_answer_format_and_keeps_lineage(vision):
    batch = evidence_batch()
    out, _ = run("inference.observe", {"evidence": batch},
                 {"predicate": "lid_closed", "question": "Is the lid closed?"})
    p = out["predictions"].items[0]
    question = vision.calls[0][1]
    assert question.startswith("Is the lid closed?") and "yes or no" in question
    assert "unknown" in question
    for banned in ("time", "confidence", "probability", "id"):
        assert banned not in question.lower().replace("lid", "")
    assert p.raw_text == "yes" and p.model_id == "fake-vlm" and p.evidence.images == ()
    assert p.evidence.evidence_id == batch.items[0].evidence_id
    assert p.answer_schema == "yes_no@1" and p.prompt_version and p.predicate == "lid_closed"


def test_observe_failure_becomes_a_failed_observation(vision, monkeypatch):
    def broken(image, question, timeout_s, more=()):
        raise RuntimeError("GPU out of memory")

    monkeypatch.setattr(vision, "ask", broken)
    preds, _ = run("inference.observe", {"evidence": evidence_batch()}, {})
    obs, _ = run("logic.validate_observations", {"predictions": preds["predictions"]})
    o = obs["observations"].items[0]
    assert o.validity is Validity.FAILED and o.value is None and "out of memory" in o.reason


def test_validated_observation_keeps_evidence_times_and_provenance(vision):
    vision.text = "The lid is"  # cut off
    batch = evidence_batch()
    preds, _ = run("inference.observe", {"evidence": batch}, {"predicate": "lid_closed"})
    obs, _ = run("logic.validate_observations", {"predictions": preds["predictions"]})
    o = obs["observations"].items[0]
    ev = batch.items[0]
    assert o.validity is Validity.INVALID and o.value is None
    assert (o.t_start, o.t_end) == (ev.t_start, ev.t_end) and o.evidence_ids == (ev.evidence_id,)
    assert o.frames == ev.frames and o.provenance.model_id == "fake-vlm"
    assert o.provenance.answer_schema == "yes_no@1"


def test_answers_adapter_feeds_old_ask_image_answers_into_states():
    trigger = event(1.0)
    answers = [Answer(trigger, 1.5, "q", "Yes it is", "m", 0.4),
               Answer(trigger, 2.5, "q", "", "m", None, "timeout")]
    out, _ = run("logic.answers_to_observations", {"answers": answers},
                 {"monitor_id": "lid", "predicate": "lid_closed", "entity": "track"})
    a, b = out["observations"].items
    assert a.value is True and a.entity_id == "item:object:mug#7" and a.t_start == 1.5
    assert b.validity is Validity.FAILED and b.reason == "timeout"


# --- whole pipeline ----------------------------------------------------------------------


def test_replayed_lid_fixture_gives_one_closing_event():
    graph = {"nodes": [{"id": "rec", "type": "input.observations"},
                       {"id": "confirm", "type": "logic.stabilize_state"},
                       {"id": "events", "type": "logic.state_events",
                        "params": {"name": "lid"}}],
             "edges": [{"source": "rec", "source_port": "observations", "target": "confirm",
                        "target_port": "observations"},
                       {"source": "confirm", "source_port": "states", "target": "events",
                        "target_port": "states"}]}
    seen: list[Event] = []
    replay(compile_graph(parse_graph(graph), default_registry),
           load_observations(FIXTURES / "lid-one-camera.jsonl").observations,
           on_tick=lambda r: seen.extend(r.outputs.get("events", {}).get("events") or []))
    summary = [(e.category.value, e.evidence["to"], e.ts) for e in seen]
    assert summary == [("state_established", True, 0.0), ("state_changed", False, 4.0),
                       ("state_changed", True, 12.0)]
    assert all(e.evidence["synthetic"] for e in seen)


def test_example_graph_runs_end_to_end_with_a_fake_model(vision):
    raw = json.loads((REPO / "configs" / "graphs" / "lid-one-camera.json").read_text("utf-8"))
    compiled = compile_graph(parse_graph(raw), default_registry)
    buffer = FrameBuffer("cam0", max_seconds=4.0)
    engine = Engine(compiled, Services(frames={"cam0": buffer}), ExecutionMode.PREVIEW)
    seen: list[Event] = []
    for k in range(80):  # 8 s at 10 fps
        buffer.append(Frame("cam0", k, k / 10, np.zeros((40, 40, 3), np.uint8)))
        if k % 5 == 4:
            result = engine.tick(k / 10)
            seen.extend(result.outputs.get("lid-events", {}).get("events") or [])
            assert result.runs["manager"].status is NodeStatus.PREVIEW_BLOCKED
    assert [e.category for e in seen] == [EventCategory.STATE_ESTABLISHED]
    assert seen[0].evidence["to"] is True and vision.calls


def test_existing_answer_events_unchanged_beside_observe():
    a = Answer(event(1.0), 1.5, "q", "Yes", "m", 0.2)
    out, _ = run("logic.answer_events", {"answers": [a]}, {})
    assert out["events"][0].category is EventCategory.STATE_CHECKED
    assert out["events"][0].evidence["read_as"] == "yes"



def test_pack_provenance_reaches_the_evidence():
    from app.platform.graph import GraphSpec
    from app.platform.packs import add_pack, load_packs

    packs = load_packs(REPO / "configs" / "packs")
    graph, _ = add_pack(GraphSpec(nodes=[]), packs["condition-single-camera"], "lid")
    compiled = compile_graph(graph, default_registry)
    engine = Engine(compiled, Services())
    assert engine.services.node_packs["lid-evidence"] == "condition-single-camera@1"
    services = dataclasses.replace(engine.services, node_packs={"n": "condition-single-camera@1"})
    out, _ = run("select.evidence_window", {"clip": grid_clip(0, 30)},
                 {"trigger": "interval"}, services=services)  # run() names the node "n"
    assert out["evidence"].items[0].provenance.pack == "condition-single-camera@1"
