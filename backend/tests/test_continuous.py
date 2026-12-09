"""Continuous observation, task blocks, raw prompt and occurrences (Part 2, C1-C5, C7).

Synthetic frames, synthetic observations and a fake vision model: logic only, never model
accuracy."""

import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import pytest
from nodes.test_video_nodes import run

import app.models.cache as model_cache
import app.nodes  # noqa: F401 - registers built-in nodes
import app.nodes.ask as ask_nodes
from app.logic.occurrence import (
    FinalizerPolicy,
    OccurrenceFinalizer,
    OccurrenceTracker,
    TrackerPolicy,
)
from app.logic.schema_lite import check_schema, lookup, validate
from app.models.catalog import default_catalog
from app.models.vlm import Reply
from app.models.vlm_tasks import (
    ActionTask,
    ConditionTask,
    MeasureTask,
    StateTask,
    evidence_problem,
    prompt,
    task_version,
)
from app.platform.context import ExecutionMode, NodeContext, NodeSkip, Services
from app.platform.engine import Engine
from app.platform.graph import GraphError, compile_graph, parse_graph
from app.platform.observations import (
    NO_ACTION,
    EvidenceBatch,
    FrameRef,
    Observation,
    OccurrenceStatus,
    Validity,
    ValueType,
    frame_id_for,
)
from app.platform.registry import default_registry
from app.platform.types import Clip, EventCategory, Frame
from app.runtime.frame_buffer import FrameBuffer

S = OccurrenceStatus


class Vision:
    model_id = "fake-vlm"

    def __init__(self, text="yes") -> None:
        self.text, self.calls, self.truncate = text, [], False

    def ask(self, image, question, timeout_s, more=(), max_tokens=24):
        self.calls.append((question, 1 + len(more), max_tokens))
        text = self.text(len(self.calls)) if callable(self.text) else self.text
        return Reply(text, self.model_id, 0.05, self.truncate)


@pytest.fixture
def vision(monkeypatch):
    fake = Vision()
    models = dict(default_catalog._entries["ask_image"])
    for model_id, entry in models.items():
        models[model_id] = dataclasses.replace(entry, build=lambda params, v=fake: v)
    monkeypatch.setitem(default_catalog._entries, "ask_image", models)
    return fake


def step(params, clip_, state, services=None, ts=0.0) -> dict:
    try:
        out, _ = run("select.continuous_window", {"clip": clip_}, params, state=state,
                     services=services, tick_ts=ts)
    except NodeSkip:
        return {}
    return out


def clip(first: int, count: int, fps: float = 10.0, session: str = "s1") -> Clip:
    frames = np.zeros((count, 24, 32, 3), np.uint8)
    return Clip("cam0", frames, (np.arange(first, first + count) / fps).astype(np.float64),
                session=session)


# --- C1 contracts --------------------------------------------------------------------------


def test_task_versions_follow_definitions_and_prompts_ask_no_ids_or_times():
    a, b = ActionTask(), ActionTask(ambiguity="Say nothing when unsure.")
    assert task_version(a) != task_version(b) and task_version(a).startswith("action:task@")
    for task in (ConditionTask(), StateTask(), ActionTask(), MeasureTask()):
        text = prompt(task, 6, 1).lower().replace("no times, ids or confidence.", "")
        assert "unknown" in text
        for banned in ("timestamp", "confidence", "probability", "occurrence"):
            assert banned not in text
    assert "pictures 1-1 are only context" in prompt(ActionTask(), 6, 1).lower()


def test_one_picture_cannot_show_an_action():
    assert evidence_problem(ActionTask(), 1) is not None
    assert evidence_problem(ConditionTask(), 1) is None


def test_frame_ids_name_the_captured_frame():
    a = FrameRef("cam0", "s1", 1.25, (0, 0, 1, 1))
    b = FrameRef("cam0", "s1", 1.25, (0.5, 0, 0.5, 1))  # another crop of the same frame
    assert a.id == b.id == frame_id_for("cam0", "s1", 1.25)
    assert a.id != FrameRef("cam0", "s2", 1.25, (0, 0, 1, 1)).id
    assert FrameRef.from_dict(a.to_dict()) == a


def obs(oid, value, phase, frames, *, request=None, window=None, t=None, session="s1",
        camera="cam0", validity=Validity.VALID, entity="station", synthetic=True):
    refs = tuple(FrameRef(camera, session, f / 10, (0, 0, 1, 1)) for f in frames)
    ts = [f / 10 for f in frames] or list(t or (0.0, 1.0))
    return Observation(
        observation_id=oid, request_id=request or oid, monitor_id="out", station_id="st",
        entity_id=entity, camera_id=camera, source_session=session, predicate="actions",
        value=value if validity is Validity.VALID else None, value_type=ValueType.ACTION,
        validity=validity, t_start=min(ts), t_end=max(ts), completed_ts=max(ts) + 1,
        evidence_ids=(window or oid,), frames=refs,
        phase=phase if validity is Validity.VALID and value != NO_ACTION else None,
        window_id=window or oid, synthetic=synthetic)


def test_phase_only_on_action_observations():
    with pytest.raises(ValueError, match="phase"):
        Observation(observation_id="o", request_id="r", monitor_id="m", station_id="s",
                    entity_id="e", camera_id="c", source_session="", predicate="p",
                    value=True, value_type=ValueType.BOOL, validity=Validity.VALID,
                    t_start=0, t_end=1, completed_ts=1, phase="completed")
    o = obs("o", "release", "completed", [10, 11])
    assert Observation.from_dict(json.loads(json.dumps(o.to_dict()))) == o


# --- C2 continuous windows -----------------------------------------------------------------


WINDOW = {"window_s": 2.0, "stride_s": 1.0, "frames": 4, "min_frames": 3}


def test_windows_every_stride_overlap_and_share_frame_ids():
    spec = default_registry.get("select.continuous_window")
    params = spec.params.model_validate(WINDOW)
    state = spec.state_factory(params)
    items = []
    for end in range(30, 70, 10):  # ticks at 3 s .. 6 s, 10 fps
        try:
            out, _ = run("select.continuous_window", {"clip": clip(end - 30, 30)}, WINDOW,
                         state=state, tick_ts=end / 10)
        except NodeSkip:
            continue
        items.extend(out["evidence"].items)
    starts = [round(i.frames[0].ts, 1) for i in items]
    assert starts == sorted(starts) and len(items) >= 3
    assert all(len(i.frames) == 5 and i.window_id and i.available > 0.9 for i in items)
    shared = set(items[0].frame_ids) & set(items[1].frame_ids)
    assert shared  # overlapping windows hold the very same frames
    assert len({i.window_id for i in items}) == len(items)


def test_too_few_frames_becomes_a_coverage_gap():
    sparse = Clip("cam0", np.zeros((2, 8, 8, 3), np.uint8), np.array([0.0, 2.0]),
                  session="s1")
    out, _ = run("select.continuous_window", {"clip": sparse}, WINDOW, tick_ts=2.0)
    [gap] = out["events"]
    assert gap.category is EventCategory.COVERAGE_GAP and "too few frames" in gap.evidence["reason"]
    assert gap.evidence["seconds"] == 1.0 and "evidence" not in out


def test_live_keeps_the_newest_and_reports_the_rest():
    spec = default_registry.get("select.continuous_window")
    params = spec.params.model_validate(WINDOW)
    state = spec.state_factory(params)
    run("select.continuous_window", {"clip": clip(0, 30)}, WINDOW, state=state, tick_ts=3.0)
    out, _ = run("select.continuous_window", {"clip": clip(0, 60)}, WINDOW, state=state,
                 tick_ts=6.0)  # a slow tick: windows 1, 2 and 3 are due at once
    reasons = [e.evidence["reason"] for e in out.get("events", [])]
    assert reasons == ["live: replaced by a newer window"] * 2
    assert out["evidence"].items[0].t_end == pytest.approx(5.0)


def test_complete_waits_for_the_model_and_reports_a_full_queue():
    params = {**WINDOW, "policy": "complete", "max_queue": 2}
    busy = Services(async_load=lambda: 5)
    spec = default_registry.get("select.continuous_window")
    state = spec.state_factory(spec.params.model_validate(params))
    step(params, clip(0, 30), state, busy, 3.0)
    out = step(params, clip(0, 60), state, busy, 6.0)
    assert "evidence" not in out  # the model is busy: nothing sent
    assert {e.evidence["reason"] for e in out["events"]} == {
        "complete: queue full (model too slow)"}
    assert len(state.queue) == 2
    free = Services(async_load=lambda: 0)
    sent = step(params, clip(1, 60), state, free, 6.1)
    assert sent["evidence"].items[0].t_start < state.queue[0].t_start  # in order


def test_a_reconnect_drops_waiting_windows_with_a_reason():
    params = {**WINDOW, "policy": "complete"}
    spec = default_registry.get("select.continuous_window")
    state = spec.state_factory(spec.params.model_validate(params))
    step(params, clip(0, 30), state, Services(async_load=lambda: 9), 3.0)
    step(params, clip(0, 60), state, Services(async_load=lambda: 9), 6.0)
    waiting = len(state.queue)
    out = step(params, clip(70, 30, session="s2"), state, Services(async_load=lambda: 9), 10.0)
    restarted = [e for e in out["events"] if e.evidence["reason"] == "source restarted"]
    assert waiting and len(restarted) == waiting
    assert all(i.source_session == "s2" for i in state.queue)


def test_window_settings_are_checked():
    with pytest.raises(GraphError, match="stride_s"):
        compile_graph(parse_graph({"nodes": [{"id": "w", "type": "select.continuous_window",
                                              "params": {"window_s": 1, "stride_s": 2}}]}),
                      default_registry)


# --- C3 task blocks ------------------------------------------------------------------------


def windows(n_frames=6) -> EvidenceBatch:
    out, _ = run("select.continuous_window", {"clip": clip(0, 40)},
                 {**WINDOW, "frames": n_frames, "min_frames": 1}, tick_ts=4.0)
    return out["evidence"]


def validated(block: str, params: dict, batch: EvidenceBatch) -> list[Observation]:
    preds, _ = run(block, {"evidence": batch}, params)
    out, _ = run("logic.validate_observations", {"predictions": preds["predictions"]})
    return list(out["observations"].items)


def test_check_condition_still_reads_through_validate_answers(vision):
    vision.text = "Yes."
    [o] = validated("inference.check_condition", {"name": "lid_closed"}, windows())
    assert o.value is True and o.provenance.task_version.startswith("condition:lid_closed@")
    assert o.prompt and o.raw == "Yes."


def test_observe_actions_maps_pictures_to_frames_and_times(vision):
    vision.text = json.dumps({"actions": [
        {"action": "release", "phase": "completed", "pictures": [3, 4]},
        {"action": "release", "phase": "started", "pictures": [6]}]})
    batch = windows()
    found = validated("inference.observe_actions", {}, batch)
    ev = batch.items[0]
    assert [(o.value, o.phase) for o in found] == [("release", "completed"), ("release", "started")]
    assert found[0].frames == ev.frames[2:4] and found[0].t_start == ev.frames[2].ts
    assert vision.calls[-1][2] == 256 and vision.calls[-1][1] == len(ev.frames)
    vision.text = '{"actions": []}'
    [none] = validated("inference.observe_actions", {}, batch)
    assert none.value == NO_ACTION and none.phase is None


@pytest.mark.parametrize("answer, reason", [
    ("release happened", "not JSON"),
    ('{"actions": [{"action": "steal", "phase": "completed"}]}', "unknown action"),
    ('{"actions": [{"action": "release", "phase": "done"}]}', "phase"),
    ('{"actions": [{"action": "release", "phase": "completed", "pictures": [9]}]}', "pictures"),
    ('{"actions": [], "count": 1}', "exactly"),
])
def test_off_format_action_answers_stay_invalid(vision, answer, reason):
    vision.text = answer
    [o] = validated("inference.observe_actions", {}, windows())
    assert o.validity is Validity.INVALID and reason in o.reason and o.value is None


def test_truncated_and_failed_answers(vision, monkeypatch):
    vision.text, vision.truncate = '{"actions": [{"action": "rel', True
    [o] = validated("inference.observe_actions", {}, windows())
    assert o.validity is Validity.INVALID and "cut off" in o.reason

    def broken(*a, **k):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(vision, "ask", broken)
    [f] = validated("inference.check_condition", {}, windows())
    assert f.validity is Validity.FAILED and "crashed" in f.reason


def test_an_action_block_refuses_a_single_picture(vision):
    [o] = validated("inference.observe_actions", {}, windows(n_frames=1))
    assert o.validity is Validity.FAILED and "at least 3 pictures" in o.reason
    assert vision.calls == []  # the model was never asked


# --- Vision task: fixed answer contracts ------------------------------------------------------


def task_run(params: dict, n_frames=6) -> list[Observation]:
    out, _ = run("inference.vision_task", {"evidence": windows(n_frames)}, params)
    return list(out["observations"].items)


def test_vision_task_yes_no_is_true_or_false_with_its_contract(vision):
    vision.text = "Yes."
    [o] = task_run({"thing": "The man has left the station.", "name": "left_station"})
    assert o.value is True and o.value_type is ValueType.BOOL
    assert o.provenance.answer_schema == "yes_no@1"
    assert o.provenance.task_version.startswith("condition:left_station@")
    assert "The man has left the station." in o.prompt and vision.calls[-1][2] == 8
    vision.text = "no"
    [f] = task_run({"thing": "The man has left the station."})
    assert f.value is False and f.validity is Validity.VALID
    vision.text = "Probably yes, he walked off."
    [bad] = task_run({})
    assert bad.validity is Validity.INVALID and bad.value is None  # never read as true


def test_vision_task_state_is_one_of_the_states(vision):
    params = {"task": "state", "thing": "the lid", "states": ["open", "closed"], "name": "lid"}
    vision.text = "closed"
    [s] = task_run(params)
    assert s.value == "closed" and s.value_type is ValueType.CHOICE
    assert s.provenance.answer_schema == "state@1"
    assert "Which state is the lid in?" in s.prompt
    vision.text = "ajar"
    [bad] = task_run(params)
    assert bad.validity is Validity.INVALID and bad.value is None


@pytest.mark.parametrize("answer, value, validity, reason", [
    ("3", 3.0, Validity.VALID, ""),
    ("0", 0.0, Validity.VALID, ""),
    ("3.0", 3.0, Validity.VALID, ""),
    ("three", 3.0, Validity.VALID, ""),
    ("2.5", None, Validity.INVALID, "whole"),
    ("1.00000000000000001", None, Validity.INVALID, "whole"),  # never rounded to 1
    ("1e2", None, Validity.INVALID, ""),
    ("1234567890", None, Validity.INVALID, "whole"),  # past nine digits a float is not exact
    ("-1", None, Validity.INVALID, "outside"),
    ("unknown", None, Validity.UNOBSERVABLE, ""),  # unknown is not zero
])
def test_vision_task_count_is_a_whole_number(vision, answer, value, validity, reason):
    vision.text = answer
    [c] = task_run({"task": "count", "thing": "people at the station", "name": "people"})
    assert (c.value, c.validity) == (value, validity) and reason in c.reason
    assert c.value_type is ValueType.NUMBER and c.provenance.answer_schema == "count@1"
    assert "Count: people at the station (at least 0)." in c.prompt
    assert "whole number" in c.prompt


RELEASE = {"task": "actions", "name": "release",
           "thing": "A worker puts an item into the finished-output area.",
           "done_when": "The item rests in the area and the hand has let go."}


def test_vision_task_actions_cite_pictures_and_feed_occurrences(vision):
    vision.text = json.dumps({"actions": [
        {"action": "release", "phase": "completed", "pictures": [3, 4]}]})
    batch = windows()
    out, _ = run("inference.vision_task", {"evidence": batch}, RELEASE)
    [o] = out["observations"].items
    ev = batch.items[0]
    assert (o.predicate, o.value, o.phase) == ("release", "release", "completed")
    assert o.value_type is ValueType.ACTION and o.provenance.answer_schema == "actions@1"
    assert o.frames == ev.frames[2:4] and o.t_start == ev.frames[2].ts
    assert "Completed when: The item rests" in o.prompt and vision.calls[-1][2] == 256
    vision.text = '{"actions": []}'
    [none] = task_run(RELEASE)
    assert none.value == NO_ACTION and none.phase is None
    [one] = task_run(RELEASE, n_frames=1)  # one picture cannot show an action
    assert one.validity is Validity.FAILED and "at least 3 pictures" in one.reason


def test_vision_task_reports_failures_as_failed_never_as_values(vision, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(vision, "ask", broken)
    [f] = task_run({"task": "count", "thing": "items"})
    assert f.validity is Validity.FAILED and "crashed" in f.reason and f.value is None
    # a job that timed out or was refused (full queue) is reported the same way
    spec = default_registry.get("inference.vision_task")
    params = spec.params(task="state", thing="the lid", states=["open", "closed"])
    ctx = NodeContext("n", 1.0, ExecutionMode.DEPLOYED, Services(), None)
    report = spec.asynchronous.on_failure(ctx, {"evidence": windows()}, params, "timed out")
    [t] = report["observations"].items
    assert t.validity is Validity.FAILED and t.reason == "timed out" and t.value is None
    assert t.provenance.answer_schema == "state@1"


@pytest.mark.parametrize("params, problem", [
    ({"task": "state", "states": ["open"]}, "at least two states"),
    ({"task": "state", "states": ["open", "Open"]}, "different"),
    ({"task": "state", "states": ["open", "unknown"]}, "reserved"),
    ({"name": "bad name!"}, None),
    ({"thing": ""}, "at least 1 character"),
    ({"task": "count", "thing": "   "}, "what to look for"),
    ({"task": "state", "states": ["clear", "unclear"]}, "reserved"),
])
def test_vision_task_settings_are_checked(params, problem):
    with pytest.raises(ValueError, match=problem):
        default_registry.get("inference.vision_task").params(**params)


def test_task_versions_ignore_fields_added_later():
    # versions of tasks saved before subject / whole keep their id
    assert task_version(StateTask()) == "state:task@e510bfd4ad50"
    assert task_version(MeasureTask()) == "measure:task@d6846a48ec0d"
    assert task_version(StateTask(subject="the lid")) != task_version(StateTask())
    assert task_version(MeasureTask(whole=True)) != task_version(MeasureTask())
    # an older measure keeps its exact wording, also without a unit
    assert "Measure: Items (, at least 0). Answer with one number only." in prompt(
        MeasureTask(quantity="Items", unit=""), 1)


def test_every_block_shares_one_loaded_model(monkeypatch):
    built = []

    class Model:
        model_id = "one"

        def __init__(self, device="auto"):
            built.append(device)

        def ask(self, image, question, timeout_s, more=(), max_tokens=24):
            return Reply("yes", "one", 0.0)

    monkeypatch.setattr(ask_nodes, "TransformersQwen", Model)
    monkeypatch.setattr(model_cache, "_cache", {})
    batch = windows()
    for block in ("inference.check_condition", "inference.observe_actions",
                  "inference.vision_task",
                  "inference.observe", "inference.raw_prompt"):
        run(block, {"evidence": batch}, {})
    assert built == ["auto"]


# --- C4 raw prompt and mapping -------------------------------------------------------------


def test_schema_subset_refuses_what_it_cannot_check():
    with pytest.raises(ValueError, match="unsupported"):
        check_schema({"type": "string", "pattern": "^a"})
    with pytest.raises(ValueError, match="required"):
        check_schema({"type": "object", "properties": {}, "required": ["x"]})
    schema = {"type": "object", "properties": {"n": {"type": "integer", "maximum": 3}},
              "required": ["n"], "additionalProperties": False}
    assert validate(schema, {"n": 2}) == []
    assert set(validate(schema, {"n": 5, "x": 1})) == {"$.n: above 3", "$.x: not allowed"}
    assert validate(schema, {"n": True}) == ["$.n: expected integer"]
    assert lookup({"a": {"b": [7]}}, "a.b.0") == (True, 7)


def raw(vision, text, params, truncate=False):
    vision.text, vision.truncate = text, truncate
    out, _ = run("inference.raw_prompt", {"evidence": windows()}, params)
    return out["raw_results"]


def test_free_text_is_kept_and_never_mapped(vision):
    results = raw(vision, "The worker puts a box down.", {"mode": "text"})
    [r] = results.items
    assert r.validity is Validity.VALID and r.parsed is None and r.status == "completed"
    out, _ = run("logic.map_observation", {"raw_results": results}, {})
    [o] = out["observations"].items
    assert o.validity is Validity.INVALID and "free text" in o.reason


def test_json_answers_map_explicitly_or_stay_invalid(vision):
    params = {"mode": "json"}
    out, _ = run("logic.map_observation",
                 {"raw_results": raw(vision, '```json\n{"sealed": true}\n```', params)}, {})
    [o] = out["observations"].items
    assert (o.predicate, o.value, o.value_type) == ("package_sealed", True, ValueType.BOOL)
    assert o.raw and "schema" in o.prompt
    for text, truncate, validity in (('{"sealed": "yes"}', False, Validity.INVALID),
                                     ('{"seal', True, Validity.INVALID),
                                     ("not json", False, Validity.INVALID)):
        mapped, _ = run("logic.map_observation",
                        {"raw_results": raw(vision, text, params, truncate)}, {})
        assert mapped["observations"].items[0].validity is validity
    nullable = {"mode": "json", "json_schema": {"type": "object", "properties": {
        "sealed": {"enum": [True, False, None]}}}}
    nulled, _ = run("logic.map_observation",
                    {"raw_results": raw(vision, '{"sealed": null}', nullable)}, {})
    assert nulled["observations"].items[0].validity is Validity.UNOBSERVABLE
    missing, _ = run("logic.map_observation",
                     {"raw_results": raw(vision, "{}", nullable)}, {})
    assert "missing" in missing["observations"].items[0].reason


def test_raw_prompt_refuses_an_unsupported_schema():
    with pytest.raises(GraphError, match="unsupported"):
        compile_graph(parse_graph({"nodes": [{"id": "r", "type": "inference.raw_prompt",
                                              "params": {"json_schema": {"$ref": "#/x"}}}]}),
                      default_registry)


# --- C5 occurrences ------------------------------------------------------------------------


def track(batches, *, confirm_n=2, settle_s=3.0, join_s=0.5, cameras=1):
    tracker = OccurrenceTracker(TrackerPolicy(join_s=join_s, expire_s=10, memory_s=30))
    final = OccurrenceFinalizer(FinalizerPolicy(confirm_n=confirm_n, settle_s=settle_s,
                                                confirm_cameras=cameras))
    decided = []
    t = 0.0
    for t, batch in batches:
        decided += final.feed(t, tracker.feed(t, batch))
    for k in range(1, 40):  # let everything settle or expire
        decided += final.feed(t + k, tracker.feed(t + k, []))
    return [(d.update.status, d.update.occurrence_id) for d in decided], tracker, decided


def test_one_release_in_three_overlapping_windows_counts_once():
    batches = [(2, [obs("a", "release", "completed", [10, 11], window="w1")]),
               (3, [obs("b", "release", "completed", [11, 12], window="w2")]),
               (4, [obs("c", "release", "completed", [11], window="w3")])]
    out, _, decided = track(batches)
    assert [s for s, _ in out] == [S.CONFIRMED]
    assert decided[0].update.completed_windows == 2  # w3 cited only frames seen before


def test_two_quick_releases_stay_two():
    one_answer = [obs("a1", "release", "completed", [10], request="r1", window="w1"),
                  obs("a2", "release", "completed", [14], request="r1", window="w1")]
    out, _, _ = track([(2, one_answer)], confirm_n=1)
    assert [s for s, _ in out] == [S.CONFIRMED, S.CONFIRMED]
    apart = [(2, [obs("x", "release", "completed", [10], window="w1")]),
             (4, [obs("y", "release", "completed", [30], window="w3")])]
    out, _, _ = track(apart, confirm_n=1)
    assert len(out) == 2


def test_repeats_and_duplicate_evidence_never_add():
    same = obs("a", "release", "completed", [10, 11], window="w1")
    again = obs("a-resend", "release", "completed", [10, 11], window="w1", request="r2")
    out, tracker, decided = track([(2, [same]), (3, [again]), (4, [same])])
    assert [s for s, _ in out] == [S.UNCERTAIN]  # one distinct confirmation of the two needed
    assert decided[0].update.completed_windows == 1


def test_a_late_repeat_after_confirmation_is_not_a_second_count():
    out, tracker, _ = track([(2, [obs("a", "release", "completed", [10], window="w1")]),
                             (3, [obs("b", "release", "completed", [10, 11], window="w2")]),
                             (12, [obs("c", "release", "completed", [11], window="w2b")])])
    assert [s for s, _ in out] == [S.CONFIRMED]


def test_ambiguous_association_stays_uncertain():
    batches = [(2, [obs("a", "release", "ongoing", [10], window="w1"),
                    obs("b", "release", "ongoing", [16], window="w1b", request="r9")]),
               (3, [obs("c", "release", "completed", [], t=(0.9, 1.7), window="w2")])]
    out, _, decided = track(batches, join_s=0.2)
    assert out and all(s in (S.UNCERTAIN, S.EXPIRED) for s, _ in out)
    assert any(d.update.ambiguous for d in decided)


def test_restart_interrupts_and_fences_old_frames():
    batches = [(2, [obs("a", "release", "started", [10], window="w1")]),
               (3, [obs("b", "release", "ongoing", [50], window="w9", session="s2")]),
               (4, [obs("late", "release", "completed", [11], window="w2", session="s1")])]
    out, tracker, _ = track(batches)
    assert (S.INTERRUPTED in [s for s, _ in out]) and tracker.fenced == 1


def test_out_of_order_answers_join_the_same_occurrence():
    out, _, _ = track([(3, [obs("b", "release", "completed", [11, 12], window="w2"),
                            obs("a", "release", "completed", [10, 11], window="w1")])])
    assert [s for s, _ in out] == [S.CONFIRMED]


def test_started_but_never_completed_is_reported():
    out, _, decided = track([(2, [obs("a", "release", "started", [10], window="w1")])])
    assert [s for s, _ in out] == [S.EXPIRED] and decided[0].reason == "never completed"


def test_handling_again_after_completion_is_a_new_action():
    batches = [(2, [obs("a", "release", "completed", [10], window="w1")]),
               (3, [obs("b", "release", "started", [13], window="w2")]),
               (4, [obs("c", "release", "completed", [14], window="w3")])]
    out, _, _ = track(batches, confirm_n=1)
    assert len([s for s, _ in out if s is S.CONFIRMED]) == 2


def test_finalize_node_emits_one_event_per_occurrence():
    graph = {"nodes": [{"id": "rec", "type": "input.observations"},
                       {"id": "track", "type": "logic.track_occurrences",
                        "params": {"report_s": 5}},
                       {"id": "final", "type": "logic.finalize_occurrences",
                        "params": {"confirm_n": 2, "settle_s": 2}}],
             "edges": [{"source": "rec", "source_port": "observations", "target": "track",
                        "target_port": "observations"},
                       {"source": "track", "source_port": "occurrences", "target": "final",
                        "target_port": "occurrences"}]}
    from app.runtime.replay import replay

    observations = [obs("a", "release", "completed", [10, 11], window="w1"),
                    obs("b", "release", "completed", [11, 12], window="w2"),
                    obs("n", NO_ACTION, None, [30, 31], window="w3")]
    seen: list = []

    def collect(result):
        seen.extend(result.outputs.get("final", {}).get("events") or [])
        seen.extend(result.outputs.get("track", {}).get("events") or [])

    replay(compile_graph(parse_graph(graph), default_registry), observations, tail_s=10,
           on_tick=collect)
    confirmed = [e for e in seen if e.category is EventCategory.OCCURRENCE_CONFIRMED]
    reports = [e for e in seen if e.category is EventCategory.COVERAGE_REPORT]
    assert len(confirmed) == 1 and confirmed[0].observed_action == "release"
    assert confirmed[0].evidence["reporting_delay_s"] is not None
    assert confirmed[0].evidence["synthetic"] is True
    assert reports and reports[0].evidence["windows"] == 3


@pytest.mark.parametrize("blocks", ["observe_actions", "vision_task"])
def test_video_run_is_repeatable_end_to_end(vision, blocks):
    def answers(n):
        return json.dumps({"actions": [{"action": "release", "phase": "completed",
                                        "pictures": [3, 4]}]}) if n in (3, 4) else \
            '{"actions": []}'

    vision.text = answers
    # Observe actions + Validate answers, or one Vision task (Actions) in their place
    reader = [{"id": "act", "type": "inference.observe_actions"},
              {"id": "val", "type": "logic.validate_observations"}] \
        if blocks == "observe_actions" else \
        [{"id": "val", "type": "inference.vision_task", "params": RELEASE}]
    wires = (("cw", "evidence", "act", "evidence"), ("act", "predictions", "val", "predictions")) \
        if blocks == "observe_actions" else (("cw", "evidence", "val", "evidence"),)
    graph = {"nodes": [
        {"id": "win", "type": "input.window", "params": {"camera_id": "cam0", "seconds": 3}},
        {"id": "cw", "type": "select.continuous_window", "params": {**WINDOW,
                                                                    "policy": "complete"}},
        *reader,
        {"id": "track", "type": "logic.track_occurrences"},
        {"id": "final", "type": "logic.finalize_occurrences",
         "params": {"confirm_n": 1, "settle_s": 1}}],
        "edges": [{"source": a, "source_port": sp, "target": b, "target_port": tp}
                  for a, sp, b, tp in (
            ("win", "clip", "cw", "clip"), *wires, ("val", "observations", "track",
                                                    "observations"),
            ("track", "occurrences", "final", "occurrences"))]}

    def once() -> list[str]:
        vision.calls.clear()
        buffer = FrameBuffer("cam0", max_seconds=4)
        engine = Engine(compile_graph(parse_graph(graph), default_registry),
                        Services(frames={"cam0": buffer}))
        ids = []
        for k in range(120):
            buffer.append(Frame("cam0", k, k / 10, np.zeros((24, 32, 3), np.uint8), "s1"))
            if k % 5 == 4:
                result = engine.tick(k / 10)
                ids += [e.event_id for e in result.outputs.get("final", {}).get("events") or []
                        if e.category is EventCategory.OCCURRENCE_CONFIRMED]
        return ids

    first = once()
    # calls 3 and 4 cite frames of different times: two releases, the same on either path
    assert len(first) == 2 and first == once()


# --- C7 runtime ----------------------------------------------------------------------------


def test_a_model_error_is_retried_once_then_reported(vision, monkeypatch):
    calls = []

    def flaky(image, question, timeout_s, more=(), max_tokens=24):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("server busy")
        return Reply("yes", "fake-vlm", 0.01)

    monkeypatch.setattr(vision, "ask", flaky)
    [o] = validated("inference.check_condition", {}, windows())
    assert o.value is True and len(calls) == 2
    calls.clear()

    def down(*a, **k):
        calls.append(1)
        raise RuntimeError("server down")

    monkeypatch.setattr(vision, "ask", down)
    [f] = validated("inference.check_condition", {"retries": 1}, windows())
    assert f.validity is Validity.FAILED and len(calls) == 2  # bounded: one retry


def test_bench_continuous_reports_latency_and_feasible_stride(vision, tmp_path, capsys):
    from videos import write_test_video

    from app.cli import main

    vision.text = '{"actions": []}'
    video = write_test_video(tmp_path / "v.avi", frames=300)
    assert main(["bench-continuous", "--video", str(video), "--window", "2", "--stride", "1",
                 "--frames", "4", "--max-windows", "5"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["windows"] >= 3 and report["latency_s_p50"] == 0.05
    assert report["keeps_up_at_this_stride"] is True and report["answers"] == {
        "valid": report["windows"]}


# --- C9 several cameras and procedures -----------------------------------------------------


def test_two_cameras_seeing_one_release_make_one_occurrence():
    cam0 = obs("a", "release", "completed", [10, 11], window="w0", camera="cam0", session="c0")
    cam1 = obs("b", "release", "completed", [12], window="w1", camera="cam1", session="c1")
    out, _, decided = track([(2, [cam0]), (3, [cam1])], confirm_n=2, cameras=2)
    assert [s for s, _ in out] == [S.CONFIRMED]
    assert set(decided[0].update.cameras) == {"cam0", "cam1"}
    alone, _, only = track([(2, [cam0])], confirm_n=1, cameras=2)
    assert [s for s, _ in alone] == [S.UNCERTAIN] and "1 of 2 cameras" in only[0].reason


def test_skew_beyond_the_join_window_keeps_cameras_apart():
    cam0 = obs("a", "release", "completed", [10], window="w0", camera="cam0", session="c0")
    late = obs("b", "release", "completed", [30], window="w1", camera="cam1", session="c1")
    out, _, _ = track([(2, [cam0]), (3, [late])], confirm_n=1, cameras=2, join_s=1.0)
    assert [s for s, _ in out] == [S.UNCERTAIN, S.UNCERTAIN]
    near, _, _ = track([(2, [cam0]), (3, [obs("c", "release", "completed", [18], window="w2",
                                               camera="cam1", session="c1")])],
                       confirm_n=1, cameras=2, join_s=1.0)
    assert [s for s, _ in near] == [S.CONFIRMED]  # 0.8 s apart: inside the join window


def test_observations_of_different_tasks_never_join():
    a = obs("a", "release", "completed", [10], window="w0")
    b = dataclasses.replace(obs("b", "release", "completed", [10], window="w1"),
                            provenance=dataclasses.replace(a.provenance, task_version="action:x@2"))
    out, _, _ = track([(2, [a, b])], confirm_n=1)
    assert len(out) == 2


def test_confirmed_actions_drive_a_procedure_and_gaps_make_steps_unverified():
    from app.logic.process import CycleManager, RecipeStep
    from app.platform.types import Event, VerificationStatus

    def step(name, ts, kind=EventCategory.ACTION_STARTED):
        return Event(kind, ts, "cam0", observed_action=name)

    manager = CycleManager([RecipeStep("close-lid"), RecipeStep("release")], recipe_id="pack",
                           timeout_s=60, visibility_gaps=True)
    out = manager.feed(3, [step("close-lid", 1), step("release", 2),
                           step("release", 2.5, EventCategory.ACTION_COMPLETED)])
    done = [e for e in out if e.category is EventCategory.PRODUCT_COMPLETED]
    assert done[0].verification is VerificationStatus.VERIFIED
    gap = Event(EventCategory.COVERAGE_GAP, 4, "cam0", evidence={"seconds": 2.0})
    out = manager.feed(8, [gap, step("release", 7),
                           step("release", 7.5, EventCategory.ACTION_COMPLETED)])
    missing = [e for e in out if e.category is EventCategory.POSSIBLE_MISSING_STEP]
    assert missing[0].verification is VerificationStatus.INSUFFICIENT_EVIDENCE


def test_continuous_example_graphs_compile():
    from pathlib import Path

    for name in ("release-counter", "release-two-cameras", "release-procedure"):
        raw = json.loads((Path(__file__).resolve().parents[2] / "configs" / "graphs" /
                          f"{name}.json").read_text("utf-8"))
        compile_graph(parse_graph(raw), default_registry)


# --- wiring by answer contract ---------------------------------------------------------------


def contract_graph(task: dict, target: str) -> dict:
    return {"nodes": [
        {"id": "win", "type": "input.window", "params": {"camera_id": "cam0", "seconds": 3}},
        {"id": "cw", "type": "select.continuous_window", "params": WINDOW},
        {"id": "ask", "type": "inference.vision_task", "params": task},
        {"id": "next", "type": target}],
        "edges": [{"source": a, "source_port": sp, "target": b, "target_port": tp}
                  for a, sp, b, tp in (("win", "clip", "cw", "clip"),
                                       ("cw", "evidence", "ask", "evidence"),
                                       ("ask", "observations", "next", "observations"))]}


@pytest.mark.parametrize("task, target, problem", [
    ({}, "logic.track_occurrences", "gives Yes / No answers; 'Track actions' uses only Actions"),
    ({"task": "count", "thing": "items"}, "logic.track_occurrences", "gives Count answers"),
    (RELEASE, "logic.stabilize_state", "gives Actions answers; 'Confirm state' uses only "
                                       "Count, State, Yes / No"),
])
def test_a_wire_whose_answers_the_next_node_cannot_use_is_refused(task, target, problem):
    with pytest.raises(GraphError, match=re.escape(problem)):
        compile_graph(parse_graph(contract_graph(task, target)), default_registry)


@pytest.mark.parametrize("task, target", [
    (RELEASE, "logic.track_occurrences"),
    ({}, "logic.stabilize_state"),
    ({"task": "state", "thing": "the lid", "states": ["open", "closed"]}, "logic.stabilize_state"),
    ({"task": "count", "thing": "items"}, "logic.stabilize_state"),
    ({}, "result.store_records"),  # takes any answers
])
def test_wires_whose_answers_fit_compile(task, target):
    compile_graph(parse_graph(contract_graph(task, target)), default_registry)


# --- palette cleanup ------------------------------------------------------------------------

HIDDEN = ("inference.ask_image", "logic.answer_events", "select.event_crops", "inference.observe",
          "logic.validate_observations", "inference.check_condition",
          "inference.observe_actions")
GONE = ("inference.measure_scene", "inference.observe_state", "logic.answers_to_observations",
        "model.color_motion_baseline")


def test_older_vision_nodes_are_hidden_but_run_and_unused_ones_are_gone():
    catalog = {n["type"]: n for n in default_registry.catalog()["nodes"]}
    for node_type in HIDDEN:
        assert catalog[node_type]["hidden"] and not catalog[node_type]["deprecated"]
    assert not [t for t in GONE if t in catalog]
    assert not catalog["inference.vision_task"]["hidden"]
    # a saved workflow with them compiles with no warning
    graph = {"nodes": [{"id": "win", "type": "input.window"},
                       {"id": "cw", "type": "select.continuous_window"},
                       {"id": "obs", "type": "inference.observe"},
                       {"id": "val", "type": "logic.validate_observations"}],
             "edges": [{"source": "win", "source_port": "clip", "target": "cw",
                        "target_port": "clip"},
                       {"source": "cw", "source_port": "evidence", "target": "obs",
                        "target_port": "evidence"},
                       {"source": "obs", "source_port": "predictions", "target": "val",
                        "target_port": "predictions"}]}
    assert not compile_graph(parse_graph(graph), default_registry).warnings


def test_bundled_graphs_and_packs_use_vision_task():
    root = Path(__file__).resolve().parents[2] / "configs"
    for path in sorted([*root.glob("graphs/*.json"), *root.glob("packs/*.json")]):
        types = {n["type"] for n in json.loads(path.read_text("utf-8"))["nodes"]}
        old = types & {"inference.observe", "logic.validate_observations",
                       "inference.check_condition", "inference.observe_actions"}
        assert not old, (path.name, old)


def test_the_action_counter_pack_keeps_its_release_action(vision):
    # a pack named line-a still counts "release" (metrics and rules filter on it)
    pack = json.loads((Path(__file__).resolve().parents[2] / "configs" / "packs"
                       / "continuous-action-counter.json").read_text("utf-8"))
    [node] = [n for n in pack["nodes"] if n["type"] == "inference.vision_task"]
    params = json.loads(json.dumps(node["params"]).replace("{name}", "line-a"))
    vision.text = json.dumps({"actions": [
        {"action": "release", "phase": "completed", "pictures": [3]}]})
    [o] = task_run(params)
    assert (o.predicate, o.value, o.validity) == ("line-a", "release", Validity.VALID)
