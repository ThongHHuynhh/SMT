"""Gate, rule, schedule, touch and steps-from-events nodes."""

import pytest
from nodes.test_video_nodes import run
from pydantic import ValidationError

import app.nodes  # noqa: F401 - registers built-in nodes
from app.logic.rules import Window
from app.platform.context import NodeSkip
from app.platform.filters import EventFilter
from app.platform.registry import default_registry
from app.platform.types import (
    Detection,
    DetectionFrame,
    Detections,
    Event,
    EventCategory,
    PointFrame,
    Points,
    TrackedPoint,
)

C = EventCategory


def ev(category: EventCategory, ts: float, **kw) -> Event:
    return Event(category, ts, "cam0", **kw)


def step(category: EventCategory, ts: float, name: str = "inspect") -> Event:
    return ev(category, ts, observed_action=name)


def state_of(node_type: str, params: dict):
    spec = default_registry.get(node_type)
    assert spec is not None and spec.state_factory is not None
    model = spec.params.model_validate(params)
    return spec.state_factory(model)


# -- window ---------------------------------------------------------------------------------

def test_window_opens_closes_and_judges_late_events_at_their_time():
    window = Window(EventFilter(categories=[C.ACTION_STARTED]),
                    EventFilter(categories=[C.ACTION_COMPLETED]))
    window.feed([step(C.ACTION_STARTED, 2.0), step(C.ACTION_COMPLETED, 5.0)])
    assert [window.open_at(t) for t in (1.0, 2.0, 4.9, 5.0)] == [False, True, True, False]


def test_window_with_max_s_only():
    window = Window(EventFilter(categories=[C.ZONE_ENTERED]), None, max_s=3.0)
    window.feed([ev(C.ZONE_ENTERED, 1.0)])
    assert window.open_at(3.9) and not window.open_at(4.0)


def test_window_per_track():
    window = Window(EventFilter(categories=[C.ZONE_ENTERED]),
                    EventFilter(categories=[C.ZONE_EXITED]), pair="track")
    window.feed([ev(C.ZONE_ENTERED, 1.0, track_id="1")])
    assert window.open_for(ev(C.TOUCHED, 2.0, track_id="1"))
    assert not window.open_for(ev(C.TOUCHED, 2.0, track_id="2"))


# -- gate -----------------------------------------------------------------------------------

GATE = {"window": {"start": {"categories": ["action_started"], "action": "inspect"},
                   "end": {"categories": ["action_completed"], "action": "inspect"}}}


def test_gate_passes_only_while_open():
    state = state_of("logic.gate", GATE)
    with pytest.raises(NodeSkip):
        run("logic.gate", {"value": "clip", "events": []}, GATE, state=state, tick_ts=1.0)
    out, _ = run("logic.gate", {"value": "clip", "events": [step(C.ACTION_STARTED, 1.5)]},
                 GATE, state=state, tick_ts=2.0)
    assert out == {"value": "clip"}
    with pytest.raises(NodeSkip):
        run("logic.gate", {"value": "clip", "events": [step(C.ACTION_COMPLETED, 2.5)]},
            GATE, state=state, tick_ts=3.0)


def test_gate_window_needs_an_end_or_max_s_and_pair_any():
    spec = default_registry.get("logic.gate")
    assert spec is not None
    with pytest.raises(ValidationError, match="never closes"):
        spec.params.model_validate({"window": {"start": {}}})
    with pytest.raises(ValidationError, match="pair"):
        spec.params.model_validate({"window": {"start": {}, "max_s": 1, "pair": "track"}})


# -- rule -----------------------------------------------------------------------------------

PRESS = {"name": "press-hand",
         "when": {"categories": ["zone_entered"], "zone_id": "press"},
         "during": {"start": {"categories": ["action_started"], "action": "press-runs"},
                    "end": {"categories": ["action_completed"], "action": "press-runs"}}}


def test_rule_fires_only_while_the_window_is_open():
    state = state_of("logic.rule", PRESS)
    events = [ev(C.ZONE_ENTERED, 1.0, zone_id="press", track_id="7"),  # press not running
              step(C.ACTION_STARTED, 2.0, "press-runs"),
              ev(C.ZONE_ENTERED, 3.0, zone_id="press", track_id="7", subject="hand:right"),
              ev(C.ZONE_ENTERED, 3.5, zone_id="tray"),
              step(C.ACTION_COMPLETED, 4.0, "press-runs"),
              ev(C.ZONE_ENTERED, 5.0, zone_id="press")]
    out, _ = run("logic.rule", {"events": events}, PRESS, state=state, tick_ts=5.0)
    [fired] = out["events"]
    assert (fired.category, fired.ts, fired.track_id, fired.subject, fired.observed_action) == (
        C.RULE_TRIGGERED, 3.0, "7", "hand:right", "press-hand")


def test_rule_unless_and_separate_context():
    params = {"name": "no-glove", "when": {"categories": ["zone_entered"]},
              "unless": {"start": {"categories": ["state_checked"]}, "max_s": 10}}
    state = state_of("logic.rule", params)
    out, _ = run("logic.rule", {"events": [ev(C.ZONE_ENTERED, 2.0), ev(C.ZONE_ENTERED, 20.0)],
                                "context": [ev(C.STATE_CHECKED, 1.0)]},
                 params, state=state, tick_ts=20.0)
    assert [e.ts for e in out["events"]] == [20.0]


def test_rule_late_s_waits_for_late_window_events():
    params = {**PRESS, "late_s": 1.0}
    state = state_of("logic.rule", params)
    hand = ev(C.ZONE_ENTERED, 3.0, zone_id="press")
    out, _ = run("logic.rule", {"events": [hand]}, params, state=state, tick_ts=3.2)
    assert out["events"] == []  # not decided yet
    out, _ = run("logic.rule", {"events": [step(C.ACTION_STARTED, 2.5, "press-runs")]},
                 params, state=state, tick_ts=4.5)
    assert [e.ts for e in out["events"]] == [3.0]


# -- schedule -------------------------------------------------------------------------------

def test_schedule_fires_every_n_seconds_without_bursts():
    params = {"every_s": 30}
    state = state_of("logic.schedule", params)
    fired = []
    for t in [*range(0, 300, 5), 1000]:  # 5 min, then a pause
        out, _ = run("logic.schedule", {}, params, state=state, tick_ts=float(t))
        fired += [e.ts for e in out["events"]]
    assert fired == [float(t) for t in range(0, 300, 30)] + [1000.0]


def test_schedule_only_while_open():
    params = {"every_s": 10, "during": {"start": {"categories": ["zone_entered"]},
                                        "end": {"categories": ["zone_exited"]}}}
    state = state_of("logic.schedule", params)
    timeline = {0.0: [], 5.0: [ev(C.ZONE_ENTERED, 5.0)], 10.0: [], 15.0: [],
                20.0: [ev(C.ZONE_EXITED, 20.0)], 30.0: []}
    fired = []
    for t, events in timeline.items():
        out, _ = run("logic.schedule", {"events": events}, params, state=state, tick_ts=t)
        fired += [e.ts for e in out["events"]]
    assert fired == [5.0, 15.0]


# -- touch ----------------------------------------------------------------------------------

def hands(*frames: tuple[float, float, float]) -> Points:
    return Points("cam0", tuple(PointFrame(ts, (TrackedPoint("hand:right", "1", x, y, 1.0),))
                                for ts, x, y in frames))


PLATE = Detections("cam0", "owlv2", (DetectionFrame(0.0, (
    Detection("hot plate", 0.9, (0.4, 0.4, 0.6, 0.6)),
    Detection("cup", 0.9, (0.0, 0.0, 0.1, 0.1)))),))


def test_touch_needs_frames_in_a_row_and_releases():
    params = {"labels": ["hot plate"], "min_frames": 2, "margin": 0.0, "hold_s": 5}
    state = state_of("logic.contact", params)
    out, _ = run("logic.contact", {"points": hands((0.1, 0.5, 0.5), (0.2, 0.9, 0.9),
                                                   (0.3, 0.5, 0.5), (0.4, 0.5, 0.5)),
                                   "detections": PLATE}, params, state=state, tick_ts=0.5)
    [touched] = out["events"]
    assert (touched.category, touched.ts, touched.zone_id, touched.subject) == (
        C.TOUCHED, 0.4, "object:hot plate", "hand:right")
    out, _ = run("logic.contact", {"points": hands((0.6, 0.9, 0.9), (0.7, 0.9, 0.9))},
                 params, state=state, tick_ts=1.0)
    assert [(e.category, e.ts) for e in out["events"]] == [(C.RELEASED, 0.7)]


def test_touch_ignores_other_objects_and_old_boxes():
    params = {"labels": ["hot plate"], "min_frames": 1, "hold_s": 1.0}
    state = state_of("logic.contact", params)
    out, _ = run("logic.contact", {"points": hands((0.5, 0.05, 0.05), (3.0, 0.5, 0.5)),
                                   "detections": PLATE}, params, state=state, tick_ts=3.0)
    assert out["events"] == []  # the cup is not listed; at 3.0 the boxes are 3 s old


# -- steps from events ----------------------------------------------------------------------

STEPS = {"steps": [
    {"id": "pick", "start": {"categories": ["zone_entered"], "zone_id": "bin-a"}},
    {"id": "fasten", "start": {"categories": ["zone_entered"], "zone_id": "fixture"},
     "end": {"categories": ["zone_exited"], "zone_id": "fixture"}}]}


def test_steps_from_events_feed_the_recipe():
    state = state_of("logic.step_events", STEPS)
    events = [ev(C.ZONE_ENTERED, 1.0, zone_id="bin-a"), ev(C.ZONE_ENTERED, 2.0, zone_id="fixture"),
              ev(C.ZONE_ENTERED, 2.5, zone_id="fixture"), ev(C.ZONE_EXITED, 4.0, zone_id="fixture")]
    out, _ = run("logic.step_events", {"events": events}, STEPS, state=state, tick_ts=4.0)
    assert [(e.category, e.observed_action, e.ts) for e in out["events"]] == [
        (C.ACTION_STARTED, "pick", 1.0), (C.ACTION_COMPLETED, "pick", 1.0),
        (C.ACTION_STARTED, "fasten", 2.0), (C.ACTION_COMPLETED, "fasten", 4.0)]

    recipe = {"steps": [{"id": "pick"}, {"id": "fasten"}], "name": "box"}
    rstate = state_of("logic.process", recipe)
    run("logic.process", {"events": out["events"]}, recipe, state=rstate, tick_ts=4.0)
    skipped = [ev(C.ZONE_ENTERED, 10.0, zone_id="fixture"), ev(C.ZONE_EXITED, 12.0,
                                                                 zone_id="fixture")]
    steps, _ = run("logic.step_events", {"events": skipped}, STEPS, state=state, tick_ts=12.0)
    result, _ = run("logic.process", {"events": steps["events"]}, recipe, state=rstate,
                    tick_ts=12.0)
    assert C.POSSIBLE_MISSING_STEP in [e.category for e in result["events"]]
