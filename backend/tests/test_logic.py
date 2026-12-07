import json
from pathlib import Path

import pytest
from nodes.test_video_nodes import run
from pydantic import ValidationError

import app.nodes  # noqa: F401 - registers built-in nodes
from app.logic.rules import Counter, Idle, Timer, measure
from app.platform.filters import EventFilter
from app.platform.graph import compile_graph, parse_graph
from app.platform.registry import default_registry
from app.platform.types import Event, EventCategory
from app.runtime.jobs import summarize

C = EventCategory
REPO = Path(__file__).resolve().parents[2]
ENTER = EventFilter(categories=[C.ZONE_ENTERED], zone_id="spot")


def entered(ts: float, zone: str = "spot", track: str = "1", side: str = "right") -> Event:
    return Event(C.ZONE_ENTERED, ts, "cam0", subject=f"hand:{side}", track_id=track, zone_id=zone)


def test_counter_counts_matching_events_and_groups():
    counter = Counter(EventFilter(categories=[C.ZONE_ENTERED]), group_by="zone")
    counter.feed([entered(1.0), entered(2.0, "shelf"), entered(3.0),
                  Event(C.ZONE_EXITED, 3.5, "cam0", zone_id="spot")])

    assert counter.value(4.0) == (3, {"shelf": 1, "spot": 2})


def test_counter_once_per_track_counts_each_object_once():
    counter = Counter(ENTER, once_per_track=True)
    no_track = Event(C.ZONE_ENTERED, 5.0, "cam0", zone_id="spot")
    counter.feed([entered(1.0, track="jar-1"), entered(2.0, track="jar-1"),  # wobble back in
                  entered(3.0, track="jar-2"), no_track,
                  Event(C.ZONE_ENTERED, 6.0, "cam0", zone_id="spot")])
    assert counter.value(7.0)[0] == 4  # jar-1 once, jar-2, and both events without a track
    default = Counter(ENTER)  # off by default: every entry counts
    default.feed([entered(1.0, track="jar-1"), entered(2.0, track="jar-1")])
    assert default.value(3.0)[0] == 2


def test_counter_once_per_track_records_only_counted_tracks():
    counter = Counter(ENTER, min_gap_s=1.0, once_per_track=True)
    counter.feed([entered(1.0, track="a"), entered(1.5, track="b"), entered(3.0, track="b")])
    assert counter.value(4.0)[0] == 2  # b skipped by the gap at 1.5 still counts at 3.0


def test_counter_skips_matches_too_close_to_the_last_counted():
    counter = Counter(ENTER, min_gap_s=1.0)
    counter.feed([entered(1.0, side="right"), entered(1.4, side="left"),  # one placement
                  entered(3.0), entered(3.9), entered(5.0)])

    assert counter.value(6.0)[0] == 3  # 1.0, 3.0, 5.0: 3.9 is too close to 3.0


def test_counter_window_forgets_old_events_even_out_of_order():
    counter = Counter(ENTER, window_s=10.0)
    counter.feed([entered(5.0), entered(14.0)])
    counter.feed([entered(2.0)])  # arrives late, on a later tick

    assert counter.value(14.0)[0] == 2  # 5.0 and 14.0; 2.0 is older than 10 s
    assert counter.value(20.0)[0] == 1


def test_counter_gap_holds_for_late_events_and_repeats():
    counter = Counter(ENTER, min_gap_s=2.0)
    first = entered(10.0)
    counter.feed([first])
    counter.feed([entered(1.0)])  # late, far from 10.0: counts
    counter.feed([entered(10.5)])  # close to 10.0: skipped even after the late one
    counter.feed([first])  # the same event again

    assert counter.value(11.0)[0] == 2


def test_counter_window_alert_rearms_between_ticks():
    params = {"where": {"categories": ["zone_entered"]}, "window_s": 0.25, "alert_at": 1}
    first, ctx = run("logic.counter", {"events": [entered(0.0)]}, params, tick_ts=0.0)
    second, _ = run("logic.counter", {"events": [entered(0.5)]}, params, state=ctx.state,
                    tick_ts=0.5)

    alerts = [[e for e in out["events"] if e.category == C.RULE_TRIGGERED]
              for out in (first, second)]
    assert [len(a) for a in alerts] == [1, 1]


def test_counter_node_alerts_once_when_reaching_the_limit():
    params = {"where": {"categories": ["zone_entered"]}, "alert_at": 2, "name": "two_done",
              "emit_counted": False}
    first, ctx = run("logic.counter", {"events": [entered(1.0)]}, params, tick_ts=1.0)
    second, ctx = run("logic.counter", {"events": [entered(2.0)]}, params, state=ctx.state,
                      tick_ts=2.0)
    third, _ = run("logic.counter", {"events": [entered(3.0)]}, params, state=ctx.state,
                   tick_ts=3.0)

    assert [first["count"].value, second["count"].value, third["count"].value] == [1, 2, 3]
    assert first["events"] == [] and third["events"] == []
    [alert] = second["events"]
    assert alert.category == C.RULE_TRIGGERED
    assert alert.evidence == {"rule": "two_done", "count": 2, "alert_at": 2}
    assert summarize(third["count"]) == {"value": 3, "groups": {}, "window_s": None}


def test_counter_emits_one_counted_event_per_item_with_its_name():
    params = {"where": {"categories": ["zone_entered"]}, "min_gap_s": 1.0, "name": "placements"}
    both_hands = [entered(5.0, side="right"), entered(5.3, side="left")]
    out, _ = run("logic.counter", {"events": both_hands}, params, tick_ts=6.0)
    [counted] = out["events"]

    assert (counted.category, counted.observed_action, counted.ts) == (C.COUNTED, "placements",
                                                                       5.0)
    assert (counted.zone_id, counted.subject) == ("spot", "hand:right")
    assert counted.evidence["source_event_id"] == both_hands[0].event_id


def test_timer_and_threshold_events_carry_the_node_name():
    params = {"start": {"categories": ["zone_entered"]}, "end": {"categories": ["zone_entered"]},
              "pair": "any", "name": "cycle"}
    timed, _ = run("logic.timer", {"events": [entered(2.0), entered(5.5)]}, params, tick_ts=6.0)
    slow, _ = run("logic.threshold", {"events": timed["events"]}, {"value": 1, "name": "slow"})

    assert timed["events"][0].observed_action == "cycle"
    assert slow["events"][0].observed_action == "slow"


def test_counter_node_starts_again_when_the_source_restarts():
    params = {"where": {"categories": ["zone_entered"]}}
    _, ctx = run("logic.counter", {"events": [entered(5.0)]}, params, tick_ts=5.0)
    out, _ = run("logic.counter", {"events": []}, params, state=ctx.state, tick_ts=0.5)

    assert out["count"].value == 0


def test_timer_measures_between_start_and_end_of_the_same_track():
    timer = Timer(EventFilter(categories=[C.ZONE_ENTERED], zone_id="pick"),
                  EventFilter(categories=[C.ZONE_ENTERED], zone_id="place"), pair="track")
    measured = timer.feed([entered(1.0, "pick", "1"), entered(1.5, "pick", "2"),
                           entered(4.0, "place", "2"), entered(6.0, "place", "1"),
                           entered(7.0, "place", "1")])  # no open start for track 1 any more

    assert [(m.start.ts, m.end.ts, m.seconds) for m in measured] == [(1.5, 4.0, 2.5),
                                                                       (1.0, 6.0, 5.0)]


def test_timer_with_one_filter_measures_time_between_consecutive_events():
    timer = Timer(ENTER, ENTER, pair="any")
    measured = timer.feed([entered(1.0), entered(4.0, side="left"), entered(9.0)])

    assert [m.seconds for m in measured] == [3.0, 5.0]


def test_timer_drops_starts_older_than_max():
    timer = Timer(ENTER, ENTER, pair="any", max_s=5.0)
    timer.feed([entered(1.0)])
    timer.expire(20.0)

    assert timer.feed([entered(20.0)]) == []


def test_timer_keeps_its_start_against_late_events():
    timer = Timer(EventFilter(categories=[C.ZONE_ENTERED], zone_id="pick"),
                  EventFilter(categories=[C.ZONE_ENTERED], zone_id="place"), pair="any")
    timer.feed([entered(10.0, "pick")])
    assert timer.feed([entered(5.0, "place")]) == []  # end older than the start: ignored
    timer.feed([entered(6.0, "pick")])  # start older than the open one: does not replace

    assert [m.seconds for m in timer.feed([entered(12.0, "place")])] == [2.0]


def test_timer_pairs_a_late_end_before_expiring_its_start():
    params = {"start": {"zone_id": "pick"}, "end": {"zone_id": "place"}, "pair": "any",
              "max_s": 5}
    _, ctx = run("logic.timer", {"events": [entered(0.0, "pick")]}, params, tick_ts=0.0)
    out, _ = run("logic.timer", {"events": [entered(4.0, "place")]}, params, state=ctx.state,
                 tick_ts=6.0)

    assert [e.evidence["seconds"] for e in out["events"]] == [4.0]


def test_timer_skips_events_without_the_pairing_identity():
    timer = Timer(ENTER, ENTER, pair="track")
    no_track = [Event(C.ZONE_ENTERED, t, "cam0", zone_id="spot") for t in (1.0, 2.0)]

    assert timer.feed(no_track) == []


def test_timer_forgets_starts_when_the_source_restarts():
    params = {"start": {"zone_id": "pick"}, "end": {"zone_id": "place"}, "pair": "any"}
    _, ctx = run("logic.timer", {"events": [entered(1.0, "pick")]}, params, tick_ts=1.0)
    out, _ = run("logic.timer", {"events": [entered(2.0, "place")]}, params, state=ctx.state,
                 tick_ts=0.5)

    assert out["events"] == []


def test_clock_nodes_run_when_their_source_skipped():
    from app.platform.context import ExecutionMode, Services
    from app.platform.engine import Engine

    graph = parse_graph({"schema_version": 1, "name": "g", "nodes": [
        {"id": "w", "type": "input.window", "params": {"camera_id": "cam9"}},
        {"id": "p", "type": "model.rtmw"},
        {"id": "pts", "type": "select.pose_points"},
        {"id": "z", "type": "logic.zones"},
        {"id": "idle", "type": "logic.idle", "params": {"seconds": 1, "late_s": 0}},
    ], "edges": [
        {"source": "w", "source_port": "clip", "target": "p", "target_port": "clip"},
        {"source": "p", "source_port": "pose", "target": "pts", "target_port": "pose"},
        {"source": "pts", "source_port": "points", "target": "z", "target_port": "points"},
        {"source": "z", "source_port": "events", "target": "idle", "target_port": "events"},
    ]})
    engine = Engine(compile_graph(graph, default_registry), Services(),
                    mode=ExecutionMode.PREVIEW)
    engine.tick(0.0)
    result = engine.tick(2.0)  # the window fails (no camera): everything upstream skips

    assert result.runs["z"].status.value != "ok"
    assert [e.category for e in result.outputs["idle"]["events"]] == [C.IDLE_STARTED]


def test_timer_node_emits_duration_events():
    params = {"start": {"categories": ["zone_entered"]}, "end": {"categories": ["zone_entered"]},
              "pair": "any", "name": "cycle"}
    out, _ = run("logic.timer", {"events": [entered(2.0), entered(5.5)]}, params, tick_ts=6.0)
    [event] = out["events"]

    assert (event.category, event.ts, event.zone_id) == (C.DURATION_MEASURED, 5.5, "spot")
    assert event.evidence["seconds"] == 3.5 and event.evidence["name"] == "cycle"


def test_idle_starts_after_the_gap_and_ends_at_the_next_activity():
    idle = Idle(ENTER, seconds=10.0, late_s=0.0)
    changes = []
    for now, events in [(0.0, [entered(0.0)]), (5.0, []), (10.5, []), (11.0, []),
                        (30.0, [entered(29.0)]), (31.0, [])]:
        changes += idle.feed(now, events)

    assert [(c.kind, c.ts, c.seconds) for c in changes] == [("started", 10.0, 10.0),
                                                            ("ended", 29.0, 29.0)]


def test_idle_counts_from_when_watching_starts():
    idle = Idle(ENTER, seconds=10.0, late_s=0.0)
    assert idle.feed(100.0, []) == []
    assert [c.ts for c in idle.feed(111.0, [])] == [110.0]


def test_idle_reports_a_gap_that_falls_between_two_calls():
    idle = Idle(ENTER, seconds=10.0, late_s=0.0)
    idle.feed(0.0, [entered(0.0)])
    changes = idle.feed(20.0, [entered(20.0)])

    assert [(c.kind, c.ts, c.seconds) for c in changes] == [("started", 10.0, 10.0),
                                                            ("ended", 20.0, 20.0)]


def test_idle_waits_for_late_events_before_deciding():
    idle = Idle(ENTER, seconds=10.0, late_s=2.0)
    idle.feed(0.0, [entered(0.0)])
    assert idle.feed(11.0, []) == []  # 9 s by the watermark: not idle yet
    assert idle.feed(11.5, [entered(9.8)]) == []  # 1.7 s late: still counts at 9.8
    assert [c.ts for c in idle.feed(22.0, [])] == [pytest.approx(19.8)]


def test_idle_counts_very_late_activity_at_the_watermark():
    idle = Idle(ENTER, seconds=10.0, late_s=2.0)
    idle.feed(0.0, [entered(0.0)])
    idle.feed(11.0, [])  # watermark 9
    idle.feed(12.0, [entered(5.0)])  # 7 s late: placed at the old watermark, 9

    assert [c.ts for c in idle.feed(21.5, [])] == [19.0]


def test_threshold_alerts_on_durations_past_the_limit():
    slow = Event(C.DURATION_MEASURED, 9.0, "cam0", zone_id="spot", evidence={"seconds": 95.0})
    fast = Event(C.DURATION_MEASURED, 9.5, "cam0", evidence={"seconds": 40.0})
    params = {"value": 90, "name": "slow_cycle"}
    out, _ = run("logic.threshold", {"events": [slow, fast, entered(10.0)]}, params)
    [alert] = out["events"]

    assert (alert.category, alert.ts, alert.zone_id) == (C.RULE_TRIGGERED, 9.0, "spot")
    assert alert.evidence["rule"] == "slow_cycle" and alert.evidence["value"] == 95.0
    assert alert.evidence["source_event_id"] == slow.event_id


def test_measure_reads_numbers_only():
    event = Event(C.DURATION_MEASURED, 0.0, "c", score=0.5,
                  evidence={"seconds": 3, "flag": True, "text": "9", "nan": float("nan")})
    assert [measure(event, k) for k in ("score", "seconds", "flag", "text", "nan", "x")] == [
        0.5, 3.0, None, None, None, None]


def test_merge_keeps_every_event_oldest_first():
    out, _ = run("logic.merge_events", {"a": [entered(3.0)], "b": None,
                                        "c": [entered(1.0), entered(2.0)]}, {})

    assert [e.ts for e in out["events"]] == [1.0, 2.0, 3.0]


def test_names_must_be_safe():
    with pytest.raises(ValidationError):
        default_registry.get("logic.counter").params.model_validate({"name": "a b"})


def test_example_station_graph_compiles():
    graph = parse_graph(json.loads((REPO / "configs/graphs/desk-station.json").read_text("utf-8")))
    assert not compile_graph(graph, default_registry).warnings


def test_idle_never_starts_before_watching_began():
    idle = Idle(ENTER, seconds=1.0, late_s=2.0)
    assert idle.feed(0.0, []) == [] and idle.feed(1.0, []) == []
    assert [c.ts for c in idle.feed(3.5, [])] == [1.0]  # decided once the watermark passed


def test_counter_gap_holds_for_very_late_events():
    counter = Counter(ENTER, min_gap_s=2.0)
    for ts in (0.0, 20.0, 0.5):  # 0.5 arrives 19.5 s late, next to 0.0
        counter.feed([entered(ts)])

    assert counter.value(21.0)[0] == 2
