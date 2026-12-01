import numpy as np
import pytest
from nodes.test_video_nodes import run
from pydantic import ValidationError

import app.nodes  # noqa: F401 - registers built-in nodes
from app.logic.tracking import CentroidTracker
from app.logic.zones import Zone, ZoneTracker, inside
from app.platform.registry import default_registry
from app.platform.types import (
    HAND_POINTS,
    EventCategory,
    Person,
    PointFrame,
    Points,
    PoseFrame,
    Poses,
    TrackedPoint,
)

SQUARE = ((0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6))
TRAY = Zone("tray", SQUARE)


def hand(x: float, y: float, track: str = "1", side: str = "right") -> TrackedPoint:
    return TrackedPoint(f"hand:{side}", track, x, y, 0.9)


def feed(tracker: ZoneTracker, frames: list[tuple[float, tuple[TrackedPoint, ...]]]):
    return [c for ts, pts in frames for c in tracker.update(ts, pts)]


def test_point_in_polygon_handles_concave_shapes():
    l_shape = ((0, 0), (1, 0), (1, 0.5), (0.5, 0.5), (0.5, 1), (0, 1))
    assert inside(0.25, 0.75, l_shape) and inside(0.75, 0.25, l_shape)
    assert not inside(0.75, 0.75, l_shape)
    assert inside(0.5, 0.5, SQUARE) and not inside(0.7, 0.5, SQUARE)


def test_enter_and_exit_need_consecutive_frames_and_date_the_first():
    tracker = ZoneTracker((TRAY,), enter_frames=2, exit_frames=2)
    out, mid = hand(0.1, 0.1), hand(0.5, 0.5)
    changes = feed(tracker, [(0.0, (out,)), (0.1, (mid,)), (0.2, (out,)),  # one-frame blip
                             (0.3, (mid,)), (0.4, (mid,)), (0.5, (mid,)),
                             (0.6, (out,)), (0.7, (out,))])

    assert [(c.kind, c.ts) for c in changes] == [("entered", 0.3), ("exited", 0.6)]
    assert changes[1].seconds == pytest.approx(0.3)
    assert (changes[0].zone_id, changes[0].subject, changes[0].track_id) == ("tray", "hand:right",
                                                                            "1")


def test_points_wobbling_on_the_edge_do_not_change_anything():
    tracker = ZoneTracker((TRAY,), enter_frames=1, exit_frames=1, margin=0.02)
    wobble = [hand(x, 0.5) for x in (0.59, 0.61, 0.595, 0.605, 0.59)]  # around the x=0.6 edge
    changes = feed(tracker, [(0.0, (hand(0.5, 0.5),))]
                   + [(0.1 * (i + 1), (p,)) for i, p in enumerate(wobble)]
                   + [(1.0, (hand(0.65, 0.5),))])

    assert [(c.kind, c.ts) for c in changes] == [("entered", 0.0), ("exited", 1.0)]


def test_a_point_lost_inside_counts_as_exited_when_last_seen():
    tracker = ZoneTracker((TRAY,), enter_frames=1, lost_s=1.0)
    changes = feed(tracker, [(0.0, (hand(0.5, 0.5),)), (0.5, ()), (0.9, ()), (1.0, ()),
                             (1.1, ())])

    assert [(c.kind, c.ts, c.reason) for c in changes] == [("entered", 0.0, None),
                                                           ("exited", 0.0, "lost")]
    assert feed(tracker, [(2.0, ())]) == []  # forgotten, nothing more


def test_dwell_is_reported_once_per_stay():
    tracker = ZoneTracker((TRAY,), enter_frames=1, exit_frames=1, dwell_s=1.0)
    mid = hand(0.5, 0.5)
    changes = feed(tracker, [(t, (mid,)) for t in (0.0, 0.5, 1.0, 1.5, 2.0)]
                   + [(2.5, (hand(0.9, 0.9),)), (3.0, (mid,)), (4.0, (mid,))])

    assert [(c.kind, c.ts) for c in changes] == [("entered", 0.0), ("dwell", 1.0),
                                                 ("exited", 2.5), ("entered", 3.0),
                                                 ("dwell", 4.0)]


def test_subjects_tracks_and_zones_are_independent():
    shelf = Zone("shelf", ((0.0, 0.0), (0.3, 0.0), (0.3, 0.3), (0.0, 0.3)))
    tracker = ZoneTracker((TRAY, shelf), subject="hand:*", enter_frames=1)
    frame = (hand(0.5, 0.5, "1"), hand(0.1, 0.1, "2", "left"),
             TrackedPoint("person", "1", 0.5, 0.5, 0.9))  # not a hand: ignored
    changes = tracker.update(0.0, frame)

    assert sorted((c.zone_id, c.subject, c.track_id) for c in changes) == [
        ("shelf", "hand:left", "2"), ("tray", "hand:right", "1")]


def test_tracker_keeps_ids_and_starts_new_ones_after_a_jump():
    tracker = CentroidTracker(max_speed=1.0, forget_s=1.0)
    assert tracker.update(0.0, [(0.2, 0.5), (0.8, 0.5)]) == ["1", "2"]
    assert tracker.update(0.1, [(0.85, 0.5), (0.25, 0.5)]) == ["2", "1"]  # order swapped
    assert tracker.update(0.2, [(0.25, 0.5), (0.25, 0.1)]) == ["1", "3"]  # 0.4 in 0.1 s: new
    assert tracker.update(5.0, [(0.25, 0.5)]) == ["4"]  # everyone forgotten


def pose_with(*hands: tuple[str, float, float], ts: float = 0.0) -> Poses:
    def hand_points(x: float, y: float) -> np.ndarray:
        pts = np.zeros((len(HAND_POINTS), 3), np.float32)
        pts[:] = (x, y, 0.9)
        return pts

    people = tuple(Person(left_hand=hand_points(x, y)) if side == "left"
                   else Person(right_hand=hand_points(x, y)) for side, x, y in hands)
    return Poses("cam0", "m", (PoseFrame(ts, people),))


def test_pose_points_names_hands_and_keeps_track_ids():
    out, ctx = run("select.pose_points", {"pose": pose_with(("left", 0.2, 0.5))}, {})
    [frame] = out["points"].frames
    assert [(p.subject, p.track_id, round(p.x, 3)) for p in frame.points] == [("hand:left", "1",
                                                                              0.2)]

    again, _ = run("select.pose_points", {"pose": pose_with(("left", 0.21, 0.5), ts=0.1)}, {},
                   state=ctx.state)
    assert again["points"].frames[0].points[0].track_id == "1"


def test_zones_node_emits_events_with_who_which_and_where():
    params = {"zones": [{"id": "tray", "polygon": [list(p) for p in SQUARE]}],
              "enter_frames": 1}
    frames = (PointFrame(0.0, (hand(0.1, 0.1),)), PointFrame(0.1, (hand(0.5, 0.5),)))
    out, ctx = run("logic.zones", {"points": Points("cam0", frames)}, params)
    [event] = out["events"]

    assert event.category == EventCategory.ZONE_ENTERED
    assert (event.ts, event.subject, event.track_id, event.zone_id) == (0.1, "hand:right", "1",
                                                                       "tray")
    assert event.evidence == {"x": 0.5, "y": 0.5}

    restarted, _ = run("logic.zones", {"points": Points("cam0", (PointFrame(0.0, (hand(
        0.5, 0.5),)),))}, params, state=ctx.state)
    assert [(e.category, e.evidence.get("reason")) for e in restarted["events"]] == [
        (EventCategory.ZONE_EXITED, "source_restart"), (EventCategory.ZONE_ENTERED, None)]


@pytest.mark.parametrize("zones", [
    [{"id": "a", "polygon": [[0, 0], [1, 0], [1, 1]]}, {"id": "a", "polygon": [[0, 0], [1, 0],
                                                                               [1, 1]]}],
    [{"id": "a", "polygon": [[0, 0], [1.2, 0], [1, 1]]}],
    [{"id": "a b", "polygon": [[0, 0], [1, 0], [1, 1]]}],
    [{"id": "a", "polygon": [[0, 0], [1, 0]]}],
])
def test_bad_zones_are_refused(zones):
    with pytest.raises(ValidationError):
        default_registry.get("logic.zones").params.model_validate({"zones": zones})


def test_bad_subject_pattern_is_refused():
    with pytest.raises(ValidationError):
        default_registry.get("logic.zones").params.model_validate({"subject": "hand[1]"})


def test_a_point_back_after_being_lost_starts_a_new_stay():
    tracker = ZoneTracker((TRAY,), enter_frames=1, lost_s=1.0)
    mid = hand(0.5, 0.5)
    changes = feed(tracker, [(0.0, (mid,)), (0.5, ()), (1.1, (mid,))])

    assert [(c.kind, c.ts, c.reason) for c in changes] == [
        ("entered", 0.0, None), ("exited", 0.0, "lost"), ("entered", 1.1, None)]


def test_sparse_frames_alone_never_end_a_stay():
    tracker = ZoneTracker((TRAY,), enter_frames=1, lost_s=1.0)
    changes = feed(tracker, [(float(t), (hand(0.5, 0.5),)) for t in range(5)])  # 1 fps

    assert [c.kind for c in changes] == ["entered"]


def test_a_missing_frame_breaks_the_frames_in_a_row():
    tracker = ZoneTracker((TRAY,), enter_frames=2, lost_s=5.0)
    mid = hand(0.5, 0.5)
    changes = feed(tracker, [(0.0, (mid,)), (0.1, ()), (0.2, (mid,)), (0.3, (mid,))])

    assert [(c.kind, c.ts) for c in changes] == [("entered", 0.2)]


def test_no_dwell_while_leaving():
    tracker = ZoneTracker((TRAY,), enter_frames=1, exit_frames=3, dwell_s=1.0)
    out = hand(0.9, 0.9)
    changes = feed(tracker, [(0.0, (hand(0.5, 0.5),)), (0.8, (out,)), (1.0, (out,)),
                             (1.1, (out,))])

    assert [(c.kind, c.ts) for c in changes] == [("entered", 0.0), ("exited", 0.8)]


def test_zone_node_events_are_oldest_first_across_frames():
    params = {"zones": [{"id": "tray", "polygon": [list(p) for p in SQUARE]}],
              "enter_frames": 1, "lost_s": 1.0}
    frames = (PointFrame(0.0, (hand(0.5, 0.5, "1"),)), PointFrame(0.5, (hand(0.5, 0.5, "2"),)),
              PointFrame(1.2, (hand(0.5, 0.5, "2"),)))  # track 1 lost, exit dated 0.0
    out, _ = run("logic.zones", {"points": Points("cam0", frames)}, params)
    times = [e.ts for e in out["events"]]

    assert times == sorted(times) and len(times) == 3


def test_losing_one_hand_keeps_the_person_track():
    def person(with_right: bool) -> Person:
        body = np.full((17, 3), (0.5, 0.5, 0.9), np.float32)
        left = np.zeros((len(HAND_POINTS), 3), np.float32)
        left[:] = (0.2, 0.5, 0.9)
        right = left.copy()
        right[:, 0] = 0.8
        return Person(body, left, right if with_right else None)

    first, ctx = run("select.pose_points", {"pose": Poses("cam0", "m", (
        PoseFrame(0.0, (person(True),)),))}, {})
    second, _ = run("select.pose_points", {"pose": Poses("cam0", "m", (
        PoseFrame(0.1, (person(False),)),))}, {}, state=ctx.state)

    left_ids = [p.track_id for out in (first, second) for p in out["points"].frames[0].points
                if p.subject == "hand:left"]
    assert left_ids == ["1", "1"]


def test_track_ids_do_not_repeat_after_a_restart():
    _, ctx = run("select.pose_points", {"pose": pose_with(("left", 0.2, 0.5), ts=5.0)}, {})
    again, _ = run("select.pose_points", {"pose": pose_with(("left", 0.2, 0.5), ts=0.0)}, {},
                   state=ctx.state)

    assert again["points"].frames[0].points[0].track_id == "2"


@pytest.mark.parametrize("polygon", [
    [[0.1, 0.1], [0.1, 0.1], [0.5, 0.5]],  # repeated corner
    [[0.1, 0.1], [0.3, 0.3], [0.5, 0.5]],  # on one line: no area
    [[0.1, 0.1], [0.5, 0.5], [0.5, 0.1], [0.1, 0.5]],  # even bow tie: halves cancel, no area
    [[0.1, 0.1], [0.7, 0.6], [0.7, 0.1], [0.1, 0.3]],  # lopsided bow tie: edges cross
])
def test_shapes_that_are_not_areas_are_refused(polygon):
    with pytest.raises(ValidationError):
        default_registry.get("logic.zones").params.model_validate(
            {"zones": [{"id": "z", "polygon": polygon}]})


def test_flickering_head_and_leg_points_do_not_change_the_track():
    def person(head_seen: bool) -> Person:
        body = np.zeros((17, 3), np.float32)
        body[[5, 6, 11, 12]] = (0.5, 0.6, 0.9)  # torso, steady
        body[[0, 1, 2, 13, 14, 15, 16]] = (0.5, 0.0, 0.35 if head_seen else 0.2)  # far off
        return Person(body=body)

    ids = []
    state = None
    for i, seen in enumerate([True, False, True, False]):
        out, ctx = run("select.pose_points", {"pose": Poses("cam0", "m", (
            PoseFrame(0.1 * i, (person(seen),)),))}, {"parts": ["person"]}, state=state)
        state = ctx.state
        ids += [p.track_id for p in out["points"].frames[0].points]
    assert ids == ["1", "1", "1", "1"]


def test_a_point_gone_by_the_last_frame_exits_on_that_frame():
    tracker = ZoneTracker((TRAY,), enter_frames=1, lost_s=1.0)
    tracker.update(0.0, (hand(0.5, 0.5),))

    assert [(c.kind, c.ts, c.reason) for c in tracker.update(2.0, ())] == [
        ("exited", 0.0, "lost")]
