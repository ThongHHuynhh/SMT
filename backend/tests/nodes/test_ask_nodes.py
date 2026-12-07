"""State checks: pictures at events, the vision-model block (model as a setting, async), and
answers read as yes/no, a number, a choice or text. Real models are exercised in the opt-in
test at the end; the rest use a stand-in model or a stand-in server."""

import dataclasses
import importlib.util
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from nodes.test_video_nodes import run

import app.nodes  # noqa: F401 - registers built-in nodes
from app.models.catalog import default_catalog
from app.models.vlm import QWEN3_VL_2B, Reply, ServerVision
from app.platform.context import NodeSkip
from app.platform.graph import GraphError, compile_graph, parse_graph
from app.platform.registry import default_registry
from app.platform.types import (
    Answer,
    Clip,
    Crop,
    Crops,
    Event,
    EventCategory,
    PointFrame,
    Points,
    PortType,
    TrackedPoint,
    VerificationStatus,
)
from app.runtime.jobs import summarize

REPO = Path(__file__).resolve().parents[3]


def grid_clip(first: int, count: int, fps: float = 10.0, region=(0.0, 0.0, 1.0, 1.0)) -> Clip:
    """40 x 40 frames; pixel (row, col) of frame i holds (i, row, col)."""
    frames = np.zeros((count, 40, 40, 3), np.uint8)
    rows, cols = np.mgrid[0:40, 0:40]
    for k in range(count):
        frames[k, :, :, 0] = first + k
        frames[k, :, :, 1] = rows
        frames[k, :, :, 2] = cols
    return Clip("cam0", frames, np.arange(first, first + count) / fps, region)


def zone_event(ts: float, zone: str = "spot") -> Event:
    return Event(EventCategory.ZONE_ENTERED, ts, "cam0", subject="object:glasses",
                 track_id="glasses-1", zone_id=zone)


WHERE = {"categories": ["zone_entered"], "zone_id": "spot"}


def test_a_picture_is_taken_after_the_delay_and_waits_for_its_frame():
    out, ctx = run("select.event_crops", {"events": [zone_event(0.5), zone_event(0.6, "other")],
                                          "clip": grid_clip(0, 10)},
                   {"where": WHERE, "delay_s": 0.3})
    (crop,) = out["crops"].items
    assert crop.frame_ts == pytest.approx(0.8) and crop.image[0, 0, 0] == 8
    assert crop.trigger.zone_id == "spot"
    with pytest.raises(NodeSkip):  # due at 1.5 s, the clip ends at 0.9 s
        run("select.event_crops", {"events": [zone_event(0.5)], "clip": grid_clip(0, 10)},
            {"where": WHERE, "delay_s": 1.0}, state=ctx.state)
    later, _ = run("select.event_crops", {"clip": grid_clip(10, 10)},
                   {"where": WHERE, "delay_s": 1.0}, state=ctx.state)  # no events this tick
    assert [c.frame_ts for c in later["crops"].items] == [pytest.approx(1.5)]


def test_a_frame_gone_from_the_buffer_uses_the_oldest_and_says_when():
    out, _ = run("select.event_crops", {"events": [zone_event(0.1)], "clip": grid_clip(20, 10)},
                 {"where": WHERE})
    assert out["crops"].items[0].frame_ts == pytest.approx(2.0)


def test_the_region_is_cut_from_the_camera_frame_also_after_a_crop():
    params = {"where": WHERE, "delay_s": 0, "x": 0.5, "y": 0.25, "width": 0.5, "height": 0.5}
    out, _ = run("select.event_crops", {"events": [zone_event(0.0)], "clip": grid_clip(0, 1)},
                 params)
    crop = out["crops"].items[0]
    assert crop.image.shape == (20, 20, 3)
    assert (crop.image[0, 0, 1], crop.image[0, 0, 2]) == (10, 20)  # row 10, col 20
    assert crop.region == pytest.approx((0.5, 0.25, 0.5, 0.5))
    # the clip shows the right half of the camera frame: camera x 0.5 is its column 0
    half, _ = run("select.event_crops",
                  {"events": [zone_event(0.0)], "clip": grid_clip(0, 1, region=(0.5, 0, 0.5, 1))},
                  {"where": WHERE, "delay_s": 0, "x": 0.25, "width": 0.5})
    item = half["crops"].items[0]
    assert item.image.shape[1] == 20 and item.image[0, 0, 2] == 0
    assert item.region == pytest.approx((0.5, 0.0, 0.25, 1.0))
    with pytest.raises(ValueError, match="outside"):
        run("select.event_crops",
            {"events": [zone_event(0.0)], "clip": grid_clip(0, 1, region=(0.5, 0, 0.5, 1))},
            {"where": WHERE, "delay_s": 0, "width": 0.4})


def test_pictures_are_scaled_down_and_a_restart_forgets_waiting_events():
    out, ctx = run("select.event_crops", {"events": [zone_event(0.0)], "clip": grid_clip(0, 5)},
                   {"where": WHERE, "delay_s": 0, "max_side": 64})
    assert out["crops"].items[0].image.shape == (40, 40, 3)  # never scaled up
    with pytest.raises(NodeSkip):
        run("select.event_crops", {"events": [zone_event(0.4)], "clip": grid_clip(0, 5)},
            {"where": WHERE, "delay_s": 5}, state=ctx.state)
    assert ctx.state.waiting
    with pytest.raises(NodeSkip):  # the source restarted: the clip ends earlier than before
        run("select.event_crops", {"clip": grid_clip(0, 2)}, {"where": WHERE, "delay_s": 5},
            state=ctx.state)
    assert ctx.state.waiting == []


def exit_event(ts: float, track: str = "jar-1") -> Event:
    return Event(EventCategory.ZONE_EXITED, ts, "cam0", subject="object:jar", track_id=track,
                 zone_id="spot")


def jar_at(ts: float, x0: float, y0: float, size: float = 0.25, track: str = "jar-1",
           box: bool = True) -> PointFrame:
    box_value = (x0, y0, x0 + size, y0 + size) if box else None
    return PointFrame(ts, (TrackedPoint("object:jar", track, x0 + size / 2, y0 + size / 2, 0.9,
                                        box_value),))


EXITS = {"categories": ["zone_exited"], "zone_id": "spot"}


def test_a_followed_picture_shows_the_object_where_it_is_at_picture_time():
    points = Points("cam0", (jar_at(0.0, 0.0, 0.0), jar_at(0.5, 0.5, 0.5)))
    out, _ = run("select.event_crops",
                 {"events": [exit_event(0.1)], "clip": grid_clip(0, 10), "points": points},
                 {"where": EXITS, "delay_s": 0.4, "follow": "track", "margin": 0})
    crop = out["crops"].items[0]
    assert crop.region == pytest.approx((0.5, 0.5, 0.25, 0.25))  # the sighting at 0.5 s
    assert crop.image.shape == (10, 10, 3)
    assert (crop.image[0, 0, 1], crop.image[0, 0, 2]) == (20, 20)  # row 20, col 20


def test_the_margin_widens_the_box_and_is_cut_to_the_frame():
    points = Points("cam0", (jar_at(0.0, 0.0, 0.5),))
    out, _ = run("select.event_crops",
                 {"events": [exit_event(0.0)], "clip": grid_clip(0, 1), "points": points},
                 {"where": EXITS, "delay_s": 0, "follow": "track", "margin": 0.5})
    assert out["crops"].items[0].region == pytest.approx((0.0, 0.375, 0.375, 0.5))


def test_a_point_without_a_box_gets_a_width_by_height_picture_around_it():
    points = Points("cam0", (jar_at(0.0, 0.25, 0.25, size=0.5, box=False),))  # point at 0.5
    out, _ = run("select.event_crops",
                 {"events": [exit_event(0.0)], "clip": grid_clip(0, 1), "points": points},
                 {"where": EXITS, "delay_s": 0, "follow": "track", "width": 0.5,
                  "height": 0.25})
    assert out["crops"].items[0].region == pytest.approx((0.25, 0.375, 0.5, 0.25))


def test_each_of_several_pictures_follows_the_object():
    points = Points("cam0", tuple(jar_at(k / 10, k * 0.05, 0.0) for k in range(10)))
    out, _ = run("select.event_crops",
                 {"events": [exit_event(0.0)], "clip": grid_clip(0, 10), "points": points},
                 {"where": EXITS, "delay_s": 0, "follow": "track", "margin": 0, "frames": 2,
                  "span_s": 0.8})
    crop = out["crops"].items[0]
    assert crop.image[0, 0, 2] == 0 and crop.more[0][0, 0, 2] == 16  # x 0.0, then x 0.4


def test_an_unseen_track_uses_the_fixed_region_and_says_so(caplog):
    points = Points("cam0", (jar_at(0.0, 0.5, 0.5, track="jar-2"),))
    out, _ = run("select.event_crops",
                 {"events": [exit_event(0.0)], "clip": grid_clip(0, 1), "points": points},
                 {"where": EXITS, "delay_s": 0, "follow": "track", "width": 0.5})
    assert out["crops"].items[0].region == pytest.approx((0.0, 0.0, 0.5, 1.0))
    assert "track 'jar-1' not seen" in caplog.text


def test_sightings_are_kept_across_ticks_and_forgotten_after_a_restart():
    points = Points("cam0", (jar_at(0.0, 0.5, 0.5),))
    params = {"where": EXITS, "delay_s": 0.5, "follow": "track", "margin": 0}
    from app.nodes.ask import EventCropsState

    state = EventCropsState()
    with pytest.raises(NodeSkip):  # the picture is due at 0.5 s, the clip ends at 0.0 s
        run("select.event_crops",
            {"events": [exit_event(0.0)], "clip": grid_clip(0, 1), "points": points}, params,
            state=state)
    later, _ = run("select.event_crops", {"clip": grid_clip(1, 9)}, params, state=state)
    assert later["crops"].items[0].region == pytest.approx((0.5, 0.5, 0.25, 0.25))
    assert state.tracks
    with pytest.raises(NodeSkip):
        run("select.event_crops", {"clip": grid_clip(0, 2)}, params, state=state)
    assert state.tracks == {}


def test_old_and_too_many_tracks_are_forgotten():
    from app.nodes.ask import MAX_TRACKS, TRACK_HISTORY_S, EventCropsState, remember_tracks

    state = EventCropsState()
    remember_tracks(state, Points("cam0", (jar_at(0.0, 0.1, 0.1),)), 0.0)
    remember_tracks(state, None, TRACK_HISTORY_S + 1)
    assert state.tracks == {}
    many = Points("cam0", tuple(jar_at(1.0, 0.1, 0.1, track=f"jar-{k}")
                                for k in range(MAX_TRACKS + 5)))
    remember_tracks(state, many, 1.0)
    assert len(state.tracks) == MAX_TRACKS and ("object:jar", "jar-0") not in state.tracks


def test_a_hand_picture_follows_the_hand_of_the_event_not_the_other_one():
    left = TrackedPoint("hand:left", "1", 0.2, 0.5, 0.9)  # one person: both hands share id 1
    right = TrackedPoint("hand:right", "1", 0.8, 0.5, 0.9)
    event = Event(EventCategory.ZONE_EXITED, 0.0, "cam0", subject="hand:right", track_id="1",
                  zone_id="spot")
    out, _ = run("select.event_crops",
                 {"events": [event], "clip": grid_clip(0, 1),
                  "points": Points("cam0", (PointFrame(0.0, (left, right)),))},
                 {"where": EXITS, "delay_s": 0, "follow": "track", "width": 0.2, "height": 0.2})
    assert out["crops"].items[0].region == pytest.approx((0.7, 0.4, 0.2, 0.2))


def test_points_of_another_camera_are_refused():
    with pytest.raises(ValueError, match="points from camera 'cam1'"):
        run("select.event_crops",
            {"events": [exit_event(0.0)], "clip": grid_clip(0, 1),
             "points": Points("cam1", (jar_at(0.0, 0.5, 0.5),))},
            {"where": EXITS, "delay_s": 0, "follow": "track"})


def test_following_a_track_needs_the_points_input():
    graph = {"schema_version": 1, "name": "g", "nodes": [
        {"id": "w", "type": "input.window", "params": {"camera_id": "cam0"}},
        {"id": "c", "type": "select.event_crops", "params": {"follow": "track"}}],
        "edges": [{"source": "w", "source_port": "clip", "target": "c", "target_port": "clip"}]}
    with pytest.raises(GraphError, match="points input"):
        compile_graph(parse_graph(graph), default_registry)
    graph["nodes"][1]["params"] = {}  # the fixed region needs no points
    compile_graph(parse_graph(graph), default_registry)


class FakeVision:
    model_id = "fake-vlm"

    def __init__(self, text="Yes.") -> None:
        self.text, self.calls = text, []

    def ask(self, image, question, timeout_s, more=()):
        self.calls.append((image.shape, question, timeout_s, len(more)))
        return Reply(self.text, self.model_id, 0.25)


@pytest.fixture
def fake(monkeypatch):
    vision = FakeVision()
    models = dict(default_catalog._entries["ask_image"])
    for model_id, entry in models.items():
        models[model_id] = dataclasses.replace(entry, build=lambda params, v=vision: v)
    monkeypatch.setitem(default_catalog._entries, "ask_image", models)
    return vision


def crops(*events: Event) -> Crops:
    return Crops("cam0", tuple(Crop(e, e.ts + 1, np.zeros((8, 6, 3), np.uint8), (0, 0, 1, 1))
                               for e in events))


def test_the_server_choice_asks_the_operators_model(monkeypatch):
    from app.core.settings import get_settings

    monkeypatch.setenv("VI_VLM_MODEL", "qwen3-vl:8b")
    monkeypatch.setenv("VI_VLM_URL", "http://127.0.0.1:8000/v1")
    get_settings.cache_clear()
    try:
        spec = default_registry.get("inference.ask_image")
        assert spec is not None
        vision = default_catalog.get("ask_image", "server").build(
            spec.params.model_validate({"model": "server"}))
        assert isinstance(vision, ServerVision)
        assert (vision.model, vision.base_url) == ("qwen3-vl:8b", "http://127.0.0.1:8000/v1")
        ollama = default_catalog.get("ask_image", "qwen3-vl-2b-ollama").build(
            spec.params.model_validate({}))
        assert isinstance(ollama, ServerVision) and ollama.model == "qwen3-vl:2b"  # unchanged
    finally:
        get_settings.cache_clear()


def test_the_block_offers_qwen_in_process_and_via_ollama_with_licences():
    assert default_catalog.ids("ask_image") == ["qwen3-vl-2b", "qwen3-vl-2b-ollama", "server"]
    entry = default_catalog.get("ask_image", "qwen3-vl-2b")
    assert entry.licence == "Apache-2.0" and entry.extra == "ml"
    assert QWEN3_VL_2B[1] in "89644892e4d85e24eaac8bacfd4f463576704203"
    spec = default_registry.get("inference.ask_image")
    assert spec is not None and spec.asynchronous is not None
    assert [p.type for p in spec.outputs] == [PortType.ANSWERS]


def test_every_picture_gets_the_question_and_an_answer(fake):
    out, _ = run("inference.ask_image", {"crops": crops(zone_event(1.0), zone_event(2.0))},
                 {"question": "  Is the case   closed? "})
    assert [c[1] for c in fake.calls] == ["Is the case closed?"] * 2
    assert [(a.text, a.trigger.ts, a.frame_ts) for a in out["answers"]] == [
        ("Yes.", 1.0, 2.0), ("Yes.", 2.0, 3.0)]


def test_a_failed_job_answers_each_picture_with_the_reason():
    spec = default_registry.get("inference.ask_image")
    assert spec is not None and spec.asynchronous is not None
    assert spec.asynchronous.on_failure is not None
    params = spec.params.model_validate({})
    out = spec.asynchronous.on_failure(None, {"crops": crops(zone_event(1.0))}, params,
                                       "timed out after 60 s")
    (answer,) = out["answers"]
    assert answer.error == "timed out after 60 s" and answer.text == ""


def answer(text: str, error: str | None = None, ts: float = 4.0) -> Answer:
    return Answer(zone_event(ts), ts + 1, "q?", text, "fake-vlm", None if error else 0.5, error)


def check(answers, params):
    out, _ = run("logic.answer_events", {"answers": answers}, params)
    return out["events"]


def test_yes_no_answers_are_checked_against_the_expected_one():
    events = check([answer("Yes."), answer("no"), answer("Maybe")], {"name": "case_closed"})
    assert [e.verification for e in events] == [
        VerificationStatus.VERIFIED, VerificationStatus.DEVIATION, VerificationStatus.UNKNOWN]
    first = events[0]
    assert first.category == EventCategory.STATE_CHECKED and first.ts == 4.0  # trigger time
    assert (first.subject, first.track_id, first.zone_id) == ("object:glasses", "glasses-1",
                                                               "spot")
    assert first.observed_action == "case_closed"
    assert first.evidence["answer"] == "Yes." and first.evidence["read_as"] == "yes"
    assert check([answer("no")], {"expected": "no"})[0].verification == \
        VerificationStatus.VERIFIED


def test_number_answers_are_kept_for_metrics_and_checked_against_a_range():
    events = check([answer("There are 3 pairs."), answer("two"), answer("I can't tell")],
                   {"kind": "number", "min_value": 3})
    assert [e.evidence.get("number") for e in events] == [3.0, 2.0, None]
    assert [e.verification for e in events] == [
        VerificationStatus.VERIFIED, VerificationStatus.DEVIATION, VerificationStatus.UNKNOWN]
    plain = check([answer("4")], {"kind": "number"})[0]
    assert plain.verification == VerificationStatus.NOT_APPLICABLE
    assert plain.evidence["number"] == 4.0


def test_choice_answers_name_exactly_one_choice():
    params = {"kind": "choice", "choices": ["blue", "light blue", "red"],
              "good_choices": ["red"]}
    events = check([answer("Red."), answer("It looks light blue"), answer("red and blue")],
                   params)
    assert [e.evidence["read_as"] for e in events] == ["red", "light blue", None]
    assert [e.verification for e in events] == [
        VerificationStatus.VERIFIED, VerificationStatus.DEVIATION, VerificationStatus.UNKNOWN]


def test_text_answers_are_recorded_and_failures_are_their_own_events():
    text, failed = check([answer("A pair of glasses on a desk."),
                          answer("", error="no reply within 30 s")], {"kind": "text"})
    assert text.evidence["read_as"] == "A pair of glasses on a desk."
    assert text.verification == VerificationStatus.NOT_APPLICABLE
    assert failed.category == EventCategory.STATE_CHECK_FAILED
    assert failed.evidence["error"] == "no reply within 30 s"


@pytest.mark.parametrize("params", [{"kind": "choice"},
                                    {"kind": "choice", "choices": ["a"], "good_choices": ["b"]},
                                    {"kind": "number", "min_value": 5, "max_value": 1}])
def test_inconsistent_answer_settings_are_refused(params):
    spec = default_registry.get("logic.answer_events")
    assert spec is not None
    with pytest.raises(ValueError):
        spec.params.model_validate(params)


def test_the_server_choice_sends_the_picture_as_an_image_and_asks_for_plain_text():
    seen = {}

    def handle(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"model": "qwen3-vl:2b",
                                         "choices": [{"message": {"content": "No"}}]})

    vision = ServerVision(base_url="http://127.0.0.1:11434/v1", model="qwen3-vl:2b",
                          transport=httpx.MockTransport(handle))
    reply = vision.ask(np.zeros((8, 8, 3), np.uint8), "Is it open?", 30)
    assert reply.text == "No" and reply.model_id == "qwen3-vl:2b@server"
    (message,) = seen["messages"]  # no empty system message
    text, image = message["content"]
    assert text == {"type": "text", "text": "Is it open?"}
    assert image["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "response_format" not in seen and seen["max_tokens"] == 24


def test_a_missing_server_is_an_error_that_says_so():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    vision = ServerVision(base_url="http://127.0.0.1:9/v1", model="m",
                          transport=httpx.MockTransport(refuse))
    with pytest.raises(RuntimeError, match="Is the model server running"):
        vision.ask(np.zeros((8, 8, 3), np.uint8), "q", 5)


def test_run_summaries_show_pictures_and_answers():
    summary = summarize(crops(zone_event(1.0)))
    assert summary == {"items": [{"trigger": "zone_entered", "trigger_ts": 1.0, "frame_ts": 2.0,
                                  "width": 6, "height": 8}]}
    assert summarize(answer("Yes"))["text"] == "Yes"


def test_example_graph_checks_the_desk_after_each_placement():
    graph = parse_graph(json.loads((REPO / "configs/graphs/desk-check.json").read_text("utf-8")))
    compiled = compile_graph(graph, default_registry)
    types = {n.id: n.spec.type for n in compiled.nodes}
    assert types["ask"] == "inference.ask_image" and types["check"] == "logic.answer_events"


def test_an_unknown_vision_model_is_refused():
    graph = json.loads((REPO / "configs/graphs/desk-check.json").read_text("utf-8"))
    for n in graph["nodes"]:
        if n["id"] == "ask":
            n["params"]["model"] = "gpt-vision"
    with pytest.raises(GraphError):
        compile_graph(parse_graph(graph), default_registry)


QWEN_CACHE = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Instruct"


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="needs the ml extra")
@pytest.mark.skipif(not QWEN_CACHE.exists(), reason="Qwen3-VL weights not downloaded")
def test_qwen_answers_about_a_drawn_picture_when_available():
    import cv2

    from app.models.vlm import TransformersQwen

    image = np.full((384, 384, 3), 255, np.uint8)
    for x in (80, 190, 300):
        cv2.circle(image, (x, 192), 40, (0, 0, 255), -1)  # three red dots, BGR
    model = TransformersQwen(device="auto")
    red = model.ask(image, "Are there red circles in this picture? Answer yes or no.", 60)
    assert red.text.lower().startswith("yes")
    many = model.ask(image, "How many red circles are there? Answer with a number.", 60)
    assert "3" in many.text or "three" in many.text.lower()


# --- audit regressions ---------------------------------------------------------------------


def test_a_slow_model_load_never_holds_up_a_model_already_loaded():
    import threading

    from app.models.cache import cached

    cached(("test", "ready"), lambda: "detector")
    started, release = threading.Event(), threading.Event()

    def slow():
        started.set()
        release.wait(5)
        return "vlm"

    loader = threading.Thread(target=cached, args=(("test", "slow"), slow))
    loader.start()
    assert started.wait(5)
    got = []
    reader = threading.Thread(target=lambda: got.append(cached(("test", "ready"), lambda: "x")))
    reader.start()
    reader.join(1)
    assert got == ["detector"]  # returned while the other model was still loading
    release.set()
    loader.join(5)
    assert cached(("test", "slow"), lambda: "again") == "vlm"  # loaded once


def test_pictures_do_not_keep_the_clip_alive_and_edge_regions_are_not_empty():
    frames = grid_clip(0, 1)
    out, _ = run("select.event_crops", {"events": [zone_event(0.0)], "clip": frames},
                 {"where": WHERE, "delay_s": 0})
    assert not np.shares_memory(out["crops"].items[0].image, frames.frames)
    edge, _ = run("select.event_crops", {"events": [zone_event(0.0)], "clip": grid_clip(0, 1)},
                  {"where": WHERE, "delay_s": 0, "x": 0.9999, "width": 0.0001})
    crop = edge["crops"].items[0]
    assert crop.image.shape == (40, 1, 3) and crop.region[0] == pytest.approx(39 / 40)


def test_the_same_trigger_twice_takes_one_picture():
    event = zone_event(0.2)
    out, ctx = run("select.event_crops", {"events": [event, event], "clip": grid_clip(0, 10)},
                   {"where": WHERE, "delay_s": 0})
    assert len(out["crops"].items) == 1
    with pytest.raises(NodeSkip):  # delivered again on a later tick
        run("select.event_crops", {"events": [event], "clip": grid_clip(10, 10)},
            {"where": WHERE, "delay_s": 0}, state=ctx.state)


def test_one_failing_picture_keeps_the_other_answers(fake, monkeypatch):
    calls = iter([Reply("yes", "fake-vlm", 0.1), RuntimeError("model crashed")])

    def ask(image, question, timeout_s):
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(fake, "ask", ask)
    out, _ = run("inference.ask_image", {"crops": crops(zone_event(1.0), zone_event(2.0))}, {})
    first, second = out["answers"]
    assert (first.text, first.error) == ("yes", None)
    assert second.error == "RuntimeError: model crashed" and second.text == ""


@pytest.mark.parametrize(("text", "expected"), [
    ("1,000 pairs", 1000.0), (".5", 0.5), ("3.", 3.0), ("-2", -2.0), ("1,5", None),
    ("no glasses", None), ("9" * 400, None), ("Two.", 2.0), ("1e3", None), ("1/2", None),
    ("2.5.", 2.5), ("+4", None), ("3 pairs, 2 cases", 3.0)])
def test_numbers_are_read_whole_or_not_at_all(text, expected):
    from app.nodes.ask import number_in

    assert number_in(text) == expected


def test_a_choice_inside_a_longer_one_does_not_count_twice():
    from app.nodes.ask import choice_in

    choices = ["blue", "light blue"]
    assert choice_in("blue and light blue", choices) is None
    assert choice_in("Light blue.", choices) == "light blue"
    spec = default_registry.get("logic.answer_events")
    assert spec is not None
    for bad in ({"kind": "choice", "choices": ["Red", "red"]},
                {"kind": "number", "min_value": "NaN"}):
        with pytest.raises(ValueError):
            spec.params.model_validate(bad)


def test_pictures_go_out_one_per_tick_so_each_gets_the_full_timeout():
    events = [zone_event(0.1), zone_event(0.2), zone_event(0.3)]
    out, ctx = run("select.event_crops", {"events": events, "clip": grid_clip(0, 10)},
                   {"where": WHERE, "delay_s": 0})
    sent = [out["crops"].items]
    for first in (10, 20):  # later ticks, no new events: the waiting pictures go out
        more, _ = run("select.event_crops", {"clip": grid_clip(first, 10)},
                      {"where": WHERE, "delay_s": 0}, state=ctx.state)
        sent.append(more["crops"].items)
    assert [len(items) for items in sent] == [1, 1, 1]
    # each was taken from its own moment, not from the later tick's frames
    assert [items[0].frame_ts for items in sent] == [pytest.approx(0.1), pytest.approx(0.2),
                                                     pytest.approx(0.3)]
    with pytest.raises(NodeSkip):
        run("select.event_crops", {"clip": grid_clip(30, 10)}, {"where": WHERE},
            state=ctx.state)


def test_waiting_pictures_go_out_oldest_trigger_first_and_overflow_drops_the_newest():
    params = {"where": WHERE, "delay_s": 0}
    _, ctx = run("select.event_crops", {"events": [zone_event(0.7), zone_event(0.8),
                                                   zone_event(0.85)],
                                        "clip": grid_clip(0, 10)}, params)
    late, _ = run("select.event_crops", {"events": [zone_event(0.1)], "clip": grid_clip(0, 10)},
                  params, state=ctx.state)
    assert late["crops"].items[0].trigger.ts == 0.1  # a late, older trigger goes first
    many = [zone_event(1 + i / 100) for i in range(40)]
    out, _ = run("select.event_crops", {"events": many, "clip": grid_clip(10, 10)}, params,
                 state=ctx.state)
    queued = [c.trigger.ts for c in ctx.state.ready]
    assert out["crops"].items[0].trigger.ts == 0.8  # promised ones kept, in turn
    assert len(queued) == 31 and queued[0] == 0.85 and queued[-1] == pytest.approx(1.29)


def test_run_timeline_events_carry_the_question_and_answer():
    yes, failed = check([answer("Yes."), answer("", error="no reply within 60 s")], {})
    summary = summarize(yes)
    assert (summary["question"], summary["answer"], summary["verification"]) == (
        "q?", "Yes.", "verified")
    assert summarize(failed)["error"] == "no reply within 60 s"
    assert "question" not in summarize(zone_event(1.0))  # other events unchanged


# -- several frames per question (W7) -------------------------------------------------------

def test_several_pictures_span_the_moment_and_wait_for_the_last():
    params = {"where": WHERE, "delay_s": 0.2, "frames": 3, "span_s": 0.4}
    spec = default_registry.get("select.event_crops")
    assert spec is not None and spec.state_factory is not None
    state = spec.state_factory(spec.params.model_validate(params))
    with pytest.raises(NodeSkip):
        run("select.event_crops", {"events": [zone_event(0.5)], "clip": grid_clip(0, 10)},
            params, state=state)  # the last picture is due at 0.5 + 0.2 + 0.4 = 1.1 s
    out, _ = run("select.event_crops", {"clip": grid_clip(5, 10)}, params, state=state)
    (crop,) = out["crops"].items
    assert crop.image[0, 0, 0] == 7 and [m[0, 0, 0] for m in crop.more] == [9, 11]


def test_one_question_carries_every_picture(fake):
    picture = np.zeros((8, 6, 3), np.uint8)
    crop = Crop(zone_event(1.0), 2.0, picture, (0, 0, 1, 1), (picture, picture))
    run("inference.ask_image", {"crops": Crops("cam0", (crop,))}, {"question": "Closed?"})
    assert len(fake.calls) == 1 and fake.calls[0][3] == 2


def test_the_server_choice_sends_every_picture():
    seen = {}

    def handle(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"model": "qwen3-vl:2b",
                                         "choices": [{"message": {"content": "No"}}]})

    vision = ServerVision(base_url="http://127.0.0.1:11434/v1", model="qwen3-vl:2b",
                          transport=httpx.MockTransport(handle))
    picture = np.zeros((8, 8, 3), np.uint8)
    vision.ask(picture, "Closed?", 30, (picture, picture))
    (message,) = seen["messages"]
    assert [part["type"] for part in message["content"]] == ["text"] + ["image_url"] * 3
