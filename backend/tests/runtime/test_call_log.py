"""Results → Model calls: what the vision model was given and said, and the verdicts read
from it, kept in memory only. A fake model: logic only, never model accuracy."""

import numpy as np
import pytest
from nodes.test_ask_nodes import crops, fake, zone_event  # noqa: F401 - fixture
from nodes.test_video_nodes import run
from test_continuous import vision, windows  # noqa: F401 - fixture

import app.nodes  # noqa: F401 - registers built-in nodes
from app.platform.context import Services
from app.platform.types import Answer
from app.runtime.call_log import ModelCallLog, thin


def picture(side: int = 64, value: int = 0) -> np.ndarray:
    return np.full((side, side, 3), value, np.uint8)


def add(log: ModelCallLog, **over) -> str:
    call = dict(source="live", run_id="r1", station_id="s1", node_id="ask",
                camera_id="cam0", frame_ts=1.0, prompt="Is it closed?",
                images=(picture(),), answer="yes", model_id="fake-vlm", latency_s=0.2,
                error=None, truncated=False)
    return log.add(**{**call, **over})


def test_calls_are_listed_newest_first_and_filtered():
    log = ModelCallLog()
    first = add(log)
    add(log, source="editor", node_id="observe", camera_id="cam1")
    assert [c["call_id"] for c in log.calls(source="live")] == [first]
    assert [c["node_id"] for c in log.calls()] == ["observe", "ask"]
    assert [c["camera_id"] for c in log.calls(camera_id="cam1")] == ["cam1"]
    assert log.calls(limit=1)[0]["node_id"] == "observe"
    call = log.get(first)
    assert call is not None and call["pictures"] == 1 and call["sent"] == 1
    data = log.picture(first, 0)
    assert data is not None and data[:2] == b"\xff\xd8"  # a JPEG
    assert log.picture(first, 1) is None and log.picture("nope", 0) is None


def test_the_oldest_calls_go_first_by_count_and_by_bytes():
    log = ModelCallLog(max_calls=3)
    ids = [add(log, frame_ts=float(i)) for i in range(5)]
    assert [c["call_id"] for c in log.calls()] == ids[:1:-1]
    assert log.stats()["dropped"] == 2
    noisy = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    probe = ModelCallLog()
    one = len(probe.picture(add(probe, images=(noisy,)), 0) or b"")  # one call's picture
    assert one > 10_000
    small = ModelCallLog(max_bytes=int(one * 2.5))
    kept = [add(small, images=(noisy,)) for _ in range(4)]
    assert [c["call_id"] for c in small.calls()] == kept[:1:-1]
    assert small.stats()["bytes"] <= small.max_bytes


def test_many_pictures_are_thinned_with_the_first_and_last_kept():
    assert thin(3, 8) == [0, 1, 2]
    assert thin(20, 4) == [0, 6, 13, 19]
    assert thin(5, 1) == [0]
    log = ModelCallLog(max_pictures=4)
    call_id = add(log, images=tuple(picture(value=i * 10) for i in range(20)))
    call = log.get(call_id)
    assert call is not None and (call["sent"], call["pictures"]) == (20, 4)


def test_verdicts_attach_to_kept_calls_only_and_long_text_is_cut():
    log = ModelCallLog(max_calls=1)
    old = add(log, prompt="x" * 10_000)
    assert len(log.calls()[0]["prompt"]) == 4001
    assert log.add_verdict(old, node_id="check", verdict="verified", value=np.float32(2.5),
                           reason="ok")
    assert log.calls()[0]["verdicts"] == [
        {"node_id": "check", "verdict": "verified", "value": 2.5, "reason": "ok"}]
    add(log)
    assert not log.add_verdict(old, node_id="check", verdict="verified", value=None, reason="")
    assert log.clear() == 1 and log.calls() == [] and log.stats()["bytes"] == 0


def test_a_scope_stamps_its_source_and_run():
    log = ModelCallLog()
    with pytest.raises(ValueError):
        log.scope("cloud", "r", "s")
    scope = log.scope("editor", "run7", "station-2")
    call_id = scope.record(node_id="n", camera_id="cam0", frame_ts=None, prompt="p",
                           images=(), answer="a", model_id="m", latency_s=None, error=None,
                           truncated=False)
    scope.verdict(call_id, node_id="v", verdict="valid", value=True, reason="")
    [call] = log.calls(run_id="run7")
    assert (call["source"], call["station_id"], call["pictures"]) == ("editor", "station-2", 0)
    assert call["verdicts"][0]["value"] is True


# --- nodes ---------------------------------------------------------------------------------


def services(log: ModelCallLog) -> Services:
    return Services(model_calls=log.scope("live", "r1", "station-1"))


def test_ask_and_check_answers_show_the_picture_prompt_answer_and_verdict(fake):  # noqa: F811
    log = ModelCallLog()
    out, _ = run("inference.ask_image", {"crops": crops(zone_event(1.0))},
                 {"question": "Is the lid closed?"}, services=services(log))
    [answer] = out["answers"]
    [call] = log.calls()
    assert answer.call_id == call["call_id"]
    assert (call["prompt"], call["answer"], call["model_id"], call["camera_id"]) == (
        "Is the lid closed?", "Yes.", "fake-vlm", "cam0")
    assert call["frame_ts"] == 2.0 and call["pictures"] == 1 and call["node_id"] == "n"
    run("logic.answer_events", {"answers": out["answers"]}, {"expected": "no"},
        services=services(log))
    [verdict] = log.calls()[0]["verdicts"]
    assert verdict == {"node_id": "n", "verdict": "deviation", "value": "yes",
                       "reason": "answered yes, expected no"}


@pytest.mark.parametrize(("text", "params", "verdict", "reason"), [
    ("Maybe", {}, "unknown", "first word is not yes or no"),
    ("3 pairs", {"kind": "number", "min_value": 1, "max_value": 2}, "deviation",
     "3 is outside 1 to 2"),
    ("3", {"kind": "number"}, "not_applicable", "no good range set"),
    ("red", {"kind": "choice", "choices": ["red", "blue"], "good_choices": ["red"]},
     "verified", "red is a good choice"),
    ("red or blue", {"kind": "choice", "choices": ["red", "blue"]}, "unknown",
     "names none or several of: red, blue"),
    ("a box", {"kind": "text"}, "not_applicable", "free text, not checked"),
])
def test_check_answers_says_why(text, params, verdict, reason):
    log = ModelCallLog()
    call_id = add(log, answer=text)
    answer = Answer(zone_event(1.0), 2.0, "q?", text, "fake-vlm", 0.1, call_id=call_id)
    run("logic.answer_events", {"answers": [answer]}, params, services=services(log))
    [got] = log.calls()[0]["verdicts"]
    assert (got["verdict"], got["reason"]) == (verdict, reason)


def test_a_failing_model_is_listed_with_its_error(fake, monkeypatch):  # noqa: F811
    def broken(*a, **k):
        raise RuntimeError("out of GPU memory")

    monkeypatch.setattr(fake, "ask", broken)
    log = ModelCallLog()
    out, _ = run("inference.ask_image", {"crops": crops(zone_event(1.0))}, {},
                 services=services(log))
    run("logic.answer_events", {"answers": out["answers"]}, {}, services=services(log))
    [call] = log.calls()
    assert "out of GPU memory" in call["error"] and call["answer"] == ""
    assert call["verdicts"][0]["verdict"] == "failed"


def test_task_blocks_and_validate_answers(vision):  # noqa: F811
    vision.text = "Yes."
    log = ModelCallLog()
    batch = windows()
    preds, _ = run("inference.check_condition", {"evidence": batch}, {"name": "lid_closed"},
                   services=services(log))
    run("logic.validate_observations", {"predictions": preds["predictions"]},
        services=services(log))
    [call] = log.calls()
    assert call["sent"] == len(batch.items[0].images) and call["pictures"] == call["sent"]
    assert call["prompt"] == preds["predictions"].items[0].prompt_text
    assert call["answer"] == "Yes." and call["verdicts"][0]["verdict"] == "valid"
    assert call["verdicts"][0]["value"] is True


def test_observe_and_validate_answers_give_the_reason(vision):  # noqa: F811
    vision.text = "perhaps"
    log = ModelCallLog()
    preds, _ = run("inference.observe", {"evidence": windows()}, {}, services=services(log))
    run("logic.validate_observations", {"predictions": preds["predictions"]},
        services=services(log))
    [call] = log.calls()
    assert call["prompt"].startswith("Is the lid of the item closed?")
    [verdict] = call["verdicts"]
    assert verdict["verdict"] == "invalid" and verdict["reason"]


def test_raw_prompt_keeps_its_own_verdict(vision):  # noqa: F811
    vision.text = "not json"
    log = ModelCallLog()
    run("inference.raw_prompt", {"evidence": windows()}, {"mode": "json"},
        services=services(log))
    [call] = log.calls()
    assert "JSON" in call["prompt"] and call["answer"] == "not json"
    assert call["verdicts"][0] == {"node_id": "n", "verdict": "invalid", "value": None,
                                   "reason": "answer is not JSON"}


def test_a_broken_log_never_stops_the_node(fake, caplog):  # noqa: F811
    class Broken:
        def record(self, **_):
            raise RuntimeError("full")

        def verdict(self, *_, **__):
            raise RuntimeError("full")

    out, _ = run("inference.ask_image", {"crops": crops(zone_event(1.0))}, {},
                 services=Services(model_calls=Broken()))
    assert out["answers"][0].text == "Yes." and out["answers"][0].call_id == ""
    assert "could not keep the model call" in caplog.text


def test_without_a_log_nothing_is_kept_and_answers_compare_as_before(fake):  # noqa: F811
    out, _ = run("inference.ask_image", {"crops": crops(zone_event(1.0))}, {})
    [a] = out["answers"]
    assert a.call_id == ""
    assert a == Answer(a.trigger, a.frame_ts, a.question, a.text, a.model_id, a.latency_s,
                       call_id="other")
