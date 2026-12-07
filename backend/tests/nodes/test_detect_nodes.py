"""Object finding: the detector block (model as a setting), boxes to tracked points, and the
run summary the Run page draws from. Real models are exercised in the opt-in test at the
end; the rest use a stand-in detector."""

import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from nodes.test_pose_nodes import numbered_clip
from nodes.test_video_nodes import run

import app.nodes  # noqa: F401 - registers built-in nodes
from app.models.catalog import default_catalog
from app.models.detect import clamp_box
from app.models.detect.hf import florence_boxes, polygon_box, prompt_spans
from app.nodes.detect import DEFAULT_THRESHOLD
from app.platform.graph import GraphError, compile_graph, parse_graph
from app.platform.registry import default_registry
from app.platform.types import Detection, DetectionFrame, Detections
from app.runtime.jobs import summarize

REPO = Path(__file__).resolve().parents[3]


class FakeDetector:
    model_id = "fake-detector"

    def __init__(self, boxes=None) -> None:
        self.calls: list[tuple[int, list[str], float]] = []
        self.boxes = boxes or [Detection("glasses", 0.8, (0.25, 0.5, 0.75, 1.0))]

    def detect(self, image, prompts, threshold):
        self.calls.append((int(image[0, 0, 0]), list(prompts), threshold))
        return list(self.boxes)


@pytest.fixture
def fake(monkeypatch):
    """Every detect model builds the stand-in (catalogue entries swapped for this test)."""
    detector = FakeDetector()
    models = dict(default_catalog._entries["detect"])
    for model_id, entry in models.items():
        models[model_id] = dataclasses.replace(entry, build=lambda params, d=detector: d)
    monkeypatch.setitem(default_catalog._entries, "detect", models)
    return detector


def test_the_block_offers_five_models_with_licences():
    ids = default_catalog.ids("detect")
    assert ids == ["owlv2", "grounding-dino-tiny", "florence2-base", "yoloe-26s", "yoloe-26m"]
    licences = {i: default_catalog.get("detect", i).licence for i in ids}
    assert licences == {"owlv2": "Apache-2.0", "grounding-dino-tiny": "Apache-2.0",
                        "florence2-base": "MIT", "yoloe-26s": "AGPL-3.0",
                        "yoloe-26m": "AGPL-3.0"}
    assert set(DEFAULT_THRESHOLD) == set(ids)
    assert default_catalog.get("detect", "yoloe-26s").extra == "yoloe"
    assert "image_size" in default_catalog.get("detect", "yoloe-26s").settings
    assert "image_size" not in default_catalog.get("detect", "owlv2").settings


def test_yoloe_threshold_reaches_the_detector(fake):
    run("inference.detect", {"clip": numbered_clip(0, 1)},
        {"model": "yoloe-26s", "prompts": ["jar"], "image_size": 960})
    assert fake.calls[0][1:] == (["jar"], 0.25)  # YOLOE default threshold


def test_yoloe_image_size_reaches_the_loader_and_keys_the_cache(monkeypatch):
    import app.models.cache as cache
    import app.nodes.detect as detect_module

    loads: list[tuple[str, str, int]] = []

    def load(name, device, image_size=640):
        loads.append((name, device, image_size))
        return FakeDetector()

    monkeypatch.setattr(detect_module, "load_detector", load)
    monkeypatch.setattr(cache, "_cache", {})
    spec = default_registry.get("inference.detect")
    assert spec is not None
    build = default_catalog.get("detect", "yoloe-26s").build
    small = build(spec.params.model_validate({"model": "yoloe-26s", "device": "cpu"}))
    again = build(spec.params.model_validate({"model": "yoloe-26s", "device": "cpu"}))
    large = build(spec.params.model_validate({"model": "yoloe-26s", "device": "cpu",
                                              "image_size": 960}))
    assert small is again and small is not large
    assert loads == [("yoloe-26s", "cpu", 640), ("yoloe-26s", "cpu", 960)]


def test_ultralytics_is_locked_down_even_when_imported_earlier():
    from types import SimpleNamespace

    from app.models.detect.yoloe import lock_down

    collector = SimpleNamespace(enabled=True)
    checks, events = SimpleNamespace(AUTOINSTALL=True, ONLINE=True), SimpleNamespace(
        ONLINE=True, events=collector)
    lock_down(checks, events)
    assert (checks.AUTOINSTALL, checks.ONLINE, events.ONLINE, collector.enabled) == (
        False, False, False, False)


@pytest.mark.parametrize("size", [300, 2000, 650])
def test_image_size_must_be_a_multiple_of_32_in_range(size):
    spec = default_registry.get("inference.detect")
    assert spec is not None
    with pytest.raises(ValueError):
        spec.params.model_validate({"image_size": size})


def test_frames_are_looked_at_once_at_the_set_rate_and_mapped_through_crops(fake):
    out, ctx = run("inference.detect", {"clip": numbered_clip(0, 30, region=(0.5, 0.0, 0.5, 0.5))},
                   {"prompts": ["glasses"], "fps": 2})
    assert [c[0] for c in fake.calls] == [0, 15]  # 1 s at 30 fps, 2 per second
    assert fake.calls[0][1:] == (["glasses"], 0.2)  # OWLv2 default threshold
    box = out["detections"].frames[0].boxes[0].box
    assert box == pytest.approx((0.625, 0.25, 0.875, 0.5))  # crop region applied
    again, _ = run("inference.detect", {"clip": numbered_clip(15, 30, region=(0.5, 0.0, 0.5, 0.5))},
                   {"prompts": ["glasses"], "fps": 2}, state=ctx.state)
    assert [c[0] for c in fake.calls] == [0, 15, 30]  # the overlap is not looked at again
    assert len(again["detections"].frames) == 1


def test_a_set_threshold_and_model_reach_the_detector(fake):
    run("inference.detect", {"clip": numbered_clip(0, 1)},
        {"model": "grounding-dino-tiny", "prompts": ["glasses", "case"], "threshold": 0.45})
    assert fake.calls[0][1:] == (["glasses", "case"], 0.45)


@pytest.mark.parametrize("prompts", [[], ["a:b"], ["x" * 61], ["Glasses", "glasses"], ["\x00"],
                                     ["..."], ["cup", "cup."], ["- -"]])
def test_bad_prompts_are_refused(prompts):
    graph = {"schema_version": 1, "name": "g", "nodes": [
        {"id": "w", "type": "input.window", "params": {"camera_id": "cam0"}},
        {"id": "d", "type": "inference.detect", "params": {"prompts": prompts}}],
        "edges": [{"source": "w", "source_port": "clip", "target": "d", "target_port": "clip"}]}
    with pytest.raises(GraphError):
        compile_graph(parse_graph(graph), default_registry)


def test_prompts_are_tidied():
    spec = default_registry.get("inference.detect")
    assert spec is not None
    tidied = spec.params.model_validate({"prompts": ["  glasses   case ", "cup."]}).prompts
    assert tidied == ["glasses case", "cup"]


def frame(ts, *boxes):
    return DetectionFrame(ts, tuple(boxes))


def test_boxes_become_tracked_points_per_object_name():
    dets = Detections("cam0", "m", (
        frame(0.0, Detection("glasses", 0.9, (0.1, 0.1, 0.3, 0.3)),
              Detection("case", 0.8, (0.6, 0.6, 0.8, 0.8)),
              Detection("glasses", 0.1, (0.5, 0.1, 0.7, 0.3))),
        frame(0.5, Detection("glasses", 0.9, (0.12, 0.1, 0.32, 0.3))),
    ))
    out, _ = run("select.detection_points", {"detections": dets},
                 {"labels": ["glasses"], "min_score": 0.5, "anchor": "bottom"})
    first, second = out["points"].frames
    assert [(p.subject, p.track_id) for p in first.points] == [("object:glasses", "glasses-1")]
    assert (first.points[0].x, first.points[0].y) == pytest.approx((0.2, 0.3))  # bottom middle
    assert second.points[0].track_id == "glasses-1"  # same object, same id


def test_a_restarted_source_never_reuses_ids():
    a = Detections("cam0", "m", (frame(5.0, Detection("glasses", 0.9, (0.1, 0.1, 0.2, 0.2))),))
    b = Detections("cam0", "m", (frame(0.0, Detection("glasses", 0.9, (0.1, 0.1, 0.2, 0.2))),))
    out, ctx = run("select.detection_points", {"detections": a}, {})
    again, _ = run("select.detection_points", {"detections": b}, {}, state=ctx.state)
    assert out["points"].frames[0].points[0].track_id == "glasses-1"
    assert again["points"].frames[0].points[0].track_id == "glasses-2"


needs_trackers = pytest.mark.skipif(importlib.util.find_spec("trackers") is None,
                                    reason="ByteTrack needs the ml extra")


def moving(ts, x, label="jar", score=0.9, size=0.1):
    return Detection(label, score, (x, 0.4, x + size, 0.4 + size))


@needs_trackers
def test_bytetrack_keeps_ids_when_two_objects_cross():
    # two jars pass each other at 10 looks a second; nearest-point tracking would swap them
    frames = []
    for k in range(20):
        ts = k * 0.1
        frames.append(frame(ts, moving(ts, 0.1 + 0.03 * k), moving(ts, 0.8 - 0.03 * k)))
    out, _ = run("select.detection_points", {"detections": Detections("cam0", "m", tuple(frames))},
                 {"tracker": "bytetrack"})
    got = out["points"].frames
    assert got[0].points == ()  # a new object gets its id from its second box in a row
    first = {p.track_id: p.x for p in got[1].points}
    last = {p.track_id: p.x for p in got[-1].points}
    assert set(first) == set(last) == {"jar-1", "jar-2"}
    left = min(first, key=first.__getitem__)
    assert last[left] > 0.5  # the one that started left ended right: same id throughout
    assert got[-1].points[0].box is not None  # points carry the box for pictures


@needs_trackers
def test_bytetrack_forgets_an_unseen_object_and_gives_the_next_id():
    seen = [frame(k * 0.1, moving(k * 0.1, 0.2)) for k in range(3)]
    gap = [frame(0.3 + k * 0.1) for k in range(1, 21)]  # 2 s with no box
    back = [frame(2.5 + k * 0.1, moving(2.5 + k * 0.1, 0.2)) for k in range(3)]
    out, _ = run("select.detection_points",
                 {"detections": Detections("cam0", "m", tuple(seen + gap + back))},
                 {"tracker": "bytetrack", "forget_s": 1.0})
    ids = [p.track_id for f in out["points"].frames for p in f.points]
    assert ids[:2] == ["jar-1", "jar-1"] and ids[-1] == "jar-2"


@needs_trackers
def test_bytetrack_restart_keeps_counting_ids_up():
    a = Detections("cam0", "m", tuple(frame(5 + k * 0.1, moving(0, 0.2)) for k in range(3)))
    b = Detections("cam0", "m", tuple(frame(k * 0.1, moving(0, 0.2)) for k in range(3)))
    out, ctx = run("select.detection_points", {"detections": a}, {"tracker": "bytetrack"})
    again, _ = run("select.detection_points", {"detections": b}, {"tracker": "bytetrack"},
                   state=ctx.state)
    assert out["points"].frames[-1].points[0].track_id == "jar-1"
    assert again["points"].frames[-1].points[0].track_id == "jar-2"


@needs_trackers
def test_bytetrack_weak_boxes_only_keep_an_id():
    weak = [frame(k * 0.1, moving(k * 0.1, 0.2, score=0.3)) for k in range(4)]
    out, _ = run("select.detection_points", {"detections": Detections("cam0", "m", tuple(weak))},
                 {"tracker": "bytetrack", "new_track_score": 0.5})
    assert all(f.points == () for f in out["points"].frames)
    sure_then_weak = [frame(0.0, moving(0, 0.2)), frame(0.1, moving(0, 0.2)),
                      frame(0.2, moving(0, 0.2, score=0.3))]
    out, _ = run("select.detection_points",
                 {"detections": Detections("cam0", "m", tuple(sure_then_weak))},
                 {"tracker": "bytetrack", "new_track_score": 0.5})
    assert out["points"].frames[-1].points[0].track_id == "jar-1"


@pytest.mark.skipif(importlib.util.find_spec("trackers") is not None,
                    reason="checks the message when the ml extra is missing")
def test_bytetrack_without_the_extra_says_how_to_install():
    dets = Detections("cam0", "m", (frame(0.0, moving(0.0, 0.2)),))
    with pytest.raises(RuntimeError, match="uv sync --extra ml"):
        run("select.detection_points", {"detections": dets}, {"tracker": "bytetrack"})


def test_simple_tracker_points_also_carry_the_box():
    dets = Detections("cam0", "m", (frame(0.0, moving(0.0, 0.2)),))
    out, _ = run("select.detection_points", {"detections": dets}, {})
    assert out["points"].frames[0].points[0].box == pytest.approx((0.2, 0.4, 0.3, 0.5))


def test_florence_boxes_without_scores_still_count():
    dets = Detections("cam0", "m", (frame(0.0, Detection("glasses", None, (0.1, 0.1, 0.3, 0.3))),))
    out, _ = run("select.detection_points", {"detections": dets}, {"min_score": 0.5})
    assert out["points"].frames[0].points[0].confidence == 1.0


def test_run_summary_keeps_every_box_for_the_overlay():
    dets = Detections("cam0", "owlv2@x", (
        frame(1.23456, Detection("glasses", 0.87654, (0.1, 0.2, 0.3, float("nan")))),))
    summary = summarize(dets)
    assert summary == {"model": "owlv2@x", "frames": [{"ts": 1.235, "boxes": [
        {"label": "glasses", "score": 0.877, "box": [0.1, 0.2, 0.3, 0.0]}]}]}
    json.dumps(summary, allow_nan=False)


def test_grounding_dino_reads_each_prompt_from_its_own_tokens():
    # "[CLS] red cup . blue cup . [SEP]": a box goes to the prompt whose span scores highest
    assert prompt_spans([2, 2]) == [(1, 3), (4, 6)]
    assert prompt_spans([1, 3, 1]) == [(1, 2), (3, 6), (7, 8)]


def test_boxes_outside_the_picture_are_dropped_and_others_cut_to_it():
    assert clamp_box((100, 500, 200, 600), 640, 480) is None  # wholly in OWLv2's padding
    assert clamp_box((600, 400, 700, 560), 640, 480) == pytest.approx((600 / 640, 400 / 480, 1, 1))
    assert clamp_box((10, 10, 10, 50), 640, 480) is None  # no width
    assert clamp_box((0, 0, float("nan"), 5), 640, 480) is None


def test_florence_polygons_count_as_their_enclosing_box():
    parsed = {"bboxes": [[10, 20, 110, 120]], "bboxes_labels": ["glasses"],
              "polygons": [[[200, 100, 300, 100, 300, 200, 250, 240]]],
              "polygons_labels": ["glasses"]}
    found = florence_boxes(parsed, "glasses", 400, 400)
    assert [d.box for d in found] == [pytest.approx((0.025, 0.05, 0.275, 0.3)),
                                      pytest.approx((0.5, 0.25, 0.75, 0.6))]
    assert all(d.label == "glasses" and d.score is None for d in found)
    assert polygon_box([1, 2, 3]) is None


def test_example_graph_counts_objects_in_the_spot():
    graph = parse_graph(json.loads((REPO / "configs/graphs/desk-objects.json").read_text("utf-8")))
    compiled = compile_graph(graph, default_registry)
    types = {n.id: n.spec.type for n in compiled.nodes}
    assert types["detect"] == "inference.detect" and types["points"] == "select.detection_points"


OWLV2_CACHE = Path.home() / ".cache/huggingface/hub/models--google--owlv2-base-patch16-ensemble"


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="needs the ml extra")
@pytest.mark.skipif(not OWLV2_CACHE.exists(), reason="OWLv2 weights not downloaded")
def test_owlv2_finds_a_drawn_object_when_available():
    import cv2

    from app.models.detect.hf import Owlv2Detector

    image = np.full((480, 640, 3), 255, np.uint8)
    cv2.circle(image, (320, 240), 120, (0, 0, 255), -1)  # a big red ball, BGR
    boxes = Owlv2Detector(device="auto").detect(image, ["red circle"], 0.1)
    assert boxes, "no box for an obvious red circle"
    x0, y0, x1, y1 = max(boxes, key=lambda b: b.score or 0).box
    assert x0 < 0.5 < x1 and y0 < 0.5 < y1


YOLOE_FILES = ("yoloe-26s-seg.pt", "mobileclip2_b.ts")


def _yoloe_ready() -> bool:
    from app.core.settings import get_settings

    folder = get_settings().models_dir
    return (importlib.util.find_spec("ultralytics") is not None
            and all((folder / name).exists() for name in YOLOE_FILES))


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="needs the ml extra")
@pytest.mark.skipif(not _yoloe_ready(), reason="needs the yoloe extra and downloaded weights")
def test_yoloe_finds_a_drawn_object_when_available():
    import cv2

    from app.models.detect.yoloe import YoloeDetector

    image = np.full((480, 640, 3), 255, np.uint8)
    cv2.circle(image, (320, 240), 120, (0, 0, 255), -1)  # a big red ball, BGR
    detector = YoloeDetector("yoloe-26s", device="auto")
    boxes = detector.detect(image, ["red ball", "cup"], 0.05)
    assert boxes, "no box for an obvious red ball"
    best = max(boxes, key=lambda b: b.score or 0)
    x0, y0, x1, y1 = best.box
    assert best.label in ("red ball", "cup") and x0 < 0.5 < x1 and y0 < 0.5 < y1
    assert detector.detect(image, ["red ball"], 0.05)  # new names, new prompt embeddings


def test_bench_labels_skip_empty_rows_and_refuse_bad_values(tmp_path):
    from app.cli_detect import read_labels

    path = tmp_path / "labels.csv"
    path.write_text("video,ts,prompt,present\nv,1.00,glasses,1\nv,1.00,case,\nv,2.00,glasses,0\n",
                    encoding="utf-8")
    assert [(r.ts, r.prompt, r.present) for r in read_labels(path)] == [
        (1.0, "glasses", True), (2.0, "glasses", False)]
    path.write_text("video,ts,prompt,present\nv,1,glasses,yes\n", encoding="utf-8")
    with pytest.raises(ValueError, match="present must be 1, 0 or empty"):
        read_labels(path)
    path.write_text("video,ts,present\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        read_labels(path)


def test_bench_scores_precision_and_recall_per_prompt():
    from app.cli_detect import Label, score

    labels = [Label("v", 1.0, "glasses", True), Label("v", 2.0, "glasses", True),
              Label("v", 3.0, "glasses", False), Label("v", 1.0, "case", False)]
    found = {("v", 1.0, "glasses"): True, ("v", 2.0, "glasses"): False,
             ("v", 3.0, "glasses"): True, ("v", 1.0, "case"): False}
    result = score(labels, found)
    assert result["prompts"]["glasses"] == {"frames": 3, "tp": 1, "fp": 1, "fn": 1,
                                            "precision": 0.5, "recall": 0.5}
    assert result["prompts"]["case"]["precision"] is None  # nothing found, nothing present
    assert result["all"]["frames"] == 4
