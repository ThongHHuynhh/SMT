"""This exact item: example sets on disk, box features (model as a setting) and matching
boxes against examples. A stand-in embedder is used except in the opt-in real test."""

import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from nodes.test_video_nodes import run

import app.nodes  # noqa: F401 - registers built-in nodes
from app.learning.examples import add_picture, list_sets, load_vectors, pictures
from app.models.catalog import default_catalog
from app.models.embed import square
from app.platform.context import Services
from app.platform.graph import compile_graph, parse_graph
from app.platform.registry import default_registry
from app.platform.types import (
    BoxEmbedding,
    BoxEmbeddingFrame,
    BoxEmbeddings,
    Clip,
    Detection,
    DetectionFrame,
    Detections,
)
from app.runtime.jobs import summarize

REPO = Path(__file__).resolve().parents[3]


def coloured(b: int, g: int, r: int, size: int = 16) -> np.ndarray:
    image = np.zeros((size, size, 3), np.uint8)
    image[:] = (b, g, r)
    return image


class ColourEmbedder:
    """Vector = mean colour, normalised: pictures of one colour match each other."""

    model_id = "colour@test"

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, images):
        self.calls += 1
        rows = [im.reshape(-1, 3).mean(axis=0) + 1e-3 for im in images]
        return np.array([v / np.linalg.norm(v) for v in rows], np.float32)


@pytest.fixture
def fake(monkeypatch):
    embedder = ColourEmbedder()
    models = dict(default_catalog._entries["image_embed"])
    for model_id, entry in models.items():
        models[model_id] = dataclasses.replace(entry, build=lambda params, e=embedder: e)
    monkeypatch.setitem(default_catalog._entries, "image_embed", models)
    return embedder


def test_example_pictures_are_stored_once_per_crop(tmp_path):
    first = add_picture(tmp_path, "glasses", "model-a", coloured(0, 0, 255))
    again = add_picture(tmp_path, "glasses", "model-a", coloured(0, 0, 255))
    add_picture(tmp_path, "glasses", "model-b", coloured(255, 0, 0))
    assert first == again and first.suffix == ".png"
    assert list_sets(tmp_path) == {"glasses": {"model-a": 1, "model-b": 1}}
    for bad in (("../x", "a"), ("s", "unknown"), ("s", "a b")):
        with pytest.raises(ValueError):
            add_picture(tmp_path, *bad, coloured(1, 2, 3))
    with pytest.raises(ValueError, match="8 x 8"):
        add_picture(tmp_path, "s", "a", coloured(1, 2, 3, size=4))


def test_vectors_are_cached_until_a_picture_changes(tmp_path):
    embedder = ColourEmbedder()
    add_picture(tmp_path, "s", "red", coloured(0, 0, 255))
    one = load_vectors(tmp_path, "s", "colour-test", embedder.embed)
    load_vectors(tmp_path, "s", "colour-test", embedder.embed)
    assert embedder.calls == 1 and one.labels == ("red",)
    add_picture(tmp_path, "s", "blue", coloured(255, 0, 0))
    two = load_vectors(tmp_path, "s", "colour-test", embedder.embed)
    assert embedder.calls == 2 and two.labels == ("blue", "red")
    with pytest.raises(ValueError, match="no pictures"):
        load_vectors(tmp_path, "empty", "colour-test", embedder.embed)


def test_pictures_are_padded_to_a_square_not_cut():
    wide = np.full((10, 40, 3), 255, np.uint8)
    padded = square(wide)
    assert padded.shape == (40, 40, 3) and (padded[:10] == 255).all()


def two_box_clip() -> tuple[Clip, Detections]:
    frames = np.zeros((2, 100, 200, 3), np.uint8)
    frames[:, 10:50, 10:90] = (0, 0, 255)  # red item left
    frames[:, 10:50, 110:190] = (255, 0, 0)  # blue item right
    clip = Clip("cam0", frames, np.array([0.0, 0.5]))
    boxes = (Detection("glasses", 0.8, (0.05, 0.1, 0.45, 0.5)),
             Detection("glasses", 0.7, (0.55, 0.1, 0.95, 0.5)),
             Detection("glasses", 0.6, (0.5, 0.9, 0.51, 0.91)))  # 2 x 1 pixels: no vector
    return clip, Detections("cam0", "owlv2@x", (DetectionFrame(0.5, boxes),))


def test_each_box_gets_a_vector_of_its_own_picture(fake):
    clip, dets = two_box_clip()
    out, _ = run("inference.image_embed", {"detections": dets, "clip": clip}, {"pad": 0})
    vectors: BoxEmbeddings = out["vectors"]
    assert (vectors.model, vectors.model_id) == ("dinov2-small", "colour@test")
    red, blue, tiny = vectors.frames[0].items
    assert red.vector is not None and blue.vector is not None and tiny.vector is None
    assert int(np.argmax(red.vector)) == 2 and int(np.argmax(blue.vector)) == 0  # BGR


def test_boxes_take_the_name_of_the_most_similar_example(fake, tmp_path):
    add_picture(tmp_path, "glasses", "red-pair", coloured(0, 0, 255))
    add_picture(tmp_path, "glasses", "blue-pair", coloured(255, 0, 0))
    clip, dets = two_box_clip()
    vectors, _ = run("inference.image_embed", {"detections": dets, "clip": clip}, {"pad": 0})
    services = Services(examples_dir=tmp_path)
    out, ctx = run("logic.match_examples", vectors, {"example_set": "glasses",
                                                     "min_similarity": 0.9},
                   services=services)
    labels = [(b.label, b.score is not None and b.score > 0.99) for b in
              out["detections"].frames[0].boxes]
    assert labels == [("red-pair", True), ("blue-pair", True), ("unknown", False)]
    dropped, _ = run("logic.match_examples", vectors,
                     {"example_set": "glasses", "unknown": "drop"}, services=services)
    assert len(dropped["detections"].frames[0].boxes) == 2


def test_only_named_detector_boxes_are_renamed_and_weak_matches_are_unknown(fake, tmp_path):
    add_picture(tmp_path, "s", "red-pair", coloured(0, 0, 255))
    vec = np.array([1.0, 0.0, 0.0], np.float32)  # blue: far from red
    boxes = BoxEmbeddings("cam0", "dinov2-small", "auto", "colour@test", (BoxEmbeddingFrame(
        1.0, (BoxEmbedding(Detection("glasses", 0.9, (0, 0, 1, 1)), vec),
              BoxEmbedding(Detection("case", 0.9, (0, 0, 1, 1)), vec))),))
    out, _ = run("logic.match_examples", {"vectors": boxes},
                 {"example_set": "s", "labels": ["glasses"]},
                 services=Services(examples_dir=tmp_path))
    assert [b.label for b in out["detections"].frames[0].boxes] == ["unknown", "case"]


def test_examples_are_embedded_again_when_the_set_changes(fake, tmp_path, monkeypatch):
    import app.nodes.examples as examples_node

    now = [100.0]
    monkeypatch.setattr(examples_node.time, "monotonic", lambda: now[0])
    add_picture(tmp_path, "s", "red-pair", coloured(0, 0, 255))
    clip, dets = two_box_clip()
    vectors, _ = run("inference.image_embed", {"detections": dets, "clip": clip}, {})
    services = Services(examples_dir=tmp_path)
    _, ctx = run("logic.match_examples", vectors, {"example_set": "s"}, services=services)
    calls = fake.calls
    run("logic.match_examples", vectors, {"example_set": "s"}, services=services, state=ctx.state)
    assert fake.calls == calls  # examples came from memory
    add_picture(tmp_path, "s", "blue-pair", coloured(255, 0, 0))
    out, _ = run("logic.match_examples", vectors, {"example_set": "s"}, services=services,
                 state=ctx.state)
    assert "blue-pair" not in [b.label for b in out["detections"].frames[0].boxes]  # < 2 s
    now[0] += examples_node.RECHECK_S
    out, _ = run("logic.match_examples", vectors, {"example_set": "s"}, services=services,
                 state=ctx.state)
    assert "blue-pair" in [b.label for b in out["detections"].frames[0].boxes]
    assert len(pictures(tmp_path, "s")) == 2


def test_a_run_without_an_examples_folder_says_so(fake):
    clip, dets = two_box_clip()
    vectors, _ = run("inference.image_embed", {"detections": dets, "clip": clip}, {})
    with pytest.raises(RuntimeError, match="examples folder"):
        run("logic.match_examples", vectors, {})


def test_the_block_offers_dinov2_small_and_base_and_summaries_are_small(fake):
    assert default_catalog.ids("image_embed") == ["dinov2-small", "dinov2-base"]
    assert {default_catalog.get("image_embed", i).licence
            for i in default_catalog.ids("image_embed")} == {"Apache-2.0"}
    clip, dets = two_box_clip()
    vectors, _ = run("inference.image_embed", {"detections": dets, "clip": clip}, {})
    assert summarize(vectors["vectors"]) == {"model": "colour@test", "frames": 1, "boxes": 3,
                                             "dim": 3}


def test_example_graph_names_glasses_by_example():
    graph = parse_graph(json.loads((REPO / "configs/graphs/desk-match.json").read_text("utf-8")))
    compiled = compile_graph(graph, default_registry)
    types = {n.id: n.spec.type for n in compiled.nodes}
    assert types["features"] == "inference.image_embed" and types["match"] == "logic.match_examples"


DINO_CACHE = Path.home() / ".cache/huggingface/hub/models--facebook--dinov2-small"


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="needs the ml extra")
@pytest.mark.skipif(not DINO_CACHE.exists(), reason="DINOv2 weights not downloaded")
def test_dinov2_tells_two_drawn_items_apart_when_available():
    import cv2

    from app.models.embed import DinoV2

    def item(shape: str, shift: int) -> np.ndarray:
        image = np.full((96, 96, 3), 255, np.uint8)
        if shape == "circle":
            cv2.circle(image, (48 + shift, 48), 30, (40, 40, 200), -1)
        else:
            cv2.rectangle(image, (18 + shift, 18), (78 + shift, 78), (200, 120, 40), -1)
        return image

    model = DinoV2("dinov2-small", device="auto")
    a1, a2, b1 = model.embed([item("circle", 0), item("circle", 6), item("square", 0)])
    assert float(a1 @ a2) > float(a1 @ b1)
    assert abs(float(np.linalg.norm(a1)) - 1.0) < 1e-4


def test_boxes_and_frames_must_come_from_one_camera(fake):
    clip, dets = two_box_clip()
    other = dataclasses.replace(dets, camera_id="cam1")
    with pytest.raises(ValueError, match="camera"):
        run("inference.image_embed", {"detections": other, "clip": clip}, {})


def test_a_rewritten_picture_with_the_same_size_and_time_is_embedded_again(tmp_path):
    import os

    import cv2

    def flat_png(b: int, g: int, r: int) -> bytes:  # uncompressed: the size depends on shape only
        flat = [cv2.IMWRITE_PNG_COMPRESSION, 0]
        return cv2.imencode(".png", coloured(b, g, r), flat)[1].tobytes()

    embedder = ColourEmbedder()
    path = add_picture(tmp_path, "s", "item", coloured(0, 0, 255))
    path.write_bytes(flat_png(0, 0, 255))
    first = load_vectors(tmp_path, "s", "colour-test", embedder.embed)
    stat = path.stat()
    blue = flat_png(255, 0, 0)
    assert len(blue) == stat.st_size
    path.write_bytes(blue)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    second = load_vectors(tmp_path, "s", "colour-test", embedder.embed)
    assert first.signature != second.signature and embedder.calls == 2
    assert int(np.argmax(second.matrix[0])) == 0  # blue now (BGR)


def test_two_writers_publishing_the_same_cache_do_not_clash(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    for i in range(4):
        add_picture(tmp_path, "s", "item", coloured(10 * i, 0, 255))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: load_vectors(tmp_path, "s", "colour-test",
                                                       ColourEmbedder().embed), range(16)))
    assert all(r.signature == results[0].signature for r in results)
    assert not list((tmp_path / "s" / ".vectors").glob("*.tmp*"))


def test_publishing_tolerates_a_file_already_placed_and_cleans_leftovers(tmp_path, monkeypatch):
    import os
    import time
    from pathlib import Path as P

    from app.learning.examples import _publish

    stale, fresh = tmp_path / ".a.png.1.tmp", tmp_path / ".b.png.2.tmp"
    for leftover, age in ((stale, 7200), (fresh, 10)):
        leftover.write_bytes(b"x")
        os.utime(leftover, (time.time() - age, time.time() - age))

    def refused(self, target):  # Windows: the target is open in another process
        raise PermissionError("in use")

    monkeypatch.setattr(P, "replace", refused)
    placed = tmp_path / "pic.png"
    placed.write_bytes(b"already there")  # another writer published the same content
    _publish(placed, lambda tmp: tmp.write_bytes(b"same"))
    assert placed.read_bytes() == b"already there"
    with pytest.raises(PermissionError):  # refused and nothing there: not silent
        _publish(tmp_path / "missing.png", lambda tmp: tmp.write_bytes(b"new"))
    left = sorted(p.name for p in tmp_path.glob(".*.tmp"))
    assert left == [".b.png.2.tmp"]  # crash leftover over an hour old removed, ours too


def test_a_failed_refresh_never_keeps_old_vectors(fake, tmp_path, monkeypatch):
    import shutil

    import app.nodes.examples as examples_node

    now = [100.0]
    monkeypatch.setattr(examples_node.time, "monotonic", lambda: now[0])
    add_picture(tmp_path, "s", "red-pair", coloured(0, 0, 255))
    clip, dets = two_box_clip()
    vectors, _ = run("inference.image_embed", {"detections": dets, "clip": clip}, {})
    services = Services(examples_dir=tmp_path)
    _, ctx = run("logic.match_examples", vectors, {"example_set": "s"}, services=services)
    shutil.rmtree(tmp_path / "s")
    now[0] += examples_node.RECHECK_S
    with pytest.raises(ValueError, match="no pictures"):
        run("logic.match_examples", vectors, {"example_set": "s"}, services=services,
            state=ctx.state)
    with pytest.raises(ValueError, match="no pictures"):  # the next tick tries again
        run("logic.match_examples", vectors, {"example_set": "s"}, services=services,
            state=ctx.state)


def test_a_set_whose_cache_cannot_be_written_still_matches(tmp_path, monkeypatch):
    from pathlib import Path as P

    add_picture(tmp_path, "s", "item", coloured(0, 0, 255))
    real_mkdir = P.mkdir

    def read_only(self, *args, **kwargs):
        if self.name == ".vectors":
            raise PermissionError("read-only set")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(P, "mkdir", read_only)
    vectors = load_vectors(tmp_path, "s", "colour-test", ColourEmbedder().embed)
    assert vectors.labels == ("item",)
