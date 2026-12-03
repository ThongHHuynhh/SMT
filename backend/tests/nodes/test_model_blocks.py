"""Function blocks: one node per function, the model is a setting. Swapping the model keeps
wires and settings; the deprecated per-model nodes still run old graphs unchanged."""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from nodes.test_pose_nodes import OneHandAtCentre, numbered_clip
from nodes.test_video_nodes import run

import app.nodes  # noqa: F401 - registers built-in nodes
from app.models.catalog import ModelCatalog, ModelEntry, default_catalog
from app.platform.graph import GraphError, compile_graph, parse_graph
from app.platform.registry import default_registry
from app.platform.types import Clip

REPO = Path(__file__).resolve().parents[3]
BLOCKS = {"inference.pose": "pose", "inference.video_embed": "video_embed",
          "inference.detect": "detect", "inference.ask_image": "ask_image",
          "inference.image_embed": "image_embed"}
DEPRECATED = ["model.rtmw", "model.mediapipe_pose", "model.vjepa2", "model.color_motion_baseline"]


def graph_with(node_type: str, params: dict) -> dict:
    return {"schema_version": 1, "name": "g", "nodes": [
        {"id": "w", "type": "input.window", "params": {"camera_id": "cam0"}},
        {"id": "m", "type": node_type, "params": params},
    ], "edges": [{"source": "w", "source_port": "clip", "target": "m", "target_port": "clip"}]}


@pytest.fixture
def fake_module(monkeypatch):
    """Put a stand-in module with one recording class in sys.modules."""

    def install(module: str, cls: str) -> list[dict]:
        calls: list[dict] = []

        class Recorder(OneHandAtCentre):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__()
                calls.append({"args": args, **kwargs})

        monkeypatch.setitem(sys.modules, module, types.SimpleNamespace(**{cls: Recorder}))
        return calls

    return install


@pytest.fixture(autouse=True)
def empty_model_cache(monkeypatch):
    monkeypatch.setattr("app.models.cache._cache", {}, raising=False)


def test_every_block_offers_its_catalogue_models_in_the_schema():
    for node_type, function in BLOCKS.items():
        spec = default_registry.get(node_type)
        assert spec is not None and not spec.deprecated
        schema = spec.params.model_json_schema()
        model = schema["properties"]["model"]
        assert list(schema["properties"])[0] == "model"  # first field in the Inspector
        assert model["enum"] == default_catalog.ids(function)
        assert set(model["x-option-labels"]) == set(model["enum"])
        assert model["default"] in model["enum"]


def test_every_model_records_where_it_comes_from():
    entries = default_catalog.entries()
    assert {e.function for e in entries} == set(BLOCKS.values())
    for e in entries:
        assert e.title and e.licence and e.source, e.id
        assert not e.requires or e.extra, f"{e.id} needs modules but names no install extra"


def test_an_unknown_model_is_refused_with_the_choices():
    with pytest.raises(GraphError) as err:
        compile_graph(parse_graph(graph_with("inference.pose", {"model": "yolo-pose"})),
                      default_registry)
    assert "rtmw-balanced" in str(err.value.issues)


def test_swapping_the_model_keeps_the_other_settings():
    params = {"model": "rtmw-balanced", "min_confidence": 0.4, "fps": 5}
    a = compile_graph(parse_graph(graph_with("inference.pose", params)), default_registry)
    swapped = {**params, "model": "mediapipe-full"}
    b = compile_graph(parse_graph(graph_with("inference.pose", swapped)), default_registry)
    assert a.hash != b.hash  # a different model is a different deployment
    node = next(n for n in b.spec.nodes if n.id == "m")
    assert node.params["min_confidence"] == 0.4 and node.params["fps"] == 5


@pytest.mark.parametrize(("model", "expected"), [
    ("rtmw-balanced", {"mode": "balanced", "device": "auto", "min_confidence": 0.3}),
    ("rtmw-performance", {"mode": "performance", "device": "auto", "min_confidence": 0.3}),
])
def test_rtmw_gets_the_same_arguments_as_the_old_node(fake_module, model, expected):
    calls = fake_module("app.models.pose.rtmw", "Rtmw")
    run("inference.pose", {"clip": numbered_clip(0, 3)}, {"model": model})
    run("model.rtmw", {"clip": numbered_clip(0, 3)}, {"mode": expected["mode"]})
    assert calls == [{"args": (), **expected}]  # one load: the old node reused it


@pytest.mark.parametrize(("model", "body"), [("mediapipe-full", "full"),
                                              ("mediapipe-hands", "off")])
def test_mediapipe_gets_the_same_arguments_as_the_old_node(fake_module, model, body):
    calls = fake_module("app.models.pose.mediapipe_pose", "MediaPipePose")
    run("inference.pose", {"clip": numbered_clip(0, 3)}, {"model": model})
    run("model.mediapipe_pose", {"clip": numbered_clip(0, 3)}, {"body": body})
    assert calls == [{"args": (), "hands": 2, "people": 1, "body": body, "min_confidence": 0.5}]


def test_mediapipe_hand_limit_is_independent_like_the_old_node(fake_module):
    calls = fake_module("app.models.pose.mediapipe_pose", "MediaPipePose")
    run("inference.pose", {"clip": numbered_clip(0, 3)},
        {"model": "mediapipe-lite", "hands": 1, "people": 2, "min_confidence": 0.7})
    run("model.mediapipe_pose", {"clip": numbered_clip(0, 3)},
        {"hands": 1, "people": 2, "body": "lite", "min_confidence": 0.7})
    assert calls == [{"args": (), "hands": 1, "people": 2, "body": "lite", "min_confidence": 0.7}]


def test_mediapipe_defaults_match_the_old_node_with_more_people(fake_module):
    calls = fake_module("app.models.pose.mediapipe_pose", "MediaPipePose")
    run("inference.pose", {"clip": numbered_clip(0, 3)}, {"model": "mediapipe-full", "people": 2})
    run("model.mediapipe_pose", {"clip": numbered_clip(0, 3)}, {"people": 2})
    assert calls == [{"args": (), "hands": 2, "people": 2, "body": "full", "min_confidence": 0.5}]


def test_a_set_confidence_reaches_the_model(fake_module):
    calls = fake_module("app.models.pose.rtmw", "Rtmw")
    run("inference.pose", {"clip": numbered_clip(0, 3)},
        {"model": "rtmw-lightweight", "min_confidence": 0.6, "device": "cpu"})
    assert calls == [{"args": (), "mode": "lightweight", "device": "cpu", "min_confidence": 0.6}]


def test_pose_block_output_matches_the_old_node(fake_module):
    fake_module("app.models.pose.rtmw", "Rtmw")
    new, _ = run("inference.pose", {"clip": numbered_clip(0, 30)}, {"model": "rtmw-balanced"})
    old, _ = run("model.rtmw", {"clip": numbered_clip(0, 30)}, {})
    a, b = new["pose"], old["pose"]
    assert (a.camera_id, a.model_id) == (b.camera_id, b.model_id)
    assert [f.ts for f in a.frames] == [f.ts for f in b.frames]
    for fa, fb in zip(a.frames, b.frames, strict=True):
        for pa, pb in zip(fa.people, fb.people, strict=True):
            np.testing.assert_array_equal(pa.left_hand, pb.left_hand)


@pytest.mark.parametrize("size", [96, 128])
def test_video_block_baseline_matches_the_old_node(size):
    rng = np.random.default_rng(0)
    clip = Clip("cam0", rng.integers(0, 255, (8, 64, 64, 3), dtype=np.uint8),
                np.arange(8) / 8.0)
    new, _ = run("inference.video_embed", {"clip": clip}, {"model": "color-motion", "size": size})
    old, _ = run("model.color_motion_baseline", {"clip": clip}, {"size": size})
    assert new["embedding"].encoder_id == old["embedding"].encoder_id
    np.testing.assert_array_equal(new["embedding"].vector, old["embedding"].vector)


@pytest.mark.parametrize("checkpoint", ["vitl", "vith", "vitg"])
def test_vjepa2_shares_one_load_with_the_old_node(monkeypatch, checkpoint):
    calls: list[tuple] = []

    class Encoder:
        encoder_id = "fake"

        def __init__(self, *args, **kwargs) -> None:
            calls.append((args, kwargs))

        def encode(self, clips):
            return [np.ones(4, np.float32) / 2 for _ in clips]

    monkeypatch.setitem(sys.modules, "app.models.video_encoder.vjepa2",
                        types.SimpleNamespace(VJepa2Encoder=Encoder))
    clip = Clip("cam0", np.zeros((4, 8, 8, 3), np.uint8), np.arange(4) / 4.0)
    settings = {"device": "cpu", "precision": "bf16", "frames": 8}
    block = {"model": f"vjepa2-{checkpoint}", **settings}
    new, _ = run("inference.video_embed", {"clip": clip}, block)
    old, _ = run("model.vjepa2", {"clip": clip}, {"checkpoint": checkpoint, **settings})
    assert calls == [((checkpoint,), settings)]  # one load: the old node reused it
    np.testing.assert_array_equal(new["embedding"].vector, old["embedding"].vector)


def test_old_per_model_nodes_still_run_but_are_hidden():
    catalog = {n["type"]: n for n in default_registry.catalog()["nodes"]}
    for node_type in DEPRECATED:
        assert catalog[node_type]["deprecated"], node_type
        assert "Replaced by" in catalog[node_type]["description"]
    compile_graph(parse_graph(graph_with("model.rtmw", {"mode": "balanced"})), default_registry)


def test_example_graphs_use_function_blocks_only():
    for path in sorted((REPO / "configs" / "graphs").glob("*.json")):
        graph = parse_graph(json.loads(path.read_text("utf-8")))
        compile_graph(graph, default_registry)
        assert not [n.type for n in graph.nodes if n.type in DEPRECATED], path.name


def test_catalogue_refuses_duplicates_and_lists_choices():
    catalog = ModelCatalog()
    entry = ModelEntry(id="a", function="f", title="A", licence="MIT", source="x",
                       build=lambda p: None)
    catalog.register(entry)
    with pytest.raises(ValueError, match="already registered"):
        catalog.register(entry)
    with pytest.raises(ValueError, match="choose one of a"):
        catalog.get("f", "b")


def test_a_model_without_its_extra_is_labelled(monkeypatch):
    catalog = ModelCatalog()
    catalog.register(ModelEntry(id="m", function="f", title="Missing", licence="MIT",
                                source="x", build=lambda p: None, extra="ml",
                                requires=("no_such_module_xyz",)))
    assert not catalog.get("f", "m").installed()
    schema: dict = {}
    field = catalog.model_field("f", "m", "d")
    field.json_schema_extra(schema)
    assert schema["x-option-labels"] == {"m": "Missing (needs --extra ml)"}


def test_models_api_and_cli(tmp_path, capsys):
    from app.cli import main
    from app.core.settings import Settings
    from app.main import create_app

    body = TestClient(create_app(Settings(data_dir=tmp_path))).get("/v1/models").json()
    assert [m["id"] for m in body["functions"]["pose"]] == default_catalog.ids("pose")
    assert {"licence", "source", "installed", "extra"} <= set(body["functions"]["pose"][0])
    assert main(["models"]) == 0
    out = capsys.readouterr().out
    line = next(row for row in out.splitlines() if " rtmw-balanced " in row)
    assert " pose " in line and "Apache-2.0" in line and "rtmlib" in line  # licence and source
