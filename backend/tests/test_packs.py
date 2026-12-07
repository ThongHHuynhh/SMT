"""Monitor packs: added alone or together, sharing upstream nodes, and through the API."""

from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.nodes  # noqa: F401 - registers built-in nodes
from app.core.settings import Settings
from app.main import create_app
from app.platform.graph import GraphSpec, compile_graph, parse_graph
from app.platform.packs import PackError, add_pack, load_packs
from app.platform.registry import default_registry

PACKS = load_packs(Path(__file__).resolve().parents[2] / "configs" / "packs")
EMPTY = GraphSpec(nodes=[])


def test_the_seven_packs_are_there():
    assert set(PACKS) == {"restricted-zone", "do-not-touch", "forbidden-action", "count-pieces",
                          "check-at-exit", "taught-procedure", "zone-procedure"}
    assert {p.monitor for p in PACKS.values()} == {"safety", "action", "procedure"}


@pytest.mark.parametrize("pack_id", sorted(PACKS))
def test_each_pack_compiles_alone(pack_id):
    pack = PACKS[pack_id]
    graph, report = add_pack(EMPTY, pack, pack.default_name)
    compile_graph(graph, default_registry)
    assert report["reused"] == []
    assert all(n.ui.get("group") in (None, pack.default_name) for n in graph.nodes)


def test_all_packs_together_share_one_pose_detector_and_manager():
    graph = EMPTY
    for pack in PACKS.values():
        graph, _ = add_pack(graph, pack, pack.default_name)
    compile_graph(graph, default_registry)
    types = Counter(n.type for n in graph.nodes)
    assert types["inference.pose"] == types["select.pose_points"] == 1
    assert types["inference.detect"] == types["result.event_manager"] == 1
    assert types["input.window"] == 2  # the taught procedure needs its own 2 s window
    [manager] = [n for n in graph.nodes if n.type == "result.event_manager"]
    names = [r["name"] for r in manager.params["rules"]]
    assert len(names) == len(set(names))
    assert names.count("missed-step") == 1  # shared by both procedure packs


def wire(source: str, port: str, target: str) -> dict[str, str]:
    return {"source": source, "source_port": port, "target": target, "target_port": port}


def test_a_pack_reuses_the_graphs_nodes_and_keeps_their_settings():
    raw = {"nodes": [
        {"id": "cam", "type": "input.window", "params": {"camera_id": "cam3", "seconds": 1.5}},
        {"id": "objects", "type": "inference.detect", "params": {"prompts": ["cup"], "fps": 1}},
        {"id": "body", "type": "inference.pose", "params": {}},
        {"id": "pts", "type": "select.pose_points", "params": {"parts": ["person"]}}],
        "edges": [wire("cam", "clip", "objects"), wire("cam", "clip", "body"),
                  wire("body", "pose", "pts")]}
    graph, report = add_pack(parse_graph(raw), PACKS["do-not-touch"], "hot")
    by_id = {n.id: n for n in graph.nodes}
    assert sorted(report["reused"]) == ["body", "cam", "objects", "pts"]
    assert sorted(report["changed"]) == ["objects", "pts"]
    assert by_id["objects"].params == {"prompts": ["cup", "hot plate"], "fps": 1}
    assert by_id["pts"].params["parts"] == ["person", "hand"]
    assert by_id["cam"].params == {"camera_id": "cam3", "seconds": 1.5}
    assert len(graph.edges) == len(raw["edges"]) + 2  # points and boxes into Touch
    compile_graph(graph, default_registry)

    second, _ = add_pack(graph, PACKS["taught-procedure"], "asm")
    assert next(n for n in second.nodes if n.id == "asm-window").params["camera_id"] == "cam3"


def test_names_are_checked():
    graph, _ = add_pack(EMPTY, PACKS["restricted-zone"], "press")
    with pytest.raises(PackError, match="already"):
        add_pack(graph, PACKS["restricted-zone"], "press")
    with pytest.raises(PackError, match="name"):
        add_pack(EMPTY, PACKS["restricted-zone"], "a b")
    two, _ = add_pack(graph, PACKS["restricted-zone"], "saw")
    zones = sorted(z["id"] for n in two.nodes if n.type == "logic.zones" for z in n.params["zones"])
    assert zones == ["press", "saw"]


def test_packs_api(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path))) as client:
        listed = client.get("/v1/packs").json()
        assert len(listed) == 7 and {"id", "title", "description", "details"} <= set(listed[0])
        reply = client.post("/v1/packs/count-pieces/add",
                            json={"graph": {"nodes": [], "edges": []}, "name": "tray"})
        assert reply.status_code == 200, reply.text
        assert "tray-count" in reply.json()["added"]
        assert client.post("/v1/graphs/validate", json=reply.json()["graph"]).json()["valid"]
        assert client.post("/v1/packs/nope/add", json={"graph": {"nodes": []},
                                                        "name": "x"}).status_code == 404
        assert client.post("/v1/packs/count-pieces/add", json={"graph": {"nodes": []},
                                                                "name": "x y"}).status_code == 422
