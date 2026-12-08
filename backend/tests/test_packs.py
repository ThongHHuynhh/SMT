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


def test_the_packs_are_there():
    assert set(PACKS) == {"restricted-zone", "do-not-touch", "forbidden-action", "count-pieces",
                          "check-at-exit", "taught-procedure", "zone-procedure",
                          "count-objects", "check-object-at-exit", "condition-single-camera",
                          "cross-check-two-cameras", "exit-inspection", "three-step-procedure",
                          "continuous-action-counter", "continuous-state",
                          "raw-prompt-explore"}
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
    # the taught procedure needs its own 2 s window; the cross-check reads a second camera
    assert types["input.window"] == 6  # + an unthinned window per continuous pack
    [manager] = [n for n in graph.nodes if n.type == "result.event_manager"]
    names = [r["name"] for r in manager.params["rules"]]
    assert len(names) == len(set(names))
    assert names.count("missed-step") == 1  # shared by both procedure packs


def test_object_packs_follow_one_object_and_share_the_detector():
    graph, _ = add_pack(EMPTY, PACKS["count-objects"], "conveyor")
    graph, report = add_pack(graph, PACKS["check-object-at-exit"], "station")
    compile_graph(graph, default_registry)
    assert sorted(report["reused"]) == ["detect", "window"]
    by_id = {n.id: n for n in graph.nodes}
    assert by_id["detect"].params["model"] == "yoloe-26s"
    assert by_id["conveyor-points"].params["tracker"] == "bytetrack"
    assert by_id["conveyor-count"].params["once_per_track"] is True
    picture = by_id["station-picture"]
    assert picture.params["follow"] == "track"
    wires = {(e.source, e.target, e.target_port) for e in graph.edges}
    assert ("station-points", "station-picture", "points") in wires  # the picture follows it
    [manager] = [n for n in graph.nodes if n.type == "result.event_manager"]
    names = {r["name"] for r in manager.params["rules"]}
    assert {"conveyor-counted", "station-failed", "station-no-answer"} <= names


def test_object_packs_add_their_own_detector_beside_a_slow_one():
    graph, _ = add_pack(EMPTY, PACKS["do-not-touch"], "hot")  # OWLv2 at 2 fps
    graph, report = add_pack(graph, PACKS["count-objects"], "conveyor")
    compile_graph(graph, default_registry)
    by_id = {n.id: n for n in graph.nodes}
    assert "conveyor-detect" in report["added"] and "detect" not in report["changed"]
    assert by_id["detect"].params == {"prompts": ["hot plate"], "fps": 2}  # untouched
    own = by_id["conveyor-detect"]
    assert own.params["model"] == "yoloe-26s"
    assert own.ui == {"group": "conveyor", "pack": "count-objects@1"}  # pack provenance
    assert ("conveyor-detect", "conveyor-points") in {(e.source, e.target) for e in graph.edges}
    graph, report = add_pack(graph, PACKS["check-object-at-exit"], "station")
    assert "conveyor-detect" in report["reused"]  # the real-time one is shared


def test_a_shared_real_time_detector_is_raised_to_the_tracking_rate():
    raw = {"nodes": [
        {"id": "cam", "type": "input.window", "params": {"camera_id": "cam0"}},
        {"id": "fast", "type": "inference.detect",
         "params": {"model": "yoloe-26m", "prompts": ["cap"], "fps": 2}}],
        "edges": [wire("cam", "clip", "fast")]}
    graph, report = add_pack(parse_graph(raw), PACKS["count-objects"], "conveyor")
    fast = next(n for n in graph.nodes if n.id == "fast")
    assert fast.params == {"model": "yoloe-26m", "prompts": ["cap", "mug"], "fps": 10}
    assert report["changed"] == ["fast"]


def test_object_check_rules_alert_per_object_and_warn_when_unsure():
    from app.logic.policy import PolicyRule, first_match
    from app.platform.types import Event, EventCategory, VerificationStatus

    graph, _ = add_pack(EMPTY, PACKS["check-object-at-exit"], "lid")
    [manager] = [n for n in graph.nodes if n.type == "result.event_manager"]
    rules = [PolicyRule.model_validate(r) for r in manager.params["rules"]]

    def level(status: VerificationStatus, category=EventCategory.STATE_CHECKED) -> str | None:
        event = Event(category, 1.0, "cam0", verification=status, observed_action="lid",
                      track_id="mug-3")
        rule = first_match(rules, event)
        return None if rule is None else f"{rule.name}:{rule.level}:{rule.group_by}"

    assert level(VerificationStatus.DEVIATION) == "lid-failed:alert:track"
    assert level(VerificationStatus.UNKNOWN) == "lid-unsure:warn:track"
    assert level(VerificationStatus.UNKNOWN, EventCategory.STATE_CHECK_FAILED) == (
        "lid-no-answer:warn:track")
    assert level(VerificationStatus.VERIFIED).startswith("lid-passed:info")


def test_example_mug_station_graph_is_the_two_object_packs():
    import json

    raw = json.loads((Path(__file__).resolve().parents[2] / "configs/graphs/mug-station.json")
                     .read_text("utf-8"))
    compiled = compile_graph(parse_graph(raw), default_registry)
    assert {"detect", "conveyor-count", "station-picture", "station-ask"} <= {
        n.id for n in compiled.nodes}
    groups = Counter(n.get("ui", {}).get("group") for n in raw["nodes"])
    assert (groups["conveyor"], groups["station"]) == (3, 5)  # points, zones, count / + check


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
        assert len(listed) == 16 and {"id", "title", "description", "details"} <= set(listed[0])
        reply = client.post("/v1/packs/count-pieces/add",
                            json={"graph": {"nodes": [], "edges": []}, "name": "tray"})
        assert reply.status_code == 200, reply.text
        assert "tray-count" in reply.json()["added"]
        assert client.post("/v1/graphs/validate", json=reply.json()["graph"]).json()["valid"]
        assert client.post("/v1/packs/nope/add", json={"graph": {"nodes": []},
                                                        "name": "x"}).status_code == 404
        assert client.post("/v1/packs/count-pieces/add", json={"graph": {"nodes": []},
                                                                "name": "x y"}).status_code == 422
