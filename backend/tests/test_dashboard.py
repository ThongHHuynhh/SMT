"""Dashboards: layouts, chart rules, scopes (station, camera, workflow, node) and widget data.
Synthetic stored results: logic only."""
import json
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.settings import Settings
from app.dashboard.layout import Layout, Widget, check_level, default_layout
from app.dashboard.store import LayoutError, LayoutStore
from app.main import REPO_ROOT, create_app
from app.platform.types import Event, EventCategory

GRAPH = json.loads((REPO_ROOT / "configs/graphs/motion-demo.json").read_text("utf-8"))


def widget(**kw) -> dict:
    return {"id": "w1", "chart": "tile", "x": 0, "y": 0, "w": 3, "h": 1, **kw}


def test_chart_rules_say_why_a_chart_cannot_show_the_data():
    with pytest.raises(ValidationError, match="donut needs Split by"):
        Widget.model_validate(widget(chart="donut"))
    with pytest.raises(ValidationError, match="not node behaviour"):
        Widget.model_validate(widget(chart="table", source="nodes"))
    with pytest.raises(ValidationError, match="rate needs rate_of"):
        Widget.model_validate(widget(measure="rate"))
    with pytest.raises(ValidationError, match="beyond the 12 columns"):
        Widget.model_validate(widget(x=10, w=3))
    with pytest.raises(ValidationError, match="share an id"):
        Layout.model_validate({"widgets": [widget(), widget()]})
    with pytest.raises(ValueError, match="does not fit a station"):
        check_level(Layout.model_validate({"widgets": [widget(chart="picture")]}), "station")


@pytest.mark.parametrize("level", ["station", "camera", "workflow", "node"])
def test_every_default_layout_is_valid_for_its_level(level):
    layout = default_layout(level)
    check_level(layout, level)
    assert layout.widgets and all(w.x + w.w <= 12 for w in layout.widgets)


def test_layouts_save_per_level_and_key_and_reset_to_the_default(tmp_path):
    store = LayoutStore(tmp_path)
    assert store.get("workflow", "Release counter: old title")["saved"] is False
    mine = {"widgets": [widget(title="Mine")]}
    assert store.put("workflow", "Release counter: old title", mine)["saved"] is True
    assert store.get("workflow", "Release counter: old title")["layout"]["widgets"][0]["title"] \
        == "Mine"
    assert store.get("station", "Release counter: old title")["saved"] is False  # other level
    with pytest.raises(LayoutError, match="does not fit"):
        store.put("station", "s", {"widgets": [widget(chart="picture")]})
    assert store.reset("workflow", "Release counter: old title")["saved"] is False
    assert store.reset("workflow", "never saved")["saved"] is False
    for path in tmp_path.glob("*.json"):
        path.unlink()
    store.put("node", "wf/count", mine)
    next(tmp_path.glob("*.json")).write_text("{broken", encoding="utf-8")
    assert store.get("node", "wf/count")["saved"] is False  # a broken file never blanks it


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path))) as test_client:
        yield test_client


def ev(category: EventCategory, *, camera: str = "cam0", node: str = "count", **kw) -> Event:
    return Event(category, 1.0, camera, node_id=node, **kw)


def seed(client):
    """Two revisions of workflow wf-a (1 and 3), one of wf-b (2); events in each."""
    for workflow in ("wf-a", "wf-b", "wf-a"):
        graph = {**GRAPH, "name": f"title {workflow}"}
        graph["nodes"] = [{**n, "params": {**n.get("params", {}), "_v": workflow}}
                          if n["id"] == "change" else n for n in graph["nodes"]]
        r = client.post("/v1/deployments", json={"graph": graph, "workflow": workflow})
        assert r.status_code == 201, r.text
    events = client.app.state.events
    events.write([ev(EventCategory.COUNTED), ev(EventCategory.COUNTED, camera="cam1")],
                 station_id="station-1", deployment_revision=1)
    events.write([ev(EventCategory.COUNTED, node="other")], station_id="station-1",
                 deployment_revision=2)
    events.write([ev(EventCategory.COUNTED), ev(EventCategory.ZONE_ENTERED, node="zones")],
                 station_id="station-1", deployment_revision=3)


def data(client, scope: dict, *widgets: dict) -> dict:
    r = client.post("/v1/dashboard/data", json={"scope": scope, "widgets": list(widgets)})
    assert r.status_code == 200, r.text
    return r.json()["widgets"]


def test_scopes_narrow_results_to_a_workflow_camera_and_node(client):
    seed(client)
    tile = widget(where={"categories": ["counted"]})
    assert data(client, {}, tile)["w1"]["total"] == 4
    assert data(client, {"workflow": "wf-a"}, tile)["w1"]["total"] == 3  # revisions 1 and 3
    assert data(client, {"workflow": "wf-a", "camera": "cam0"}, tile)["w1"]["total"] == 2
    assert data(client, {"workflow": "wf-b", "node": "other"}, tile)["w1"]["total"] == 1
    assert data(client, {"workflow": "wf-b", "node": "count"}, tile)["w1"]["total"] == 0
    by_node = data(client, {"workflow": "wf-a"}, widget(chart="donut", group_by="node"))["w1"]
    assert {g["name"]: g["value"] for g in by_node["group_totals"]} == {"count": 3, "zones": 1}
    table = data(client, {"workflow": "wf-a"}, widget(chart="table"))["w1"]
    assert len(table["rows"]) == 4 and table["rows"][0]["deployment_revision"] == 3  # newest
    note = data(client, {"workflow": "wf-a", "node": "count"},
                widget(source="occurrences"))["w1"]
    assert "per workflow" in note["note"]


def test_node_charts_read_per_minute_node_behaviour(client):
    seed(client)
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    row = {"station_id": "station-1", "deployment_revision": 3, "node_id": "count",
           "minute": now - timedelta(minutes=2), "runs": 10, "ok": 9, "failed": 1, "skipped": 0,
           "ms_sum": 50.0, "ms_p95": 8.0, "ms_max": 9.0, "events": 2, "last_error": "boom"}
    client.app.state.records.write_node_stats([row, {**row, "deployment_revision": 2}])
    nodes = data(client, {"workflow": "wf-a"},
                 widget(chart="nodes", source="nodes", w=12, window="1h"))["w1"]
    assert nodes["revisions"] == [1, 3]
    [count] = nodes["nodes"]
    assert (count["runs"], count["failed"], count["mean_ms"], count["last_error"]) == \
        (10, 1, 5.0, "boom")
    active = data(client, {}, widget(chart="nodes", source="nodes", window="1h"))["w1"]
    assert active["revisions"] == [3]  # a station shows what runs now
    p95 = data(client, {"workflow": "wf-a", "node": "count"},
               widget(chart="line", source="nodes", node_measure="p95_ms", window="1h"))["w1"]
    assert p95["total"] == 8.0 and p95["unit"] == "ms" and len(p95["buckets"]) in (12, 13)


def test_one_broken_widget_does_not_blank_the_others(client, monkeypatch):
    import app.api.dashboard_routes as routes
    real = routes.widget_data

    def flaky(w, scope, stores, now):
        if w.id == "bad":
            raise RuntimeError("boom")
        return real(w, scope, stores, now)
    monkeypatch.setattr(routes, "widget_data", flaky)
    out = data(client, {}, widget(), widget(id="bad"))
    assert "total" in out["w1"] and out["bad"]["error"] == "RuntimeError: boom"


def test_the_tree_lists_the_station_cameras_and_workflows_with_their_nodes(client):
    seed(client)
    client.put("/v1/camera-setup/cameras/webcam", json={"source": "0"})
    t = client.get("/v1/dashboard/tree").json()
    assert t["station"]["id"] == "station-1" and t["active_revision"] == 3
    assert [(w["key"], w["revisions"], w["active"]) for w in t["workflows"]] == [
        ("wf-a", [1, 3], True), ("wf-b", [2], False)]
    assert {n["id"] for n in t["workflows"][0]["nodes"]} >= {"motion", "change", "store"}
    assert t["cameras"] == [{"id": "cam0", "source": "0", "device": "webcam", "name": "webcam"}]


def test_layout_api_round_trip(client):
    r = client.get("/v1/dashboard/layout", params={"level": "camera", "key": "station-1/cam0"})
    assert r.json()["saved"] is False and r.json()["layout"]["widgets"][0]["chart"] == "picture"
    bad = client.put("/v1/dashboard/layout", params={"level": "station", "key": "s"},
                     json={"widgets": [widget(chart="picture")]})
    assert bad.status_code == 422
    ok = client.put("/v1/dashboard/layout", params={"level": "station", "key": "s"},
                    json={"widgets": [widget()]})
    assert ok.json()["saved"] is True
    reset = client.delete("/v1/dashboard/layout", params={"level": "station", "key": "s"})
    assert reset.json()["saved"] is False


def test_node_behaviour_narrowed_to_a_camera_keeps_only_the_nodes_it_feeds(client):
    two = {"schema_version": 1, "name": "two", "nodes": [
        {"id": "w0", "type": "input.window", "params": {"camera_id": "cam0"}},
        {"id": "m0", "type": "inference.motion"},
        {"id": "w1", "type": "input.window", "params": {"camera_id": "cam1"}},
        {"id": "m1", "type": "inference.motion"}],
        "edges": [{"source": "w0", "source_port": "clip", "target": "m0", "target_port": "clip"},
                  {"source": "w1", "source_port": "clip", "target": "m1", "target_port": "clip"}]}
    assert client.post("/v1/deployments", json={"graph": two, "workflow": "two"}).status_code == 201
    now = datetime.now(UTC).replace(second=0, microsecond=0) - timedelta(minutes=2)
    rows = [{"station_id": "station-1", "deployment_revision": 1, "node_id": n, "minute": now,
             "runs": 1, "ok": 1, "failed": 0, "skipped": 0, "ms_sum": 1.0, "ms_p95": 1.0,
             "ms_max": 1.0, "events": 0, "last_error": None} for n in ("w0", "m0", "w1", "m1")]
    client.app.state.records.write_node_stats(rows)
    nodes = data(client, {"workflow": "two", "camera": "cam1"},
                 widget(chart="nodes", source="nodes", w=12, window="1h"))["w1"]["nodes"]
    assert [n["node_id"] for n in nodes] == ["m1", "w1"]
