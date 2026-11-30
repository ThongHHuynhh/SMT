import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import cli
from app.core.settings import Settings, get_settings
from app.main import create_app

DEMO_GRAPH = Path(__file__).parents[2] / "configs" / "graphs" / "motion-demo.json"


@pytest.fixture
def client(tmp_path) -> TestClient:
    return TestClient(create_app(Settings(data_dir=tmp_path)))


def demo() -> dict:
    graph: dict = json.loads(DEMO_GRAPH.read_text())
    return graph


def test_catalog_lists_builtin_nodes_with_param_schemas(client):
    catalog = client.get("/v1/nodes").json()

    types = {n["type"] for n in catalog["nodes"]}
    assert {"input.window", "preprocess.roi_crop", "inference.motion",
            "logic.event_on_change", "result.event_store"} <= types
    window = next(n for n in catalog["nodes"] if n["type"] == "input.window")
    assert window["params_schema"]["properties"]["seconds"]["default"] == 2.0


def test_validate_reports_issues_without_raising(client):
    good = client.post("/v1/graphs/validate", json=demo()).json()
    bad = client.post("/v1/graphs/validate", json={"nodes": [{"id": "x", "type": "nope"}]}).json()

    assert good["valid"] is True and len(good["hash"]) == 64
    assert bad["valid"] is False and bad["issues"][0]["node_id"] == "x"


def test_deploy_history_and_rollback(client):
    assert client.get("/v1/deployments/active").status_code == 404
    first = client.post("/v1/deployments", json={"graph": demo(), "note": "demo"})
    changed = demo()
    changed["nodes"][2]["params"]["threshold"] = 3
    client.post("/v1/deployments", json={"graph": changed})
    rejected = client.post("/v1/deployments", json={"graph": {"nodes": []}})
    same = client.post("/v1/deployments", json={"graph": changed})
    rolled = client.post("/v1/deployments/rollback", json={})

    assert first.status_code == 201 and first.json()["revision"] == 1
    assert rejected.status_code == 422
    assert same.status_code == 200 and same.json()["revision"] == 2
    assert client.get("/v1/deployments/1").json()["note"] == "demo"
    assert client.get("/v1/deployments/99").status_code == 404
    assert rolled.status_code == 201 and rolled.json()["rollback_of"] == 1
    history = client.get("/v1/deployments").json()
    assert history["active_revision"] == 3
    assert [r["revision"] for r in history["revisions"]] == [3, 2, 1]


def test_cli_run_replays_video_and_stores_events(tmp_path, test_video, monkeypatch, capsys):
    monkeypatch.setenv("VI_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        code = cli.main(["run", str(DEMO_GRAPH), "--video", str(test_video), "--stride", "0.25"])
    finally:
        get_settings.cache_clear()

    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert code == 0
    assert [p["category"] for p in printed] == ["motion_started", "motion_stopped"]
    events = TestClient(create_app(Settings(data_dir=tmp_path))).get("/v1/events").json()
    assert sorted(e["category"] for e in events) == ["motion_started", "motion_stopped"]


def test_cli_reports_bad_input_with_exit_code_2(tmp_path, capsys):
    assert cli.main(["run", str(DEMO_GRAPH), "--video", str(tmp_path / "none.avi")]) == 2
    assert "not found" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert cli.main(["validate", str(bad)]) == 2
    assert "cannot read" in capsys.readouterr().err
    latin = tmp_path / "latin.json"
    latin.write_bytes(b"\xff\xfe{")
    assert cli.main(["validate", str(latin)]) == 2
