"""The node behind each event and per-minute node behaviour (dashboard data, migration 0007)."""
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from app.platform.engine import NodeRun, NodeStatus, stamp_events
from app.platform.registry import Port
from app.platform.types import Event, EventCategory, PortType
from app.storage.db import downgrade_database, make_engine, upgrade_database
from app.storage.events import EventStore
from app.storage.node_stats import NodeStatsRollup, p95
from app.storage.records import RecordStore


def node(node_id: str):
    spec = SimpleNamespace(outputs=(Port("events", PortType.EVENTS), Port("count", PortType.COUNT)))
    return SimpleNamespace(id=node_id, spec=spec)


def ev(**kw) -> Event:
    return Event(EventCategory.COUNTED, 1.0, "cam0", **kw)


def test_the_first_node_to_emit_an_event_is_named_and_passing_it_on_keeps_that_name():
    fresh, passed = ev(), ev(node_id="counter")
    out = stamp_events(node("merge"), {"events": [fresh, passed], "count": 2})
    assert [e.node_id for e in out["events"]] == ["merge", "counter"]
    assert out["events"][0].event_id == fresh.event_id  # same event, now named
    unchanged = {"events": [passed]}
    assert stamp_events(node("merge"), unchanged) is unchanged  # nothing to name: no copy


def test_rollup_counts_runs_times_and_only_the_events_a_node_emitted_per_minute():
    rollup = NodeStatsRollup("st", 3)
    t = 1_800_000_000.0  # a minute boundary
    mine, passed = ev(node_id="count"), ev(node_id="zones")
    rollup.add(t + 1, {"count": NodeRun(NodeStatus.OK, 10.0)},
               {"count": {"events": [mine, passed]}})
    rollup.add(t + 2, {"count": NodeRun(NodeStatus.FAILED, 30.0, "boom")}, {})
    rollup.add(t + 3, {"count": NodeRun(NodeStatus.SKIPPED, 0.0)}, {})
    rollup.add(t + 61, {"count": NodeRun(NodeStatus.OK, 5.0)}, {})
    [row] = rollup.take(t + 61)  # the second minute is still open
    assert row["minute"] == datetime.fromtimestamp(t, UTC)
    assert (row["runs"], row["ok"], row["failed"], row["skipped"]) == (3, 1, 1, 1)
    assert (row["ms_sum"], row["ms_max"], row["events"]) == (40.0, 30.0, 1)
    assert row["last_error"] == "boom"
    assert [r["runs"] for r in rollup.take(None)] == [1]  # None: everything
    assert rollup.take(None) == []


def test_p95_is_a_value_that_was_seen():
    assert p95([]) == 0.0
    assert p95([float(i) for i in range(1, 101)]) == 95.0
    assert p95([3.0]) == 3.0


@pytest.fixture
def engine(tmp_path):
    db = make_engine(f"sqlite:///{(tmp_path / 'r.db').as_posix()}")
    upgrade_database(db)
    return db


def test_a_minute_stored_twice_adds_up_and_old_minutes_are_pruned(engine):
    records = RecordStore(engine, keep_observations_days=1, keep_results_days=2)
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    row = {"station_id": "st", "deployment_revision": 3, "node_id": "count", "minute": now,
           "runs": 2, "ok": 2, "failed": 0, "skipped": 0, "ms_sum": 4.0, "ms_p95": 3.0,
           "ms_max": 3.0, "events": 1, "last_error": None}
    records.write_node_stats([row])
    records.write_node_stats([{**row, "runs": 1, "ok": 0, "failed": 1, "ms_sum": 9.0,
                               "ms_p95": 9.0, "ms_max": 9.0, "last_error": "boom"}])
    [got] = records.node_stats_between(now - timedelta(minutes=1), now + timedelta(minutes=1))
    assert (got["runs"], got["ok"], got["failed"]) == (3, 2, 1)
    assert (got["ms_sum"], got["ms_max"]) == (13.0, 9.0)
    assert got["last_error"] == "boom"
    assert records.node_stats_between(now, now + timedelta(minutes=1), revisions=[4]) == []
    old = {**row, "minute": now - timedelta(days=3)}
    records.write_node_stats([old])
    assert records.prune()["node_stats"] == 1


def test_events_keep_their_node_and_the_column_goes_away_on_downgrade(engine):
    store = EventStore(engine)
    store.write([ev(node_id="count"), ev()], station_id="st", deployment_revision=1)
    assert sorted(str(e["node_id"]) for e in store.recent(limit=10)) == ["None", "count"]
    downgrade_database(engine, "0006")
    upgrade_database(engine)  # and back: older events simply have no node
    assert {e["node_id"] for e in EventStore(engine).recent(limit=10)} == {None}


def test_a_deployment_remembers_its_saved_workflow_and_a_rollback_keeps_it(tmp_path):
    import json

    from fastapi.testclient import TestClient

    from app.core.settings import Settings
    from app.main import REPO_ROOT, create_app

    graph = json.loads((REPO_ROOT / "configs/graphs/motion-demo.json").read_text("utf-8"))
    with TestClient(create_app(Settings(data_dir=tmp_path))) as client:
        first = client.post("/v1/deployments", json={"graph": graph, "workflow": "motion-demo"})
        assert first.json()["workflow"] == "motion-demo"
        changed = {**graph, "name": "other title"}
        assert client.post("/v1/deployments", json={"graph": changed}).json()["workflow"] is None
        back = client.post("/v1/deployments/rollback", json={"revision": 1}).json()
        assert back["workflow"] == "motion-demo"
        assert client.post("/v1/deployments",
                           json={"graph": graph, "workflow": "a/b"}).status_code == 422
        store = client.app.state.deployments
        assert store.get(2).workflow_key == "other title"  # older style: the title
