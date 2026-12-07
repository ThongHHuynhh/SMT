"""Event manager: every event of a tick in, levels out, alert records with cooldown."""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError
from sqlalchemy import inspect

import app.nodes  # noqa: F401 - registers built-in nodes
from app.core.settings import Settings
from app.logic.policy import PolicyRule, render
from app.main import create_app
from app.platform.context import ExecutionMode, NodeContext, Services
from app.platform.engine import Engine, NodeStatus
from app.platform.filters import EventFilter
from app.platform.graph import GraphError, compile_graph, parse_graph
from app.platform.registry import Port, Registry, Stage, default_registry
from app.platform.types import Event, EventCategory, PortType
from app.storage.alerts import AlertStatus, AlertStore
from app.storage.db import downgrade_database, make_engine, upgrade_database
from app.storage.events import EventStore

C = EventCategory
ENTER = EventFilter(categories=[C.ZONE_ENTERED], zone_id="press")


class Emit(BaseModel):
    events: list[dict[str, Any]] = []  # by tick: {"tick": ts, ...event fields}


def _emitter(ctx: NodeContext, inputs: dict, params: Emit) -> dict:
    return {"events": [Event(**{k: v for k, v in e.items() if k != "tick"})
                       for e in params.events if e["tick"] == ctx.tick_ts]}


def _registry() -> Registry:
    registry = Registry()
    registry.node("test.emit", stage=Stage.INPUT, title="Emit", params=Emit,
                  outputs=(Port("events", PortType.EVENTS),))(_emitter)
    for node_type in ("logic.merge_events", "result.event_manager", "result.event_store"):
        spec = default_registry.get(node_type)
        assert spec is not None
        registry.register(spec)
    return registry


def zone(ts: float, track: str = "1", zone_id: str = "press", event_id: str | None = None,
         tick: float | None = None) -> dict[str, Any]:
    out = {"tick": ts if tick is None else tick, "category": C.ZONE_ENTERED, "ts": ts,
           "camera_id": "cam0", "subject": "hand:right", "track_id": track, "zone_id": zone_id}
    if event_id:
        out["event_id"] = event_id
    return out


def rules(*items: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"name": "press-hand", "when": ENTER.model_dump(mode="json"), "level": "alert",
             "message": "Hand in {zone} ({subject})", **item} for item in items] or []


def graph(emitted: list[dict[str, Any]], policy: list[dict[str, Any]], *,
          store_all: bool = False, extra_nodes: list[dict[str, Any]] | None = None,
          edges: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"nodes": [
        {"id": "manager", "type": "result.event_manager",
         "params": {"rules": policy, "store_all": store_all}},  # listed first: still runs last
        {"id": "a", "type": "test.emit", "params": {"events": emitted}},
        *(extra_nodes or []),
    ], "edges": edges or []}


@pytest.fixture
def stores(tmp_path):
    engine = make_engine(f"sqlite:///{(tmp_path / 'vi.db').as_posix()}")
    upgrade_database(engine)
    return EventStore(engine), AlertStore(engine)


def run(raw: dict[str, Any], stores, ticks: list[float],
        mode: ExecutionMode = ExecutionMode.DEPLOYED) -> Engine:
    events, alerts = stores
    compiled = compile_graph(parse_graph(raw), _registry())
    engine = Engine(compiled, Services(station_id="s1", events=events, alerts=alerts), mode)
    for ts in ticks:
        result = engine.tick(ts)
        assert not result.failed, result.runs
    return engine


# -- graph and engine -----------------------------------------------------------------------

def test_manager_gets_every_event_once_and_runs_last(stores):
    shared = zone(1.0, event_id="shared")
    raw = graph([shared, zone(1.0, track="2", event_id="other")], rules({}), extra_nodes=[
        {"id": "b", "type": "test.emit", "params": {"events": [shared]}},
        {"id": "merge", "type": "logic.merge_events"}],
        edges=[{"source": "a", "source_port": "events", "target": "merge", "target_port": "a"},
               {"source": "b", "source_port": "events", "target": "merge", "target_port": "b"}])
    compiled = compile_graph(parse_graph(raw), _registry())
    assert compiled.nodes[-1].id == "manager"

    run(raw, stores, [1.0])
    events, alerts = stores
    assert sorted(e["event_id"] for e in events.recent()) == ["other", "shared"]
    assert len(alerts.list()) == 2  # two tracks


def test_graph_refuses_two_managers_and_a_wired_manager():
    two = graph([], [], extra_nodes=[{"id": "m2", "type": "result.event_manager"}])
    with pytest.raises(GraphError, match="only one"):
        compile_graph(parse_graph(two), _registry())
    wired = graph([], [], edges=[{"source": "a", "source_port": "events",
                                  "target": "manager", "target_port": "events"}])
    with pytest.raises(GraphError, match="remove the wire"):
        compile_graph(parse_graph(wired), _registry())


def test_preview_saves_nothing(stores):
    engine = run(graph([zone(1.0)], rules({})), stores, [], ExecutionMode.PREVIEW)
    result = engine.tick(1.0)
    assert result.runs["manager"].status is NodeStatus.PREVIEW_BLOCKED
    events, alerts = stores
    assert events.recent() == [] and alerts.list() == []


def test_catalogue_marks_the_manager():
    spec = default_registry.get("result.event_manager")
    assert spec is not None and spec.to_dict()["all_events"] is True


# -- policy ---------------------------------------------------------------------------------

def test_first_matching_rule_decides_and_info_is_stored_without_an_alert(stores):
    emitted = [zone(1.0), zone(1.0, zone_id="tray"),
               {"tick": 1.0, "category": C.IDLE_STARTED, "ts": 1.0, "camera_id": "cam0"}]
    policy = [
        {"name": "press", "when": ENTER.model_dump(mode="json"), "level": "alert"},
        {"name": "any-zone", "when": {"categories": ["zone_entered"]}, "level": "info"},
    ]
    run(graph(emitted, policy), stores, [1.0])
    events, alerts = stores
    assert sorted(e["zone_id"] or "-" for e in events.recent()) == ["press", "tray"]  # idle not
    assert [(a["rule"], a["level"]) for a in alerts.list()] == [("press", "alert")]


def test_store_all_keeps_unmatched_events(stores):
    emitted = [zone(1.0), {"tick": 1.0, "category": C.IDLE_STARTED, "ts": 1.0,
                           "camera_id": "cam0"}]
    run(graph(emitted, rules({}), store_all=True), stores, [1.0])
    assert len(stores[0].recent()) == 2


def test_message_fills_known_fields_only():
    rule = PolicyRule(name="r", message="{zone} {subject} {nope} {subject.__class__} {score}")
    event = Event(C.ZONE_ENTERED, 1.0, "cam0", subject="hand:left", zone_id="press")
    assert render(rule, event) == "press hand:left {nope} {subject.__class__} -"
    assert render(PolicyRule(name="r"), event) == "r"


def test_rule_names_must_be_unique():
    spec = default_registry.get("result.event_manager")
    assert spec is not None
    with pytest.raises(ValidationError, match="unique"):
        spec.params.model_validate({"rules": [{"name": "x"}, {"name": "x"}]})


# -- cooldown -------------------------------------------------------------------------------

def test_repeats_within_cooldown_merge_per_track(stores):
    emitted = [zone(1.0), zone(5.0), zone(5.0, track="2"), zone(40.0)]
    run(graph(emitted, rules({"cooldown_s": 10})), stores, [1.0, 5.0, 40.0])
    alerts = sorted(stores[1].list(), key=lambda a: (a["track_id"], a["first_ts"]))
    assert [(a["track_id"], a["count"], a["first_ts"], a["last_ts"]) for a in alerts] == [
        ("1", 2, 1.0, 5.0), ("1", 1, 40.0, 40.0), ("2", 1, 5.0, 5.0)]
    assert alerts[0]["message"] == "Hand in press (hand:right)"


def test_zero_cooldown_makes_every_event_an_alert(stores):
    run(graph([zone(1.0), zone(1.5)], rules({"cooldown_s": 0})), stores, [1.0, 1.5])
    assert len(stores[1].list()) == 2


def test_a_closed_alert_is_never_bumped(stores):
    events, alerts = stores
    emitted = [zone(1.0), zone(2.0)]
    compiled = compile_graph(parse_graph(graph(emitted, rules({}))), _registry())
    engine = Engine(compiled, Services(events=events, alerts=alerts), ExecutionMode.DEPLOYED)
    engine.tick(1.0)
    first = alerts.list()[0]["alert_id"]
    alerts.set_status(first, AlertStatus.CLOSED)
    engine.tick(2.0)
    rows = {a["alert_id"]: a for a in alerts.list()}
    assert rows[first]["count"] == 1 and len(rows) == 2


def test_late_repeat_keeps_the_latest_event(stores):
    emitted = [zone(5.0, event_id="e5"), zone(3.0, event_id="e3", tick=6.0)]
    run(graph(emitted, rules({})), stores, [5.0, 6.0])
    [alert] = stores[1].list()
    assert (alert["count"], alert["last_ts"], alert["last_event_id"]) == (2, 5.0, "e5")


def test_source_restart_starts_new_alerts(stores):
    emitted = [zone(5.0), zone(1.0, tick=1.0)]
    run(graph(emitted, rules({"cooldown_s": 100})), stores, [5.0, 1.0])  # replay restarted
    assert len(stores[1].list()) == 2


# -- store and API --------------------------------------------------------------------------

def test_status_changes(stores):
    run(graph([zone(1.0)], rules({})), stores, [1.0])
    alerts = stores[1]
    alert_id = alerts.list()[0]["alert_id"]
    acked = alerts.set_status(alert_id, AlertStatus.ACKNOWLEDGED)
    assert acked["status"] == "acknowledged" and acked["acknowledged_at"]
    assert alerts.set_status(alert_id, AlertStatus.ACKNOWLEDGED)["status"] == "acknowledged"
    assert alerts.set_status(alert_id, AlertStatus.CLOSED)["closed_at"]
    with pytest.raises(ValueError, match="closed"):
        alerts.set_status(alert_id, AlertStatus.ACKNOWLEDGED)
    with pytest.raises(ValueError):
        alerts.set_status(alert_id, AlertStatus.OPEN)
    assert alerts.list(status=[AlertStatus.OPEN]) == []


def test_alerts_api(tmp_path):
    client = TestClient(create_app(Settings(data_dir=tmp_path)))
    engine = make_engine(Settings(data_dir=tmp_path).resolved_database_url)
    run(graph([zone(1.0)], rules({"level": "warn"})),
        (EventStore(engine), AlertStore(engine)), [1.0])
    listed = client.get("/v1/alerts", params={"status": "open", "level": "warn"}).json()
    [alert] = listed["alerts"]
    assert client.get("/v1/alerts", params={"level": "alert"}).json()["alerts"] == []
    path = f"/v1/alerts/{alert['alert_id']}"
    assert client.post(f"{path}/acknowledge").json()["status"] == "acknowledged"
    assert client.post(f"{path}/close").json()["status"] == "closed"
    assert client.post(f"{path}/acknowledge").status_code == 409
    assert client.post("/v1/alerts/nope/close").status_code == 404
    assert client.get("/v1/alerts", params={"status": "bogus"}).status_code == 422


def test_downgrade_to_0003_drops_alerts(tmp_path):
    engine = make_engine(f"sqlite:///{(tmp_path / 'vi.db').as_posix()}")
    upgrade_database(engine)
    assert "alerts" in inspect(engine).get_table_names()
    downgrade_database(engine, "0003")
    assert "alerts" not in inspect(engine).get_table_names()
    upgrade_database(engine)
    assert "alerts" in inspect(engine).get_table_names()


def test_repeats_in_one_tick_merge_and_follow_a_closed_alert(stores):
    events, alerts = stores
    emitted = [zone(1.0), zone(2.0, tick=3.0), zone(2.5, tick=3.0)]
    compiled = compile_graph(parse_graph(graph(emitted, rules({}))), _registry())
    engine = Engine(compiled, Services(events=events, alerts=alerts), ExecutionMode.DEPLOYED)
    engine.tick(1.0)
    first = alerts.list()[0]["alert_id"]
    alerts.set_status(first, AlertStatus.CLOSED)
    engine.tick(3.0)  # both repeats aim at the closed alert: one new alert takes both
    engine.tick(4.0)
    rows = {a["alert_id"]: a for a in alerts.list()}
    [new] = [a for a in rows.values() if a["alert_id"] != first]
    assert (rows[first]["count"], new["count"], new["first_ts"], new["last_ts"]) == (1, 2, 2.0, 2.5)
    assert len(events.recent()) == 3


# -- audit fixes (Codex, W4a) ---------------------------------------------------------------

def test_a_late_repeat_within_cooldown_still_merges(stores):
    emitted = [zone(1.0), zone(5.0, tick=12.0)]  # e.g. a slow model dates its event back
    run(graph(emitted, rules({"cooldown_s": 10})), stores, [1.0, 12.0])
    [alert] = stores[1].list()
    assert (alert["count"], alert["first_ts"], alert["last_ts"]) == (2, 1.0, 5.0)


def test_a_repeat_long_before_the_alert_opens_a_new_one(stores):
    emitted = [zone(100.0), zone(1.0, tick=101.0), zone(95.0, tick=101.0)]
    run(graph(emitted, rules({"cooldown_s": 10})), stores, [100.0, 101.0])
    alerts = sorted(stores[1].list(), key=lambda a: a["first_ts"])
    assert [(a["first_ts"], a["last_ts"], a["count"]) for a in alerts] == [
        (1.0, 1.0, 1), (95.0, 100.0, 2)]


class Flaky:
    def __init__(self, store: AlertStore) -> None:
        self.store, self.fail = store, False

    def raise_alerts(self, ops):
        if self.fail:
            self.fail = False
            raise RuntimeError("database locked")
        return self.store.raise_alerts(ops)


def test_alerts_that_failed_to_save_are_raised_next_tick(stores):
    events, alerts = stores
    flaky = Flaky(alerts)
    emitted = [zone(1.0), zone(10.0), zone(25.0)]
    compiled = compile_graph(parse_graph(graph(emitted, rules({"cooldown_s": 10}))), _registry())
    engine = Engine(compiled, Services(events=events, alerts=flaky), ExecutionMode.DEPLOYED)
    engine.tick(1.0)
    flaky.fail = True
    assert engine.tick(10.0).runs["manager"].status is NodeStatus.FAILED
    assert alerts.list()[0]["count"] == 1  # the failed repeat changed nothing
    assert len(events.recent()) == 2  # but its event is saved
    engine.tick(11.0)  # retried
    [alert] = alerts.list()
    assert (alert["count"], alert["last_ts"]) == (2, 10.0)
    engine.tick(25.0)  # 15 s after the last: a new alert
    assert len(alerts.list()) == 2


def test_services_keeps_its_positional_order(tmp_path):
    services = Services("s", 1, {}, None, tmp_path / "p", tmp_path / "e")
    assert (services.prototypes_dir, services.examples_dir, services.alerts) == (
        tmp_path / "p", tmp_path / "e", None)


def test_a_new_alert_after_a_closed_one_covers_only_its_own_events(stores):
    events, alerts = stores
    emitted = [zone(0.0), zone(30.0), zone(35.0, tick=40.0), zone(5.0, tick=50.0)]
    compiled = compile_graph(parse_graph(graph(emitted, rules({"cooldown_s": 10}))), _registry())
    engine = Engine(compiled, Services(events=events, alerts=alerts), ExecutionMode.DEPLOYED)
    engine.tick(0.0)
    engine.tick(30.0)  # 30 s after 0: its own alert
    newest = max(alerts.list(), key=lambda a: a["first_ts"])["alert_id"]
    alerts.set_status(newest, AlertStatus.CLOSED)
    engine.tick(40.0)  # 35 aims at the closed alert -> a new one covering 35 only
    engine.tick(50.0)  # a late 5 is not near 35: its own alert (only the latest is kept)
    spans = sorted((a["first_ts"], a["last_ts"], a["count"]) for a in alerts.list())
    assert spans == [(0.0, 0.0, 1), (5.0, 5.0, 1), (30.0, 30.0, 1), (35.0, 35.0, 1)]


def test_a_repeat_from_a_slow_model_still_merges(stores):
    emitted = [zone(1.0), zone(5.0, tick=70.0)]  # dated 5, arrives a minute later
    run(graph(emitted, rules({"cooldown_s": 10})), stores, [1.0, 70.0])
    assert [a["count"] for a in stores[1].list()] == [2]


def test_a_retried_event_emitted_again_counts_once(stores):
    events, alerts = stores
    flaky = Flaky(alerts)
    again = zone(10.0, event_id="again")
    emitted = [again, {**again, "tick": 11.0}]
    compiled = compile_graph(parse_graph(graph(emitted, rules({"cooldown_s": 0}))), _registry())
    engine = Engine(compiled, Services(events=events, alerts=flaky), ExecutionMode.DEPLOYED)
    flaky.fail = True
    engine.tick(10.0)
    engine.tick(11.0)
    assert [a["count"] for a in alerts.list()] == [1]


def test_a_retry_survives_a_source_restart(stores):
    events, alerts = stores
    flaky = Flaky(alerts)
    compiled = compile_graph(parse_graph(graph([zone(10.0)], rules({}))), _registry())
    engine = Engine(compiled, Services(events=events, alerts=flaky), ExecutionMode.DEPLOYED)
    flaky.fail = True
    engine.tick(10.0)
    engine.tick(1.0)  # the replay started again
    assert len(alerts.list()) == 1


def test_old_run_retries_stay_out_of_the_new_runs_cooldowns(stores):
    events, alerts = stores
    flaky = Flaky(alerts)
    emitted = [zone(100.0), zone(1.0), zone(2.0), zone(3.0)]
    compiled = compile_graph(parse_graph(graph(emitted, rules({"cooldown_s": 10}))), _registry())
    engine = Engine(compiled, Services(events=events, alerts=flaky), ExecutionMode.DEPLOYED)
    flaky.fail = True
    engine.tick(100.0)
    for ts in (1.0, 2.0, 3.0):  # the replay started again
        engine.tick(ts)
    spans = sorted((a["first_ts"], a["last_ts"], a["count"]) for a in alerts.list())
    assert spans == [(1.0, 3.0, 3), (100.0, 100.0, 1)]


def test_an_event_emitted_on_two_ticks_is_raised_once(stores):
    again = zone(10.0, event_id="again")
    emitted = [again, {**again, "tick": 11.0}]
    run(graph(emitted, rules({"cooldown_s": 0})), stores, [10.0, 11.0])
    assert [a["count"] for a in stores[1].list()] == [1]


def test_new_alerts_wait_while_an_old_run_retry_fails_again(stores):
    events, alerts = stores
    flaky = Flaky(alerts)
    emitted = [zone(100.0), zone(1.0, track="2")]
    compiled = compile_graph(parse_graph(graph(emitted, rules({}))), _registry())
    engine = Engine(compiled, Services(events=events, alerts=flaky), ExecutionMode.DEPLOYED)
    flaky.fail = True
    engine.tick(100.0)
    flaky.fail = True
    engine.tick(1.0)  # restart; the old retry fails again
    engine.tick(2.0)
    assert sorted(a["first_ts"] for a in alerts.list()) == [1.0, 100.0]


def test_a_large_healthy_tick_raises_every_alert(stores):
    emitted = [zone(1.0, track=str(i)) for i in range(1_100)]
    run(graph(emitted, rules({})), stores, [1.0])
    assert len(stores[1].list(limit=1000)) == 1000 and len(stores[0].recent(limit=2000)) == 1100


def test_a_retry_after_restart_still_merges_into_its_runs_alert(stores):
    events, alerts = stores
    flaky = Flaky(alerts)
    emitted = [zone(9.0), zone(10.0), zone(2.0, tick=3.0)]
    compiled = compile_graph(parse_graph(graph(emitted, rules({"cooldown_s": 10}))), _registry())
    engine = Engine(compiled, Services(events=events, alerts=flaky), ExecutionMode.DEPLOYED)
    engine.tick(9.0)
    flaky.fail = True
    engine.tick(10.0)  # the repeat fails
    engine.tick(1.0)  # replay restarts; the repeat joins 9's alert, not this run's
    engine.tick(3.0)
    spans = sorted((a["first_ts"], a["last_ts"], a["count"]) for a in alerts.list())
    assert spans == [(2.0, 2.0, 1), (9.0, 10.0, 2)]


def test_retries_of_two_restarted_runs_stay_apart(stores):
    events, alerts = stores
    flaky = Flaky(alerts)
    emitted = [zone(10.0), zone(2.0, tick=2.0)]
    compiled = compile_graph(parse_graph(graph(emitted, rules({"cooldown_s": 10}))), _registry())
    engine = Engine(compiled, Services(events=events, alerts=flaky), ExecutionMode.DEPLOYED)
    flaky.fail = True
    engine.tick(10.0)  # run A fails
    flaky.fail = True
    engine.tick(2.0)  # run B: A's retry fails again, B's event waits too
    engine.tick(1.0)  # run C
    spans = sorted((a["first_ts"], a["count"]) for a in alerts.list())
    assert spans == [(2.0, 1), (10.0, 1)]


def test_far_apart_repeats_of_a_closed_alert_get_separate_alerts(stores):
    events, alerts = stores
    times = [float(s) for s in range(0, 100, 9)]  # 0 .. 99, each within 10 s of the last
    emitted = [zone(s) for s in times] + [zone(5.0, tick=110.0), zone(95.0, tick=110.0)]
    compiled = compile_graph(parse_graph(graph(emitted, rules({"cooldown_s": 10}))), _registry())
    engine = Engine(compiled, Services(events=events, alerts=alerts), ExecutionMode.DEPLOYED)
    for ts in times:
        engine.tick(ts)
    alerts.set_status(alerts.list()[0]["alert_id"], AlertStatus.CLOSED)
    engine.tick(110.0)  # 5 and 95 both aim at the closed 0-99 alert, 90 s apart
    spans = sorted((a["first_ts"], a["last_ts"], a["count"]) for a in alerts.list())
    assert spans == [(0.0, 99.0, 12), (5.0, 5.0, 1), (95.0, 95.0, 1)]


def test_one_retry_bound_for_every_run(stores, monkeypatch):
    from app.nodes import manager

    monkeypatch.setattr(manager, "MAX_RETRY", 3)
    events, alerts = stores
    flaky = Flaky(alerts)
    emitted = ([zone(10.0, track=str(i)) for i in range(3)]
               + [zone(2.0, track=f"b{i}", tick=2.0) for i in range(3)])
    compiled = compile_graph(parse_graph(graph(emitted, rules({}))), _registry())
    engine = Engine(compiled, Services(events=events, alerts=flaky), ExecutionMode.DEPLOYED)
    flaky.fail = True
    engine.tick(10.0)
    flaky.fail = True
    engine.tick(2.0)  # restart: the old run's 3 retries fail again, the new 3 have no room
    state = engine._states["manager"]
    assert sum(len(p) for _, p in state.retry_old) + len(state.retry) == 3
