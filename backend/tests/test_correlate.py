"""Correlation, inspections, procedure keys, storage and metrics (V P4).

Synthetic events and observations: logic only, never model accuracy."""

import dataclasses
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient
from nodes.test_ask_nodes import FakeVision
from nodes.test_video_nodes import run

import app.nodes  # noqa: F401 - registers built-in nodes
from app.core.settings import Settings
from app.logic.correlate import MAX_OPEN, Deduper, InspectionPolicy, Inspector
from app.logic.process import CycleManager, RecipeStep
from app.main import create_app
from app.metrics.calendar import Calendar
from app.metrics.compute import MetricSpec, compute, state_intervals
from app.models.catalog import default_catalog
from app.platform.context import ExecutionMode, Services
from app.platform.engine import Engine, NodeStatus
from app.platform.filters import EventFilter
from app.platform.graph import GraphError, compile_graph, parse_graph
from app.platform.observations import (
    Observation,
    StateUpdate,
    Transition,
    Validity,
    ValueType,
    inspection_id_for,
)
from app.platform.registry import default_registry
from app.platform.types import Clip, Event, EventCategory, VerificationStatus
from app.storage.db import downgrade_database, make_engine, upgrade_database
from app.storage.events import EventStore
from app.storage.records import RecordStore, RevisionConflict

CHANGED, EXITED = EventCategory.STATE_CHANGED, EventCategory.ZONE_EXITED


def closing(camera: str, ts: float, entity: str = "item", oid: str | None = None) -> Event:
    return Event(CHANGED, ts, camera, event_id=oid or f"{camera}-{ts}-{entity}",
                 observed_action="lid", track_id=entity, subject="state:lid_closed",
                 evidence={"to": True, "entity_id": entity, "monitor_id": "lid"})


def deduper(**kw) -> Deduper:
    base = {"where": EventFilter(categories=[CHANGED]), "key": "entity", "window_s": 2.0,
            "wait_s": 3.0, "name": "station-lid"}
    return Deduper(**{**base, **kw})


# --- dedupe ----------------------------------------------------------------------------------


def test_two_detections_of_one_occurrence_count_once():
    d = deduper()
    assert d.feed(10, [closing("cam0", 10.0), closing("cam1", 10.8)], "n") == []
    [event] = d.feed(13, [], "n")
    assert event.category is CHANGED and event.camera_id == "@fused"
    assert {s["camera_id"] for s in event.evidence["occurrence_sources"]} == {"cam0", "cam1"}
    assert event.observed_action == "station-lid" and event.ts == 10.0
    again = deduper()
    again.feed(10, [closing("cam0", 10.0), closing("cam1", 10.8)], "n")
    assert again.feed(13, [], "n")[0].event_id == event.event_id  # retry-safe id


def test_nearby_but_distinct_occurrences_stay_separate():
    d = deduper()
    # one camera, two closings 1 s apart: two occurrences, not one
    d.feed(10, [closing("cam0", 10.0), closing("cam0", 11.0, oid="second")], "n")
    assert len(d.feed(14, [], "n")) == 2
    # two items closing at the same moment: never merged by time alone
    e = deduper()
    e.feed(10, [closing("cam0", 10.0, "a"), closing("cam1", 10.0, "b")], "n")
    assert len(e.feed(14, [], "n")) == 2


def test_dedupe_wait_must_cover_window():
    with pytest.raises(GraphError, match="wait_s"):
        compile_graph(parse_graph({"nodes": [{"id": "c", "type": "logic.correlate_events",
                                              "params": {"window_s": 5, "wait_s": 1}}]}),
                      default_registry)


# --- inspections -----------------------------------------------------------------------------


def exit_event(ts: float, cycle: str | None = None, oid: str | None = None) -> Event:
    return Event(EXITED, ts, "cam0", event_id=oid or f"exit-{ts}", subject="object:item",
                 track_id="7", zone_id="station", cycle_id=cycle)


def state(ts: float, value, transition=Transition.ESTABLISHED, *, effective=None, cycle=None,
          last=None) -> StateUpdate:
    return StateUpdate("lid", "st", "item", "lid_closed", ts, value if transition in (
        Transition.ESTABLISHED, Transition.CHANGED) else None, transition,
        effective_ts=effective if effective is not None else ts, confirmed_ts=ts,
        last_supported_ts=last if last is not None else ts, cycle_id=cycle,
        cameras=("@fused",), evidence_ids=("e1", "e2"))


def inspector(**kw) -> Inspector:
    base = dict(where=EventFilter(categories=[EXITED]), monitor_id="lid",
                predicate="lid_closed", expected="true", deadline_s=5.0, name="exit")
    return Inspector(InspectionPolicy(**{**base, **kw}))


def outcomes(events) -> list[tuple[str, str | None]]:
    return [(e.category.value, e.evidence.get("outcome")) for e in events]


def test_confirmed_state_at_the_exit_passes_or_fails():
    i = inspector()
    out = i.feed(10, [exit_event(10)], [state(5, True)], [], "n")
    assert outcomes(out) == [("inspection_started", None), ("inspection_resolved", "passed")]
    assert out[1].verification is VerificationStatus.VERIFIED
    assert out[0].evidence["inspection_id"] == out[1].evidence["inspection_id"] == \
        inspection_id_for("exit-10")
    j = inspector()
    assert outcomes(j.feed(10, [exit_event(10)], [state(5, False)], [], "n"))[1] == \
        ("inspection_resolved", "failed")


def test_a_late_confirmation_from_earlier_evidence_still_counts():
    i = inspector()
    assert outcomes(i.feed(10, [exit_event(10)], [], [], "n")) == [("inspection_started", None)]
    out = i.feed(12, [], [state(12, True, effective=9.5)], [], "n")
    assert outcomes(out) == [("inspection_resolved", "passed")]


def test_unknown_and_missed_by_the_deadline():
    i = inspector()
    i.feed(10, [exit_event(10)], [], [], "n")
    assert i.feed(14.9, [], [], [], "n") == []
    [missed] = i.feed(15, [], [], [], "n")
    assert missed.evidence["outcome"] == "missed"
    assert missed.verification is VerificationStatus.MISSED
    j = inspector()
    j.feed(10, [exit_event(10)], [state(9, None, Transition.NONE)], [], "n")
    [unknown] = j.feed(15, [], [], [], "n")
    assert unknown.evidence["outcome"] == "unknown"


def test_expired_state_does_not_cover_the_exit():
    i = inspector()
    i.feed(1, [], [state(1, True), state(9, None, Transition.EXPIRED, last=4)], [], "n")
    out = i.feed(10, [exit_event(10)], [], [], "n")
    assert outcomes(out) == [("inspection_started", None)]  # unknown at 10: waits, no pass


def test_another_cycles_state_never_decides():
    i = inspector()
    i.feed(10, [exit_event(10, cycle="c2")], [state(5, True, cycle="c1")], [], "n")
    [end] = i.feed(15, [], [], [], "n")
    assert end.evidence["outcome"] != "passed"


def obs(trigger_id: str, value=True, validity=Validity.VALID) -> Observation:
    return Observation(observation_id=f"o-{trigger_id}-{value}-{validity.value}", request_id="r",
                       monitor_id="lid", station_id="st", entity_id="item", camera_id="cam0",
                       source_session="s", predicate="lid_closed",
                       value=value if validity is Validity.VALID else None,
                       value_type=ValueType.BOOL, validity=validity, t_start=10.5, t_end=10.5,
                       completed_ts=12, trigger_event_id=trigger_id,
                       inspection_id=inspection_id_for(trigger_id), synthetic=True)


def test_observation_inspections_and_late_answers():
    i = inspector(resolve="observation")
    i.feed(10, [exit_event(10, oid="t1"), exit_event(11, oid="t2")], [], [], "n")
    out = i.feed(12, [], [], [obs("t1", True), obs("t2", validity=Validity.UNOBSERVABLE)], "n")
    assert outcomes(out) == [("inspection_resolved", "passed")]
    [t2] = i.feed(16, [], [], [], "n")
    assert t2.evidence["outcome"] == "unknown" and t2.evidence["inspection_id"] == \
        inspection_id_for("t2")
    # a late answer for t1 never reopens it and never attaches to another inspection
    i.feed(17, [exit_event(17, oid="t3")], [], [], "n")
    assert i.feed(18, [], [], [obs("t1", False)], "n") == [] and i.late == 1
    assert inspection_id_for("t3") in i.open and i.open[inspection_id_for("t3")].observations == []


def test_every_inspection_resolves_even_under_overload():
    i = inspector(deadline_s=1000)
    out = i.feed(1, [exit_event(float(k), oid=f"x{k}") for k in range(MAX_OPEN + 2)], [], [], "n")
    resolved = [e for e in out if e.category is EventCategory.INSPECTION_RESOLVED]
    assert len(resolved) == 2 and all(e.evidence["outcome"] == "missed" for e in resolved)
    assert len(i.open) == MAX_OPEN


def test_inspect_needs_the_right_wires():
    with pytest.raises(GraphError, match="states input"):
        compile_graph(parse_graph({"nodes": [
            {"id": "w", "type": "input.window"}, {"id": "m", "type": "inference.motion"},
            {"id": "e", "type": "logic.event_on_change"},
            {"id": "c", "type": "logic.correlate_events", "params": {"mode": "inspect"}}],
            "edges": [{"source": "w", "source_port": "clip", "target": "m", "target_port": "clip"},
                      {"source": "m", "source_port": "motion", "target": "e",
                       "target_port": "signal"},
                      {"source": "e", "source_port": "events", "target": "c",
                       "target_port": "events"}]}), default_registry)


@pytest.fixture
def vision(monkeypatch):
    fake = FakeVision("yes")
    models = dict(default_catalog._entries["ask_image"])
    for model_id, entry in models.items():
        models[model_id] = dataclasses.replace(entry, build=lambda params, v=fake: v)
    monkeypatch.setitem(default_catalog._entries, "ask_image", models)
    return fake


def test_the_inspection_id_travels_through_the_vision_model(vision):
    trigger = exit_event(1.0, oid="trig")
    clip = Clip("cam0", np.zeros((30, 8, 8, 3), np.uint8), np.arange(30) / 10)
    ev, _ = run("select.evidence_window", {"events": [trigger], "clip": clip},
                {"where": {"categories": ["zone_exited"]}, "delay_s": 0.2})
    preds, _ = run("inference.observe", {"evidence": ev["evidence"]})
    observations, _ = run("logic.validate_observations", {"predictions": preds["predictions"]})
    o = observations["observations"].items[0]
    assert o.inspection_id == inspection_id_for("trig") and o.trigger_event_id == "trig"
    out, ctx = run("logic.correlate_events", {"events": [trigger]},
                   {"mode": "inspect", "resolve": "observation", "deadline_s": 5}, tick_ts=1)
    resolved, _ = run("logic.correlate_events", {"observations": observations["observations"]},
                      {"mode": "inspect", "resolve": "observation"}, state=ctx.state, tick_ts=2)
    assert outcomes(resolved["events"]) == [("inspection_resolved", "passed")]


# --- procedures --------------------------------------------------------------------------------


def step(name: str, ts: float, camera="cam0", entity=None, kind=EventCategory.ACTION_STARTED):
    return Event(kind, ts, camera, observed_action=name, track_id=entity)


def recipe(**kw) -> CycleManager:
    return CycleManager([RecipeStep("a"), RecipeStep("b"), RecipeStep("c")], recipe_id="r",
                        timeout_s=60, **kw)


def test_cycles_stay_camera_keyed_by_default_and_follow_an_entity_when_asked():
    legacy = recipe()
    legacy.feed(1, [step("a", 1, "cam0"), step("b", 2, "cam1")])
    assert len(legacy.cycles) == 2  # as before: one cycle per camera
    keyed = recipe(cycle_key="entity")
    out = keyed.feed(3, [step("a", 1, "cam0", "box"), step("b", 2, "cam1", "box"),
                         step("c", 3, "cam0", "box", EventCategory.ACTION_COMPLETED)])
    assert len(keyed.cycles) == 1
    out = keyed.feed(4, [step("c", 4, "cam1", "box"),
                         step("c", 4.5, "cam1", "box", EventCategory.ACTION_COMPLETED)])
    done = [e for e in out if e.category is EventCategory.PRODUCT_COMPLETED]
    assert len(done) == 1 and done[0].verification is VerificationStatus.VERIFIED


def test_a_step_missed_while_not_visible_is_unverified():
    m = recipe(visibility_gaps=True)
    gap = Event(EventCategory.STATE_UNKNOWN, 1.5, "cam0")
    out = m.feed(4, [step("a", 1), gap, step("c", 3),
                     step("c", 3.5, kind=EventCategory.ACTION_COMPLETED)])
    missing = [e for e in out if e.category is EventCategory.POSSIBLE_MISSING_STEP]
    assert missing[0].verification is VerificationStatus.INSUFFICIENT_EVIDENCE
    done = [e for e in out if e.category is EventCategory.PRODUCT_COMPLETED][0]
    assert done.verification is VerificationStatus.UNKNOWN and done.evidence["unverified"] == ["b"]


def test_a_cycle_after_restart_does_not_blame_earlier_steps():
    m = recipe(restart_unverified=True)
    out = m.feed(2, [step("b", 2)])
    missing = [e for e in out if e.category is EventCategory.POSSIBLE_MISSING_STEP]
    assert missing[0].verification is VerificationStatus.INSUFFICIENT_EVIDENCE
    legacy = recipe()
    out = legacy.feed(2, [step("b", 2)])
    assert [e for e in out if e.category is EventCategory.POSSIBLE_MISSING_STEP][0] \
        .verification is VerificationStatus.DEVIATION


# --- storage ---------------------------------------------------------------------------------


@pytest.fixture
def records(tmp_path) -> RecordStore:
    engine = make_engine(f"sqlite:///{(tmp_path / 'r.db').as_posix()}")
    upgrade_database(engine)
    return RecordStore(engine, keep_observations_days=1, keep_results_days=2)


def test_records_are_written_once(records):
    o = obs("t1")
    assert records.write_observations([o, o], station_id="st", deployment_revision=1) == 1
    assert records.write_observations([o], station_id="st", deployment_revision=1) == 0
    update = state(5, True)
    assert records.write_transitions([update, update], deployment_revision=1) == 1
    assert records.write_transitions([state(6, None, Transition.NONE)], deployment_revision=1) == 0


def inspection_events(outcome="passed"):
    i = inspector()
    started = i.feed(10, [exit_event(10)], [], [], "n")
    resolved = i.feed(11, [], [state(11, outcome == "passed", effective=9)], [], "n")
    return started, resolved


def test_inspections_open_resolve_and_keep_corrections(records):
    started, resolved = inspection_events()
    records.write_inspection_events(started, station_id="st", deployment_revision=1)
    iid = started[0].evidence["inspection_id"]
    assert records.get(iid)["status"] == "open"
    records.write_inspection_events(resolved, station_id="st", deployment_revision=1)
    got = records.get(iid)
    assert got["status"] == "passed" and got["revision"] == 0
    fixed = records.correct(iid, status="failed", reason="lid was ajar", reviewer="qa",
                            base_revision=0)
    assert fixed["status"] == "failed" and fixed["machine_status"] == "passed"
    assert fixed["revisions"][0]["previous_status"] == "passed"
    # retrying the same correction is fine; a stale base is refused
    assert records.correct(iid, status="failed", reason="lid was ajar", reviewer="qa",
                           base_revision=0)["revision"] == 1
    with pytest.raises(RevisionConflict):
        records.correct(iid, status="passed", reason="no", reviewer="other", base_revision=0)
    # the monitor resending its result never overwrites the person
    records.write_inspection_events(resolved, station_id="st", deployment_revision=1)
    assert records.get(iid)["status"] == "failed"


def test_open_inspections_are_missed_after_a_restart(records):
    started, _ = inspection_events()
    records.write_inspection_events(started, station_id="st", deployment_revision=1)
    assert records.close_open("st", "monitoring restarted") == 1
    got = records.get(started[0].evidence["inspection_id"])
    assert got["status"] == "missed" and got["reason"] == "monitoring restarted"


def test_retention_prunes_old_records(records):
    records.write_observations([obs("t1")], station_id="st", deployment_revision=None)
    started, resolved = inspection_events()
    records.write_inspection_events(started + resolved, station_id="st", deployment_revision=1)
    assert records.prune()["observations"] == 0
    later = datetime.now(UTC) + timedelta(days=3)
    removed = records.prune(later)
    assert removed["observations"] == 1 and removed["inspections"] == 1


def test_migration_0005_goes_down_and_up(tmp_path):
    engine = make_engine(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    upgrade_database(engine)
    downgrade_database(engine, "0004")
    from sqlalchemy import inspect
    assert "inspections" not in inspect(engine).get_table_names()
    assert "events" in inspect(engine).get_table_names()
    upgrade_database(engine)
    assert "inspections" in inspect(engine).get_table_names()


def test_store_records_node_writes_when_deployed_and_never_in_preview(records):
    graph = compile_graph(parse_graph({"nodes": [
        {"id": "rec", "type": "input.observations"},
        {"id": "store", "type": "result.store_records"}],
        "edges": [{"source": "rec", "source_port": "observations", "target": "store",
                   "target_port": "observations"}]}), default_registry)

    class Reader:
        def due(self, reader_id, until_ts):
            return [obs("t9")]

    preview = Engine(graph, Services(records=records, observations=Reader()),
                     ExecutionMode.PREVIEW)
    assert preview.tick(1).runs["store"].status is NodeStatus.PREVIEW_BLOCKED
    deployed = Engine(graph, Services(records=records, observations=Reader()))
    assert deployed.tick(1).runs["store"].status is NodeStatus.OK
    assert records.write_observations([obs("t9")], station_id="station-1",
                                      deployment_revision=None) == 0


def test_inspection_api_lists_shows_and_corrects(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path / "data"))) as client:
        store: RecordStore = client.app.state.records
        started, resolved = inspection_events("failed")
        store.write_inspection_events(started + resolved, station_id="st", deployment_revision=1)
        iid = started[0].evidence["inspection_id"]
        listed = client.get("/v1/inspections", params={"status": "failed"}).json()
        assert [r["inspection_id"] for r in listed["inspections"]] == [iid]
        body = {"status": "passed", "reason": "seen closed on cam1", "reviewer": "qa",
                "base_revision": 0}
        assert client.post(f"/v1/inspections/{iid}/revisions", json=body).json()["status"] == \
            "passed"
        assert client.post(f"/v1/inspections/{iid}/revisions",
                           json={**body, "reason": "other"}).status_code == 409
        assert client.get("/v1/inspections/nope").status_code == 404
        assert client.get(f"/v1/inspections/{iid}").json()["revisions"][0]["reviewer"] == "qa"


# --- metrics ---------------------------------------------------------------------------------


def stored(events, tmp_path) -> list[dict]:
    engine = make_engine(f"sqlite:///{(tmp_path / 'e.db').as_posix()}")
    upgrade_database(engine)
    store = EventStore(engine)
    store.write(events, station_id="st", deployment_revision=1)
    store.write(events, station_id="st", deployment_revision=1)  # a retry adds nothing
    start = datetime.now(UTC) - timedelta(hours=1)
    rows, _ = store.between(start, start + timedelta(hours=2))
    return rows


def window():
    start = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    return start, start + timedelta(hours=3)


def test_rate_and_retry_safe_counts(tmp_path):
    _, resolved_pass = inspection_events("passed")
    late = inspector()
    late.feed(20, [exit_event(20, oid="x")], [], [], "m")
    missed = late.feed(26, [], [], [], "m")  # nothing came: missed
    rows = stored(resolved_pass + missed, tmp_path)
    start, end = window()
    spec = MetricSpec(name="failure", measure="rate",
                      where=EventFilter(categories=[EventCategory.INSPECTION_RESOLVED]),
                      rate_of=EventFilter(verification=[VerificationStatus.VERIFIED]))
    result = compute(spec, rows, start, end, Calendar(None, []))
    assert result["total"] == 50.0 and result["unit"] == "%"
    count = compute(MetricSpec(name="n"), rows, start, end, Calendar(None, []))
    assert count["total"] == 2  # written twice, counted once


def test_state_time_excludes_unknown(tmp_path):
    now = datetime.now(UTC).timestamp()
    base = {"track_id": "item", "subject": "state:lid_closed", "camera_id": "@fused"}

    def row(cat, ts, **ev):
        return {**base, "category": cat, "ts": now - 3600 + ts,
                "evidence": {"monitor_id": "lid", **ev}}

    rows = [row("state_established", 0, to=True),
            row("state_unknown", 400, last_supported_ts=now - 3600 + 300),
            row("state_established", 600, to=True), row("state_changed", 900, to=False)]
    intervals = state_intervals(rows, "true", now)
    assert sum(e - s for s, e, _ in intervals) == pytest.approx(600)  # 300 + 300, not 900


def test_metric_rate_needs_its_filter():
    with pytest.raises(ValueError):
        MetricSpec(name="x", measure="rate")


def test_inspection_metrics_follow_corrections(records):
    started, resolved = inspection_events("failed")
    records.write_inspection_events(started + resolved, station_id="st", deployment_revision=1)
    start, end = window()
    spec = MetricSpec(name="pass", measure="rate", source="inspections",
                      where=EventFilter(categories=[EventCategory.INSPECTION_RESOLVED]),
                      rate_of=EventFilter(verification=[VerificationStatus.VERIFIED]))
    rows, _ = records.inspections_between(start, end)
    assert compute(spec, rows, start, end, Calendar(None, []))["total"] == 0.0
    records.correct(started[0].evidence["inspection_id"], status="passed", reason="cam1 view",
                    reviewer="qa", base_revision=0)
    rows, _ = records.inspections_between(start, end)
    assert compute(spec, rows, start, end, Calendar(None, []))["total"] == 100.0
