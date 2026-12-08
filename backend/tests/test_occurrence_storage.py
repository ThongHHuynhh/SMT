"""Stored occurrences and raw answers, corrections, counting and coverage metrics (C6).

Synthetic occurrences: logic only, never model accuracy."""

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

import app.nodes  # noqa: F401 - registers built-in nodes
from app.core.settings import Settings
from app.main import create_app
from app.metrics.calendar import Calendar
from app.metrics.compute import MetricSpec, compute, probe
from app.platform.context import ExecutionMode, NodeContext, Services
from app.platform.engine import Engine, NodeStatus
from app.platform.filters import EventFilter
from app.platform.graph import compile_graph, parse_graph
from app.platform.observations import (
    EvidenceItem,
    OccurrenceBatch,
    OccurrenceStatus,
    OccurrenceUpdate,
    RawResult,
    RawResultBatch,
    Validity,
)
from app.platform.registry import default_registry
from app.platform.types import EventCategory
from app.storage.db import downgrade_database, make_engine, upgrade_database
from app.storage.records import RecordStore, RevisionConflict


def occ(oid: str, status=OccurrenceStatus.CONFIRMED) -> OccurrenceUpdate:
    return OccurrenceUpdate(occurrence_id=oid, monitor_id="out", station_id="st",
                            entity_id="station", action="release", status=status, ts=10,
                            first_ts=5, last_ts=6, completed_ts=5.5, completed_windows=2,
                            cameras=("cam0",), observation_ids=("o1",), synthetic=True)


@pytest.fixture
def records(tmp_path) -> RecordStore:
    engine = make_engine(f"sqlite:///{(tmp_path / 'r.db').as_posix()}")
    upgrade_database(engine)
    return RecordStore(engine, keep_observations_days=1, keep_results_days=2)


def window() -> tuple[datetime, datetime]:
    start = datetime.now(UTC) - timedelta(hours=1)
    return start, start + timedelta(hours=2)


def test_occurrences_are_stored_once_and_corrected_by_revision(records):
    assert records.write_occurrences([occ("a"), occ("a")], station_id="st",
                                     deployment_revision=1) == 1
    # a later decision of the same id never overwrites the stored one
    records.write_occurrences([occ("a", OccurrenceStatus.UNCERTAIN)], station_id="st",
                              deployment_revision=1)
    assert records.occurrence("a")["status"] == "confirmed"
    fixed = records.correct_occurrence("a", status="rejected", reason="hand only, no item",
                                       reviewer="qa", base_revision=0)
    assert fixed["status"] == "rejected" and fixed["machine_status"] == "confirmed"
    assert records.correct_occurrence("a", status="rejected", reason="hand only, no item",
                                      reviewer="qa", base_revision=0)["revision"] == 1
    with pytest.raises(RevisionConflict):
        records.correct_occurrence("a", status="confirmed", reason="x", reviewer="b",
                                   base_revision=0)


def test_release_counts_are_distinct_ids_and_follow_corrections(records):
    records.write_occurrences([occ("a"), occ("b"), occ("c", OccurrenceStatus.UNCERTAIN)],
                              station_id="st", deployment_revision=1)
    records.write_occurrences([occ("a")], station_id="st", deployment_revision=1)  # retry
    start, end = window()
    spec = MetricSpec(name="releases", source="occurrences",
                      where=EventFilter(categories=[EventCategory.OCCURRENCE_CONFIRMED],
                                        action="release"))

    def count() -> float:
        rows, _ = records.occurrences_between(start, end)
        rows = [r for r in rows if (e := probe(r)) is not None and spec.where.matches(e)]
        return compute(spec, rows, start, end, Calendar(None, []))["total"]

    assert count() == 2
    records.correct_occurrence("b", status="rejected", reason="not a release", reviewer="qa",
                               base_revision=0)
    assert count() == 1
    records.correct_occurrence("c", status="confirmed", reason="seen on replay", reviewer="qa",
                               base_revision=0)
    assert count() == 2


def raw_result(rid: str) -> RawResult:
    ev = EvidenceItem("e", rid, "explore", "st", "station", "cam0", "s", (), 1.0, 2.0)
    return RawResult(rid, ev, "text", "A worker lifts a box.", "completed", Validity.VALID,
                     None, "free text: kept, never mapped", "fake", "pv", None, "Describe.",
                     0.1, 3.0)


def test_store_node_writes_occurrences_and_raw_answers_only_when_deployed(records):
    graph = compile_graph(parse_graph({"nodes": [{"id": "store",
                                                  "type": "result.store_records"}]}),
                          default_registry)
    inputs = {"occurrences": OccurrenceBatch((occ("z"),)),
              "raw_results": RawResultBatch((raw_result("r1"),))}
    spec = default_registry.get("result.store_records")
    params = spec.params.model_validate({})
    spec.handler(NodeContext("store", 1.0, ExecutionMode.DEPLOYED,
                             Services(records=records)), inputs, params)
    assert records.occurrence("z")["action"] == "release"
    assert records.write_raw_results([raw_result("r1")], station_id="station-1") == 0
    preview = Engine(graph, Services(records=records), ExecutionMode.PREVIEW)
    assert preview.tick(1).runs["store"].status is NodeStatus.PREVIEW_BLOCKED


def test_retention_prunes_occurrences_and_raw_answers(records):
    records.write_occurrences([occ("a")], station_id="st", deployment_revision=1)
    records.write_raw_results([raw_result("r1")], station_id="st")
    removed = records.prune(datetime.now(UTC) + timedelta(days=3))
    assert removed["occurrences"] == 1 and removed["raw_results"] == 1


def test_migration_0006_goes_down_and_up(tmp_path):
    from sqlalchemy import inspect

    engine = make_engine(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    upgrade_database(engine)
    downgrade_database(engine, "0005")
    tables = inspect(engine).get_table_names()
    assert "occurrences" not in tables and "inspections" in tables
    upgrade_database(engine)
    assert "raw_results" in inspect(engine).get_table_names()


def test_occurrence_api_lists_shows_and_corrects(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path / "data"))) as client:
        store: RecordStore = client.app.state.records
        store.write_occurrences([occ("x1")], station_id="st", deployment_revision=1)
        listed = client.get("/v1/occurrences", params={"status": "confirmed"}).json()
        assert [o["occurrence_id"] for o in listed["occurrences"]] == ["x1"]
        body = {"status": "rejected", "reason": "no item", "reviewer": "qa", "base_revision": 0}
        assert client.post("/v1/occurrences/x1/revisions", json=body).json()["status"] == \
            "rejected"
        assert client.post("/v1/occurrences/x1/revisions",
                           json={**body, "reason": "other"}).status_code == 409
        assert client.get("/v1/occurrences/none").status_code == 404
        shown = client.get("/v1/occurrences/x1").json()
        assert shown["revisions"][0]["previous_status"] == "confirmed"
