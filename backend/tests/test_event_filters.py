import itertools

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import inspect, text

from app import cli
from app.core.settings import Settings
from app.main import create_app
from app.platform.filters import EventFilter
from app.platform.types import Event, EventCategory, VerificationStatus
from app.storage.db import downgrade_database, make_engine, upgrade_database
from app.storage.events import EventStore, glob_to_like

C = EventCategory
EVENTS = [
    Event(C.ZONE_ENTERED, 1.0, "cam0", subject="hand:right", track_id="7", zone_id="tray"),
    Event(C.ZONE_EXITED, 2.0, "cam0", subject="hand:left", track_id="7", zone_id="tray_2"),
    Event(C.ZONE_ENTERED, 3.0, "cam1", subject="person", track_id="12", zone_id="entrance"),
    Event(C.ZONE_DWELL, 4.0, "cam1", subject="Person", track_id="13", zone_id="Entrance"),
    Event(C.ACTION_COMPLETED, 5.0, "cam0", observed_action="tighten"),
    Event(C.MOTION_STARTED, 6.0, "cam0"),  # no subject, track or zone
    Event(C.ZONE_ENTERED, 7.0, "cam2", subject="object:cart_%1", zone_id="aisle_5"),
    Event(C.STATE_CHECKED, 8.0, "cam0", verification=VerificationStatus.DEVIATION),
    Event(C.STATE_CHECKED, 9.0, "cam0", verification=VerificationStatus.VERIFIED),
]
FILTERS = [
    EventFilter(),
    EventFilter(categories=[C.ZONE_ENTERED]),
    EventFilter(categories=[C.ZONE_ENTERED, C.ZONE_EXITED], subject="hand:*"),
    EventFilter(subject="person"),  # case-sensitive: not "Person"
    EventFilter(subject="*erson"),
    EventFilter(zone_id="tray"),  # exact: not "tray_2"
    EventFilter(zone_id="tray?2"),
    EventFilter(zone_id="tray*"),
    EventFilter(zone_id="Entr*"),
    EventFilter(track_id="7"),
    EventFilter(action="tight*"),
    EventFilter(camera_id="cam1", categories=[C.ZONE_DWELL]),
    EventFilter(subject="object:cart_%1"),  # % and _ are plain characters
    EventFilter(subject="object:cart?%1"),
    EventFilter(zone_id="aisle_?"),
    EventFilter(subject="*"),  # any set subject; events without one do not match
    EventFilter(categories=[C.STATE_CHECKED], verification=[VerificationStatus.DEVIATION]),
    EventFilter(verification=[VerificationStatus.VERIFIED, VerificationStatus.DEVIATION]),
]


@pytest.fixture
def store():
    engine = make_engine("sqlite://")
    upgrade_database(engine)
    store = EventStore(engine)
    store.write(EVENTS, station_id="s1", deployment_revision=None)
    return store


@pytest.mark.parametrize("where", FILTERS, ids=lambda f: f.model_dump_json(exclude_defaults=True))
def test_stored_events_match_like_events_in_a_graph(store, where):
    in_graph = sorted(e.event_id for e in EVENTS if where.matches(e))
    stored = sorted(row["event_id"] for row in store.recent(where=where, limit=1000))

    assert stored == in_graph


def test_filters_select_the_expected_events():
    def ids(where: EventFilter) -> list[float]:
        return [e.ts for e in EVENTS if where.matches(e)]

    assert ids(EventFilter(subject="hand:*")) == [1.0, 2.0]
    assert ids(EventFilter(subject="person")) == [3.0]
    assert ids(EventFilter(zone_id="tray")) == [1.0]
    assert ids(EventFilter(subject="*")) == [1.0, 2.0, 3.0, 4.0, 7.0]


def test_postgres_like_translation_means_the_same(store):
    """The LIKE form used on PostgreSQL, run on SQLite with case-sensitive LIKE."""
    values = [e.subject for e in EVENTS if e.subject] + [e.zone_id for e in EVENTS if e.zone_id]
    patterns = ["hand:*", "*erson", "tray?2", "object:cart_%1", "object:cart?%1", "aisle_?", "*"]
    with store._engine.connect() as connection:
        connection.execute(text("PRAGMA case_sensitive_like = ON"))
        for value, pattern in itertools.product(values, patterns):
            sql = connection.execute(text(r"SELECT :v LIKE :p ESCAPE '\'"),
                                     {"v": value, "p": glob_to_like(pattern)}).scalar()
            assert bool(sql) == EventFilter(subject=pattern).matches(
                Event(C.ZONE_ENTERED, 0.0, "c", subject=value)), (value, pattern)


@pytest.mark.parametrize("bad", ["", "zone[1]", "a\\b", "a\0*", "￿*", "?" * 65])
def test_patterns_that_would_mean_different_things_are_refused(bad):
    with pytest.raises(ValidationError):
        EventFilter(zone_id=bad)


@pytest.mark.parametrize("field", ["subject", "track_id", "zone_id", "observed_action"])
@pytest.mark.parametrize("bad", ["a\0b", "�￿", "x" * 300])
def test_event_text_the_database_cannot_compare_is_refused(field, bad):
    with pytest.raises(ValueError):
        Event(C.ZONE_ENTERED, 0.0, "cam0", **{field: bad})


def test_events_api_filters_and_refuses_bad_patterns(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path))) as client:
        client.app.state.events.write(EVENTS, station_id="s1", deployment_revision=None)
        rows = client.get("/v1/events", params={"category": ["zone_entered", "zone_exited"],
                                                "subject": "hand:*"}).json()
        refused = client.get("/v1/events", params={"zone_id": "a[b]"})
        unknown = client.get("/v1/events", params={"category": "not_a_category"})

    assert sorted(r["ts"] for r in rows) == [1.0, 2.0]
    assert rows[0]["track_id"] == "7" and rows[0]["zone_id"] in ("tray", "tray_2")
    assert refused.status_code == 422 and unknown.status_code == 422


def test_migration_keeps_old_rows_and_can_be_undone(tmp_path, capsys):
    url = f"sqlite:///{(tmp_path / 'vi.db').as_posix()}"
    engine = make_engine(url)
    upgrade_database(engine, "0001")
    with engine.begin() as connection:  # a row written by the previous release
        connection.execute(text(
            "INSERT INTO events (event_id, category, ts, recorded_at, station_id, camera_id, "
            "verification, review_status, evidence) VALUES ('old', 'motion_started', 1.0, "
            "'2026-11-30 10:00:00', 's1', 'cam0', 'not_applicable', 'unreviewed', '{}')"))

    upgrade_database(engine)
    [row] = EventStore(engine).recent()
    assert row["event_id"] == "old" and row["subject"] is None and row["zone_id"] is None

    assert cli.main(["db-downgrade", "0001", "--database", url]) == 2  # needs --yes
    assert "stop the server" in capsys.readouterr().err
    assert cli.main(["db-downgrade", "0001", "--database", url, "--yes"]) == 0
    columns = {c["name"] for c in inspect(make_engine(url)).get_columns("events")}
    assert "zone_id" not in columns and "subject" not in columns
    with make_engine(url).connect() as connection:
        assert connection.execute(text("SELECT event_id FROM events")).scalar() == "old"
    capsys.readouterr()


def test_downgrade_then_upgrade_again(tmp_path):
    engine = make_engine(f"sqlite:///{(tmp_path / 'vi.db').as_posix()}")
    upgrade_database(engine)
    downgrade_database(engine, "0001")
    upgrade_database(engine)
    EventStore(engine).write(EVENTS[:1], station_id="s1", deployment_revision=None)

    assert EventStore(engine).recent()[0]["subject"] == "hand:right"


def test_postgres_sql_is_case_sensitive_and_escapes_like():
    """Compiled for PostgreSQL without a server: binary collation, escaped % and _."""
    from sqlalchemy import create_engine, select
    from sqlalchemy.dialects import postgresql

    from app.storage.events import EventRow

    store = EventStore(create_engine("postgresql+psycopg://user@localhost/none"))
    where = EventFilter(subject="person", zone_id="aisle_*")
    sql = str(select(EventRow.event_id).where(*store.conditions(where)).compile(
        dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))

    assert '(events.subject COLLATE "C") = ' in sql
    assert '(events.zone_id COLLATE "C") LIKE ' in sql and r"aisle\_%" in sql
