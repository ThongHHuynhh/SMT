import json

import pytest
from sqlalchemy import inspect

import app.nodes  # noqa: F401 - registers built-in nodes
from app.platform.deployments import DeploymentNotFound, DeploymentStore
from app.platform.filters import EventFilter
from app.platform.graph import GraphError, parse_graph
from app.platform.registry import Registry, Stage, default_registry
from app.platform.types import Event, EventCategory
from app.storage.db import make_engine, upgrade_database
from app.storage.events import EventStore

GRAPH = {"nodes": [{"id": "w", "type": "input.window"}, {"id": "m", "type": "inference.motion"}],
         "edges": [{"source": "w", "source_port": "clip", "target": "m", "target_port": "clip"}]}


def with_params(**params) -> dict:
    graph = json.loads(json.dumps(GRAPH))
    graph["nodes"][1]["params"] = params
    return graph


@pytest.fixture
def store(tmp_path) -> EventStore:
    engine = make_engine(f"sqlite:///{(tmp_path / 'db' / 'vi.db').as_posix()}")
    upgrade_database(engine)
    return EventStore(engine)


@pytest.fixture
def deployments(tmp_path) -> DeploymentStore:
    return DeploymentStore(tmp_path / "deployments", default_registry, station_id="s1")


def test_migration_creates_events_table_and_is_rerunnable(tmp_path):
    engine = make_engine(f"sqlite:///{(tmp_path / 'vi.db').as_posix()}")
    upgrade_database(engine)
    upgrade_database(engine)

    assert "events" in inspect(engine).get_table_names()


def test_event_writes_are_idempotent_and_stamped(store):
    event = Event(EventCategory.MOTION_STARTED, 1.25, "cam0", score=9.5, evidence={"k": 1})

    assert store.write([event], station_id="s1", deployment_revision=3) == 1
    assert store.write([event], station_id="s1", deployment_revision=3) == 0

    [row] = store.recent()
    assert row["event_id"] == event.event_id
    assert row["category"] == "motion_started"
    assert row["station_id"] == "s1" and row["deployment_revision"] == 3
    assert row["review_status"] == "unreviewed" and row["evidence"] == {"k": 1}


def test_recent_filters_by_category(store):
    store.write([Event(EventCategory.MOTION_STARTED, 1.0, "cam0"),
                 Event(EventCategory.MOTION_STOPPED, 2.0, "cam0")],
                station_id="s1", deployment_revision=None)

    stopped = EventFilter(categories=[EventCategory.MOTION_STOPPED])
    assert [r["category"] for r in store.recent(where=stopped)] == ["motion_stopped"]


def test_deploy_creates_revisions_and_same_graph_is_a_noop(deployments):
    first, created_first = deployments.deploy(parse_graph(GRAPH), note="first")
    again, created_again = deployments.deploy(parse_graph(GRAPH))
    second, _ = deployments.deploy(parse_graph(with_params(threshold=4)))

    assert (first.revision, again.revision, second.revision) == (1, 1, 2)
    assert (created_first, created_again) == (True, False)
    assert first.graph_hash != second.graph_hash
    assert deployments.active().revision == 2
    assert [r["revision"] for r in deployments.history()] == [2, 1]


def test_rollback_is_a_new_revision_with_the_old_graph(deployments):
    first, _ = deployments.deploy(parse_graph(GRAPH))
    deployments.deploy(parse_graph(with_params(threshold=4)))

    rolled = deployments.rollback()

    assert rolled.revision == 3
    assert rolled.rollback_of == 1
    assert rolled.graph_hash == first.graph_hash
    assert deployments.active().revision == 3


def test_invalid_graph_is_never_activated(deployments):
    deployments.deploy(parse_graph(GRAPH))

    with pytest.raises(GraphError):
        deployments.deploy(parse_graph(with_params(threshold=-1)))

    assert deployments.active().revision == 1


def test_rollback_errors(deployments, tmp_path):
    with pytest.raises(DeploymentNotFound, match="nothing is deployed"):
        deployments.rollback()
    deployments.deploy(parse_graph(GRAPH))
    with pytest.raises(DeploymentNotFound, match="no earlier revision"):
        deployments.rollback()
    with pytest.raises(DeploymentNotFound, match="revision 9"):
        deployments.rollback(9)


def test_rollback_refuses_a_graph_the_current_nodes_cannot_run(tmp_path):
    old = Registry()
    old.node("gone", stage=Stage.INPUT, title="Gone")(lambda ctx, i, p: {})
    root = tmp_path / "deployments"
    DeploymentStore(root, old, station_id="s1").deploy(
        parse_graph({"nodes": [{"id": "g", "type": "gone"}]}))
    current = DeploymentStore(root, default_registry, station_id="s1")
    current.deploy(parse_graph(GRAPH))

    with pytest.raises(GraphError, match="unknown node type 'gone'"):
        current.rollback(1)
    assert current.active().revision == 2


def test_no_temp_files_are_left_behind(deployments):
    deployments.deploy(parse_graph(GRAPH))

    leftovers = [p.name for p in deployments.root.rglob("*") if p.name.endswith(".tmp")]
    assert leftovers == []


def test_repeated_rollback_walks_back_through_history(deployments):
    for threshold in (1, 2, 3):
        deployments.deploy(parse_graph(with_params(threshold=threshold)))

    assert [deployments.rollback().rollback_of for _ in range(2)] == [2, 1]


def test_unreadable_active_file_does_not_block_a_new_deploy(deployments):
    deployments.deploy(parse_graph(GRAPH))
    active = deployments.root / "active.json"
    newer = json.loads(active.read_text())
    newer["schema_version"] = 2  # written by newer software, then software rolled back
    active.write_text(json.dumps(newer))

    assert deployments.active() is None
    deployment, created = deployments.deploy(parse_graph(GRAPH))
    assert created and deployment.revision == 2


def test_unreadable_and_unpadded_revision_files_do_not_break_history(deployments):
    deployments.deploy(parse_graph(GRAPH))
    (deployments.root / "revisions" / "7.json").write_text("{broken")

    history = deployments.history()

    assert history[0] == {"revision": 7, "error": "cannot read 7.json"}
    assert history[1]["revision"] == 1


def test_two_stores_on_one_folder_never_reuse_a_revision_number(tmp_path):
    root = tmp_path / "deployments"
    a = DeploymentStore(root, default_registry, station_id="s1")
    b = DeploymentStore(root, default_registry, station_id="s1")

    revisions = [a.deploy(parse_graph(with_params(threshold=1)))[0].revision,
                 b.deploy(parse_graph(with_params(threshold=2)))[0].revision,
                 a.deploy(parse_graph(with_params(threshold=3)))[0].revision]

    assert revisions == [1, 2, 3]
    assert len(list((root / "revisions").glob("*.json"))) == 3


def test_model_matches_migrations_and_downgrade_works(tmp_path):
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    import app.storage.alerts  # noqa: F401 - every table model on Base
    import app.storage.records  # noqa: F401
    from app.storage.events import Base

    engine = make_engine(f"sqlite:///{(tmp_path / 'vi.db').as_posix()}")
    upgrade_database(engine)
    with engine.connect() as connection:
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []

    from alembic import command
    from alembic.config import Config

    from app.storage.db import MIGRATIONS_DIR
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.downgrade(config, "base")
    assert "events" not in inspect(engine).get_table_names()


def test_recorded_at_is_utc_and_large_batches_fit(store):
    events = [Event(EventCategory.MOTION_STARTED, float(i), "cam0") for i in range(2000)]

    assert store.write(events, station_id="s1", deployment_revision=None) == 2000
    assert store.recent(limit=1)[0]["recorded_at"].endswith("+00:00")


def test_in_memory_database_is_shared_across_threads():
    import threading

    engine = make_engine("sqlite://")
    upgrade_database(engine)
    store = EventStore(engine)
    counts: list[int] = []
    thread = threading.Thread(target=lambda: counts.append(len(store.recent())))
    thread.start()
    thread.join()

    assert counts == [0]


def test_postgres_urls_use_the_psycopg_driver():
    engine = make_engine("postgresql://user:pw@localhost:5432/vi")

    assert engine.dialect.driver == "psycopg"
    assert EventStore(engine) is not None
