"""F8b: device enrollment, deployments per station, edge pull and event push.

The cloud is a real app (VI_ROLE=cloud) in this process; the edge's HTTP client is its
TestClient, wrapped to cut the network or lose replies. Postgres and real AWS are not
used here."""

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

import app.nodes  # noqa: F401 - registers built-in nodes
from app import cli
from app.control.devices import DeviceStore
from app.core.settings import Role, Settings
from app.edge.sync import EdgeSync, SyncError, check_cloud_url, enroll, load_identity
from app.main import create_app
from app.platform.deployments import DeploymentStore
from app.platform.graph import parse_graph
from app.platform.registry import default_registry
from app.platform.types import Event, EventCategory
from app.storage.db import downgrade_database, make_engine, upgrade_database
from app.storage.device_table import DeviceRow
from app.storage.events import EventStore

GRAPH = {"name": "motion", "nodes": [{"id": "w", "type": "input.window"},
                                     {"id": "m", "type": "inference.motion"}],
         "edges": [{"source": "w", "source_port": "clip", "target": "m", "target_port": "clip"}]}
CLOUD = "http://testserver"


def graph(threshold: float | None = None) -> dict:
    g = {**GRAPH, "nodes": [dict(n) for n in GRAPH["nodes"]]}
    if threshold is not None:
        g["nodes"][1]["params"] = {"threshold": threshold}
    return g


@pytest.fixture
def cloud(tmp_path) -> Iterator[TestClient]:
    settings = Settings(data_dir=tmp_path / "cloud", role=Role.CLOUD, station_id="cloud")
    with TestClient(create_app(settings)) as client:
        yield client


class Network(httpx.BaseTransport):
    """The edge's network: forwards to the cloud app; can be cut, or lose replies."""

    def __init__(self, cloud: TestClient) -> None:
        # Server errors come back as a 500, as over a real network.
        self.cloud = TestClient(cloud.app, raise_server_exceptions=False)
        self.down = False
        self.lose_replies = 0

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("network is down", request=request)
        reply = self.cloud._transport.handle_request(request)
        body = reply.read()
        if self.lose_replies:  # the cloud did the work; the edge never hears back
            self.lose_replies -= 1
            raise httpx.ReadTimeout("reply lost", request=request)
        return httpx.Response(reply.status_code, headers=reply.headers, content=body)


class Edge:
    def __init__(self, root: Path, cloud: TestClient, station: str = "line-1") -> None:
        self.network = Network(cloud)
        self.http = httpx.Client(transport=self.network)
        engine = make_engine(f"sqlite:///{(root / 'vi.db').as_posix()}")
        upgrade_database(engine)
        self.events = EventStore(engine)
        self.deployments = DeploymentStore(root / "deployments", default_registry,
                                           station_id=station)
        self.root = root / "edge"
        self.sync = EdgeSync(self.root, deployments=self.deployments, events=self.events,
                             registry=default_registry, station_id=station, client=self.http)

    def enroll(self, code: str, station: str = "line-1") -> dict:
        return enroll(self.root, CLOUD, code, station, client=self.http, allow_http=True)


def add_device(cloud: TestClient, station: str = "line-1") -> str:
    reply = cloud.post("/v1/devices", json={"station_id": station, "name": "PC 1"})
    assert reply.status_code == 201
    assert "token" not in reply.json() and reply.json()["state"] == "waiting"
    return str(reply.json()["code"])


def enrolled_edge(tmp_path, cloud) -> Edge:
    edge = Edge(tmp_path / "edge", cloud)
    edge.enroll(add_device(cloud))
    return edge


def events(n: int, start: int = 0) -> list[Event]:
    return [Event(EventCategory.ZONE_ENTERED, float(i), "cam0", zone_id="tray")
            for i in range(start, start + n)]


def cloud_events(cloud: TestClient) -> list[dict]:
    return list(cloud.get("/v1/events", params={"limit": 1000}).json())


# -- devices ---------------------------------------------------------------------

def test_a_code_enrolls_one_device_once_for_its_station(tmp_path, cloud):
    code = add_device(cloud)
    wrong = cloud.post("/v1/edge/enroll", json={"code": code, "station_id": "line-2"})
    assert wrong.status_code == 403 and "VI_STATION_ID=line-1" in wrong.json()["detail"]
    ok = cloud.post("/v1/edge/enroll", json={"code": code.lower().replace("-", " "),
                                             "station_id": "line-1"})
    assert ok.status_code == 200
    token = ok.json()["token"]
    again = cloud.post("/v1/edge/enroll", json={"code": code, "station_id": "line-1"})
    assert again.status_code == 403
    who = cloud.get("/v1/edge/whoami", headers={"Authorization": f"Bearer {token}"})
    assert who.status_code == 200 and who.json()["station_id"] == "line-1"
    [listed] = cloud.get("/v1/devices").json()
    assert listed["state"] == "enrolled" and "token_hash" not in listed
    assert cloud.post(f"/v1/devices/{listed['device_id']}/revoke").json()["state"] == "revoked"
    assert cloud.get("/v1/edge/whoami",
                     headers={"Authorization": f"Bearer {token}"}).status_code == 401
    assert cloud.get("/v1/edge/whoami").status_code == 401
    assert cloud.get("/v1/edge/whoami",
                     headers={"Authorization": "Bearer nope"}).status_code == 401


def test_codes_expire_and_stations_are_checked(tmp_path):
    engine = make_engine(f"sqlite:///{(tmp_path / 'vi.db').as_posix()}")
    upgrade_database(engine)
    devices = DeviceStore(engine)
    device, code = devices.add("line-1")
    with Session(engine) as session, session.begin():
        session.execute(update(DeviceRow).values(
            code_expires_at=datetime.now(UTC) - timedelta(seconds=1)))
    with pytest.raises(ValueError, match="expired"):
        devices.enroll(code, "line-1")
    assert devices.list()[0]["state"] == "expired"
    with pytest.raises(ValueError):
        devices.add("bad station")
    with pytest.raises(LookupError):
        devices.revoke("nope")


# -- deployments -------------------------------------------------------------------

def test_the_edge_pulls_new_cloud_revisions_and_live_sees_them(tmp_path, cloud):
    edge = enrolled_edge(tmp_path, cloud)
    edge.sync.run_once()
    assert edge.deployments.active() is None and edge.sync.status()["error"] is None

    first = cloud.post("/v1/stations/line-1/deployments", json={"graph": graph(), "note": "v1"})
    assert first.status_code == 201 and first.json()["revision"] == 1
    edge.sync.run_once()
    active = edge.deployments.active()
    assert active is not None and active.note == "cloud revision 1: v1"
    assert active.graph.name == "motion"
    edge.sync.run_once()  # nothing new: no new local revision
    assert len(edge.deployments.history()) == 1

    cloud.post("/v1/stations/line-1/deployments", json={"graph": graph(threshold=9.0)})
    edge.sync.run_once()
    cloud.post("/v1/stations/line-1/deployments/rollback", json={})
    edge.sync.run_once()
    status = edge.sync.status()
    assert status["cloud_revision"] == 3 and status["local_revision"] == 3
    active = edge.deployments.active()
    assert active is not None and active.note == "cloud revision 3: rollback to revision 1"
    # A cloud revision whose graph this edge already runs adds no local revision.
    cloud.post("/v1/stations/line-1/deployments", json={"graph": graph(threshold=9.0)})
    cloud.post("/v1/stations/line-1/deployments", json={"graph": graph()})
    edge.sync.run_once()
    assert edge.sync.status()["cloud_revision"] == 5 and len(edge.deployments.history()) == 3
    assert [s["station_id"] for s in cloud.get("/v1/stations").json()] == ["line-1"]
    other = cloud.get("/v1/stations/line-2/deployments").json()
    assert other == {"active_revision": None, "revisions": []}


def test_a_changed_download_or_an_unknown_node_is_not_deployed(tmp_path, cloud):
    edge = enrolled_edge(tmp_path, cloud)
    cloud.post("/v1/stations/line-1/deployments", json={"graph": graph()})

    class Tamper(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            reply = edge.network.handle_request(request)
            body = reply.read().replace(b'"motion"', b'"motioN"')
            return httpx.Response(reply.status_code, headers=reply.headers, content=body)

    edge.sync._client = httpx.Client(transport=Tamper())
    edge.sync.run_once()
    assert "SHA-256" in edge.sync.status()["error"] and edge.deployments.active() is None

    edge.sync._client = edge.http
    real = default_registry._specs.pop("inference.motion")  # an edge with older software
    try:
        edge.sync.run_once()
    finally:
        default_registry._specs["inference.motion"] = real
    assert "cannot run on this edge" in edge.sync.status()["error"]
    assert edge.deployments.active() is None
    edge.sync.run_once()
    assert edge.deployments.active() is not None and edge.sync.status()["error"] is None


# -- events --------------------------------------------------------------------------

def test_events_arrive_once_through_outages_and_lost_replies(tmp_path, cloud):
    edge = enrolled_edge(tmp_path, cloud)
    edge.sync.run_once()  # turns the outbox on
    edge.events.write(events(3), station_id="line-1", deployment_revision=1)
    assert edge.events.outbox_pending() == 3

    edge.network.down = True
    edge.sync.run_once()
    assert "unreachable" in edge.sync.status()["error"]
    edge.events.write(events(2, start=3), station_id="line-1", deployment_revision=1)
    assert edge.events.outbox_pending() == 5 and cloud_events(cloud) == []

    edge.network.down = False
    edge.network.lose_replies = 2  # deployment pull fine? no: first two replies are lost
    edge.sync.run_once()
    edge.sync.run_once()  # the push reply was lost: the batch stays and is sent again
    edge.sync.run_once()
    stored = cloud_events(cloud)
    assert len(stored) == 5 and len({e["event_id"] for e in stored}) == 5
    assert edge.events.outbox_pending() == 0 and edge.sync.status()["error"] is None
    assert all(e["station_id"] == "line-1" and e["deployment_revision"] == 1 for e in stored)


def test_a_device_cannot_file_events_under_another_station(tmp_path, cloud):
    edge = enrolled_edge(tmp_path, cloud)
    edge.sync.run_once()
    edge.events.write(events(1), station_id="line-9", deployment_revision=None)
    edge.sync.run_once()
    assert [e["station_id"] for e in cloud_events(cloud)] == ["line-1"]


def test_a_bad_event_is_dropped_and_the_rest_arrive(tmp_path, cloud):
    edge = enrolled_edge(tmp_path, cloud)
    edge.sync.run_once()
    edge.events.write(events(3), station_id="line-1", deployment_revision=None)
    # A row the cloud cannot store (written by other software: SQLite keeps any length).
    from sqlalchemy import text
    with edge.events._engine.begin() as connection:
        connection.execute(text("UPDATE events SET observed_action = :v WHERE ts = 0"),
                           {"v": "x" * 300})
    edge.sync.run_once()
    assert len(cloud_events(cloud)) == 2
    status = edge.sync.status()
    assert status["rejected"] == 1 and status["pushed"] == 2 and status["pending"] == 0


def test_nothing_is_queued_before_enrollment_and_a_revoked_edge_stops(tmp_path, cloud):
    edge = Edge(tmp_path / "edge", cloud)
    edge.sync.run_once()
    edge.events.write(events(2), station_id="line-1", deployment_revision=None)
    assert edge.events.outbox_pending() == 0 and edge.sync.status()["enrolled"] is False
    edge.enroll(add_device(cloud))
    edge.sync.run_once()
    edge.events.write(events(1, start=5), station_id="line-1", deployment_revision=None)
    edge.sync.run_once()
    assert len(cloud_events(cloud)) == 1  # only what was stored after enrolling
    device_id = cloud.get("/v1/devices").json()[0]["device_id"]
    cloud.post(f"/v1/devices/{device_id}/revoke")
    edge.events.write(events(1, start=9), station_id="line-1", deployment_revision=None)
    edge.sync.run_once()
    assert "revoked" in edge.sync.status()["error"] and edge.events.outbox_pending() == 1


# -- enrollment on the edge ------------------------------------------------------------

def test_enroll_keeps_the_token_private_and_checks_the_url(tmp_path, cloud):
    edge = Edge(tmp_path / "edge", cloud)
    with pytest.raises(SyncError, match="https"):
        check_cloud_url("http://cloud.example.com")
    assert check_cloud_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
    with pytest.raises(SyncError, match="refused"):
        edge.enroll("AAAA-BBBB-CCCC")
    public = edge.enroll(add_device(cloud))
    assert "token" not in public and public["station_id"] == "line-1"
    identity = load_identity(edge.root)
    assert identity is not None and identity.token.startswith("vit_")
    with pytest.raises(SyncError, match="already enrolled"):
        edge.enroll(add_device(cloud))
    status = edge.sync.status()
    assert status["enrolled"] and "token" not in status


def test_a_mismatched_station_stops_the_sync(tmp_path, cloud):
    edge = Edge(tmp_path / "edge", cloud, station="line-2")
    edge.enroll(add_device(cloud), station="line-1")
    edge.sync.run_once()
    assert "VI_STATION_ID" in edge.sync.status()["error"]


# -- roles, CLI, migrations -----------------------------------------------------------

def test_roles_serve_their_own_endpoints(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path / "e", role=Role.EDGE))) as edge:
        assert edge.get("/v1/devices").status_code == 404
        assert edge.get("/v1/sync").json()["enrolled"] is False
        assert edge.post("/v1/sync/now").status_code == 202
    with TestClient(create_app(Settings(data_dir=tmp_path / "c", role=Role.CLOUD))) as cloud:
        assert cloud.get("/v1/sync").status_code == 404
        assert cloud.get("/v1/devices").json() == []


def test_cli_adds_devices_and_deploys_to_a_station(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VI_DATA_DIR", str(tmp_path))
    from app.core.settings import get_settings
    get_settings.cache_clear()
    try:
        assert cli.main(["devices", "add", "line-1", "--name", "PC"]) == 0
        added = json.loads(capsys.readouterr().out)
        assert added["code"] and added["state"] == "waiting"
        assert cli.main(["devices", "add", "bad name"]) == 2
        capsys.readouterr()
        graph_file = tmp_path / "g.json"
        graph_file.write_text(json.dumps(graph()), encoding="utf-8")
        assert cli.main(["deploy", str(graph_file), "--station", "line-1"]) == 0
        assert json.loads(capsys.readouterr().out)["station_id"] == "line-1"
        assert cli.main(["history", "--station", "line-1"]) == 0
        assert len(json.loads(capsys.readouterr().out)) == 1
        assert cli.main(["history"]) == 0  # this machine's own: still empty
        assert json.loads(capsys.readouterr().out) == []
        assert cli.main(["edge", "status"]) == 0
        assert json.loads(capsys.readouterr().out) == {"enrolled": False}
    finally:
        get_settings.cache_clear()


def test_downgrade_to_0002_drops_the_new_tables(tmp_path):
    from sqlalchemy import inspect

    engine = make_engine(f"sqlite:///{(tmp_path / 'vi.db').as_posix()}")
    upgrade_database(engine)
    assert {"devices", "event_outbox"} <= set(inspect(engine).get_table_names())
    downgrade_database(engine, "0002")
    assert not {"devices", "event_outbox"} & set(inspect(engine).get_table_names())
    upgrade_database(engine)
    assert "devices" in inspect(engine).get_table_names()


# -- audit fixes -------------------------------------------------------------------------

def test_events_written_right_after_enrolling_are_queued(tmp_path, cloud):
    edge = Edge(tmp_path / "edge", cloud)
    edge.enroll(add_device(cloud))  # no sync round yet
    edge.events.write(events(1), station_id="line-1", deployment_revision=None)
    assert edge.events.outbox_pending() == 1


def test_a_deployment_the_edge_cannot_run_does_not_hold_back_events(tmp_path, cloud):
    edge = enrolled_edge(tmp_path, cloud)
    cloud.post("/v1/stations/line-1/deployments", json={"graph": graph()})
    edge.events.write(events(2), station_id="line-1", deployment_revision=None)
    real = default_registry._specs.pop("inference.motion")
    try:
        edge.sync.run_once()
    finally:
        default_registry._specs["inference.motion"] = real
    assert "cannot run on this edge" in edge.sync.status()["error"]
    assert len(cloud_events(cloud)) == 2 and edge.events.outbox_pending() == 0


def test_enrolling_again_forgets_the_old_revisions(tmp_path, cloud):
    edge = enrolled_edge(tmp_path, cloud)
    cloud.post("/v1/stations/line-1/deployments", json={"graph": graph()})
    edge.sync.run_once()
    assert edge.sync.status()["cloud_revision"] == 1
    enroll(edge.root, CLOUD, add_device(cloud), "line-1", client=edge.http, allow_http=True,
           force=True)
    assert edge.sync.status()["cloud_revision"] is None
    edge.deployments.deploy(parse_graph(graph(threshold=3.0)), note="local")
    edge.sync.run_once()  # cloud revision 1 again: it must not be skipped
    active = edge.deployments.active()
    assert active is not None and active.note == "cloud revision 1"


def test_a_damaged_device_file_never_shows_the_token(tmp_path, cloud):
    edge = enrolled_edge(tmp_path, cloud)
    path = edge.root / "device.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    token = data.pop("station_id") and data["token"]
    path.write_text(json.dumps(data), encoding="utf-8")
    status = edge.sync.status()
    assert "station_id" in status["error"] and token not in json.dumps(status)


def test_rows_the_cloud_database_cannot_hold_are_refused_one_by_one(tmp_path, cloud):
    edge = enrolled_edge(tmp_path, cloud)
    edge.events.write(events(3), station_id="line-1", deployment_revision=None)
    from sqlalchemy import text
    with edge.events._engine.begin() as connection:
        connection.execute(text("UPDATE events SET recipe_version = :v WHERE ts = 0"),
                           {"v": 2**31})
        connection.execute(text("UPDATE events SET camera_id = :v WHERE ts = 1"),
                           {"v": "cam\x000"})
    edge.sync.run_once()
    assert len(cloud_events(cloud)) == 1
    assert edge.sync.status()["rejected"] == 2 and edge.events.outbox_pending() == 0


def test_shutdown_stops_a_round_between_requests(tmp_path, cloud):
    edge = enrolled_edge(tmp_path, cloud)
    edge.events.write(events(2), station_id="line-1", deployment_revision=None)
    edge.sync._stop.set()
    edge.sync.run_once()
    assert edge.events.outbox_pending() == 2 and cloud_events(cloud) == []


def test_a_row_the_database_refuses_is_dropped_and_the_rest_stored(tmp_path, cloud, monkeypatch):
    from sqlalchemy.exc import DataError

    store = cloud.app.state.events  # type: ignore[attr-defined]
    real = store.import_rows

    def picky(rows, *, station_id):  # stands in for a PostgreSQL constraint SQLite lacks
        if any(r.ts == 0 for r in rows):
            raise DataError("INSERT", {}, ValueError("value out of range"))
        return real(rows, station_id=station_id)

    monkeypatch.setattr(store, "import_rows", picky)
    edge = enrolled_edge(tmp_path, cloud)
    edge.events.write(events(3), station_id="line-1", deployment_revision=None)
    edge.sync.run_once()
    assert sorted(e["ts"] for e in cloud_events(cloud)) == [1.0, 2.0]
    assert edge.sync.status()["rejected"] == 1 and edge.events.outbox_pending() == 0


def test_an_event_that_cannot_be_sent_as_json_is_dropped_on_the_edge(tmp_path, cloud):
    edge = enrolled_edge(tmp_path, cloud)
    edge.events.write(events(2), station_id="line-1", deployment_revision=None)
    from sqlalchemy import text
    with edge.events._engine.begin() as connection:
        connection.execute(text("""UPDATE events SET evidence = '{"x": NaN}' WHERE ts = 0"""))
    edge.sync.run_once()
    assert len(cloud_events(cloud)) == 1 and edge.sync.status()["rejected"] == 1
    assert edge.events.outbox_pending() == 0 and edge.sync.status()["error"] is None


def test_a_cloud_database_outage_keeps_the_batch_on_the_edge(tmp_path, cloud, monkeypatch):
    from sqlalchemy.exc import OperationalError

    store = cloud.app.state.events  # type: ignore[attr-defined]
    real = store.import_rows
    down = [True]

    def flaky(rows, *, station_id):
        if down[0]:
            raise OperationalError("INSERT", {}, ConnectionError("server closed the connection"))
        return real(rows, station_id=station_id)

    monkeypatch.setattr(store, "import_rows", flaky)
    edge = enrolled_edge(tmp_path, cloud)
    edge.events.write(events(2), station_id="line-1", deployment_revision=None)
    edge.sync.run_once()  # the cloud answers 500
    assert "event push failed (500)" in edge.sync.status()["error"]
    assert edge.events.outbox_pending() == 2
    down[0] = False
    edge.sync.run_once()
    assert len(cloud_events(cloud)) == 2 and edge.events.outbox_pending() == 0


def test_text_that_only_looks_like_an_escape_is_kept():
    from app.storage.events import EventIn

    row = {"event_id": "e", "category": "c", "ts": 0, "recorded_at": "2026-12-05T00:00:00Z",
           "station_id": "s", "camera_id": "c", "verification": "v", "review_status": "r",
           "evidence": {"note": chr(92) + "u0000 is how JSON writes NUL"}}
    assert EventIn.model_validate(row).evidence["note"].startswith(chr(92) + "u0000")
    with pytest.raises(ValueError):
        EventIn.model_validate({**row, "evidence": {"k\x00": 1}})
