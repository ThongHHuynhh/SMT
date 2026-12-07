"""Alerts leaving the station: evidence clips, the webhook, and the push to the cloud."""

import json
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_control_plane import Edge, add_device, cloud  # noqa: F401 - cloud is a fixture
from test_event_manager import graph, rules, zone

import app.nodes  # noqa: F401 - registers built-in nodes
from app.core.settings import Settings
from app.main import create_app
from app.platform.context import AlertDraft, AlertOp, ExecutionMode, Services
from app.platform.engine import Engine
from app.platform.graph import compile_graph, parse_graph
from app.platform.types import Clip, Event, EventCategory, Frame
from app.runtime.evidence import EvidenceWriter, write_clip
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.notify import AlertWebhook
from app.storage.alerts import AlertIn, AlertStatus, AlertStore
from app.storage.db import make_engine, upgrade_database
from app.storage.events import EventStore

C = EventCategory


@pytest.fixture
def store(tmp_path) -> AlertStore:
    engine = make_engine(f"sqlite:///{(tmp_path / 'alerts.db').as_posix()}")
    upgrade_database(engine)
    return AlertStore(engine)


def new_alert(store: AlertStore, ts: float, level: str = "alert", rule: str = "r") -> str:
    event = Event(C.ZONE_ENTERED, ts, "cam0", zone_id="press")
    op = AlertOp(AlertDraft(rule, level, f"hand at {ts}", event, "s1", 1), _hex(ts), merge=False)
    [alert_id] = store.raise_alerts([op])
    return alert_id


def _hex(ts: float) -> str:
    return f"{int(ts * 1000):032x}"


def later(seconds: float = 10.0) -> datetime:
    return datetime.now(UTC) + timedelta(seconds=seconds)


# -- store cursors --------------------------------------------------------------------------

def test_changed_reads_on_after_a_cursor_and_sees_status_changes(store):
    first, second = new_alert(store, 1.0), new_alert(store, 2.0)
    rows = store.changed(None, before=later(), limit=10)
    assert [r["alert_id"] for r in rows] == [first, second]
    cursor = (datetime.fromisoformat(rows[-1]["updated_at"]), rows[-1]["alert_id"])
    assert store.changed(cursor, before=later(), limit=10) == []
    store.set_status(first, AlertStatus.ACKNOWLEDGED)
    [again] = store.changed(cursor, before=later(), limit=10)
    assert (again["alert_id"], again["status"]) == (first, "acknowledged")
    assert store.changed(None, before=datetime.now(UTC) - timedelta(hours=1), limit=10) == []


def test_import_keeps_the_newest_copy_under_the_devices_station(store, tmp_path):
    alert_id = new_alert(store, 1.0)
    row = store.get(alert_id)
    engine = make_engine(f"sqlite:///{(tmp_path / 'cloud.db').as_posix()}")
    upgrade_database(engine)
    cloud_store = AlertStore(engine)
    assert cloud_store.import_rows([AlertIn.model_validate(row)], station_id="line-1") == 1
    assert cloud_store.get(alert_id)["station_id"] == "line-1"
    assert cloud_store.import_rows([AlertIn.model_validate(row)], station_id="line-1") == 0
    newer = {**row, "status": "closed", "updated_at": later().isoformat()}
    assert cloud_store.import_rows([AlertIn.model_validate(newer)], station_id="line-1") == 1
    assert cloud_store.import_rows([AlertIn.model_validate(row)], station_id="line-1") == 0
    assert cloud_store.get(alert_id)["status"] == "closed"


# -- edge to cloud --------------------------------------------------------------------------

def test_the_edge_pushes_alerts_and_their_status_changes(tmp_path, cloud,  # noqa: F811
                                                         monkeypatch):
    monkeypatch.setattr("app.edge.sync.ALERT_SETTLE_S", 0.0)
    edge = Edge(tmp_path / "edge", cloud)
    edge.sync.alerts = alerts = AlertStore(edge.events._engine)
    edge.enroll(add_device(cloud))
    alert_id = new_alert(alerts, 1.0)
    time.sleep(0.01)
    edge.sync.run_once()
    [pushed] = cloud.get("/v1/alerts").json()["alerts"]
    assert (pushed["alert_id"], pushed["station_id"], pushed["status"]) == (
        alert_id, "line-1", "open")
    alerts.set_status(alert_id, AlertStatus.CLOSED)
    edge.network.down = True
    edge.sync.run_once()
    assert "unreachable" in edge.sync.status()["error"]
    edge.network.down = False
    time.sleep(0.01)
    edge.sync.run_once()
    assert cloud.get("/v1/alerts").json()["alerts"][0]["status"] == "closed"
    assert edge.sync.status()["alerts_pushed"] == 2
    assert edge.sync.status()["error"] is None


def test_the_cloud_refuses_bad_alerts_and_keeps_the_rest(tmp_path, cloud):  # noqa: F811
    edge = Edge(tmp_path / "edge", cloud)
    edge.enroll(add_device(cloud))
    token = json.loads((edge.root / "device.json").read_text())["token"]
    good = AlertIn(alert_id="a" * 32, station_id="x", camera_id="cam0", rule="r",
                   level="alert", message="m", status=AlertStatus.OPEN, category="zone_entered",
                   first_ts=1.0, last_ts=1.0, count=1, first_event_id="e", last_event_id="e",
                   created_at=datetime.now(UTC), updated_at=datetime.now(UTC))
    reply = cloud.post("/v1/edge/alerts", headers={"Authorization": f"Bearer {token}"},
                       json={"alerts": [good.model_dump(mode="json"),
                                        {**good.model_dump(mode="json"), "alert_id": "b",
                                         "count": 0}]})
    assert reply.status_code == 200
    assert (reply.json()["stored"], [r["alert_id"] for r in reply.json()["rejected"]]) == (1, ["b"])
    assert cloud.post("/v1/edge/alerts", json={"alerts": []}).status_code == 401


# -- webhook --------------------------------------------------------------------------------

class Receiver(httpx.BaseTransport):
    def __init__(self) -> None:
        self.got: list[dict[str, Any]] = []
        self.answer = 200

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self.answer == 200:
            self.got.append(json.loads(request.content))
        return httpx.Response(self.answer)


def webhook(store: AlertStore, tmp_path, receiver: Receiver, levels=("alert",)) -> AlertWebhook:
    return AlertWebhook("https://hooks.example/abc", store, tmp_path / "webhook.json",
                        levels=list(levels), client=httpx.Client(transport=receiver))


def test_webhook_sends_new_alerts_once_in_order_and_skips_old_ones(store, tmp_path):
    new_alert(store, 0.5)  # raised before the webhook was set up: never sent
    receiver = Receiver()
    hook = webhook(store, tmp_path, receiver)
    assert hook.run_once(now=datetime.now(UTC)) == 0
    time.sleep(0.01)
    first, second = new_alert(store, 1.0), new_alert(store, 2.0)
    new_alert(store, 3.0, level="warn")
    assert hook.run_once(now=later()) == 2
    assert [m["alert_id"] for m in receiver.got] == [first, second]
    assert receiver.got[0]["text"] == "[ALERT] hand at 1.0"
    assert hook.run_once(now=later()) == 0


def test_webhook_retries_server_errors_and_skips_refused_alerts(store, tmp_path):
    receiver = Receiver()
    hook = webhook(store, tmp_path, receiver)
    hook.run_once(now=datetime.now(UTC))
    time.sleep(0.01)
    first = new_alert(store, 1.0)
    receiver.answer = 503
    with pytest.raises(httpx.HTTPStatusError):
        hook.run_once(now=later())
    receiver.answer = 400
    assert hook.run_once(now=later()) == 0 and hook.skipped == 1
    receiver.answer = 200
    second = new_alert(store, 2.0)
    assert hook.run_once(now=later()) == 1
    assert [m["alert_id"] for m in receiver.got] == [second] and first != second


def test_webhook_url_must_be_http():
    with pytest.raises(ValueError, match="http"):
        AlertWebhook("ftp://x", None, None, levels=["alert"])  # type: ignore[arg-type]


# -- evidence clips -------------------------------------------------------------------------

def clip(n: int = 12, size: tuple[int, int] = (480, 960)) -> Clip:
    frames = np.zeros((n, *size, 3), np.uint8)
    for i in range(n):
        frames[i, :, : (i + 1) * size[1] // n] = 255
    return Clip("cam0", frames, np.arange(n, dtype=np.float64) / 6.0)


def test_write_clip_makes_a_readable_small_webm(tmp_path):
    path = tmp_path / "a.webm"
    write_clip(path, clip())
    video = cv2.VideoCapture(str(path))
    count, shape = 0, None
    while True:
        ok, frame = video.read()
        if not ok:
            break
        count, shape = count + 1, frame.shape
    video.release()
    assert count == 12 and shape == (320, 640, 3)
    assert not list(tmp_path.glob(".*"))


def test_writer_keeps_the_newest_clips_and_drops_when_busy(tmp_path):
    writer = EvidenceWriter(tmp_path, keep=2)
    assert not writer.save("0" * 32, clip())  # not started
    writer.start()
    for i in range(3):
        while not writer.save(f"{i:032x}", clip(4)):
            time.sleep(0.01)
        time.sleep(0.05)
    writer.stop()
    assert sorted(p.stem for p in tmp_path.glob("*.webm")) == [f"{1:032x}", f"{2:032x}"]
    assert writer.path(f"{2:032x}") is not None and writer.path("../x") is None
    with pytest.raises(ValueError):
        writer.save("../../etc", clip())


class Sink:
    def __init__(self) -> None:
        self.saved: list[tuple[str, int]] = []

    def save(self, alert_id: str, clip: Clip) -> bool:
        self.saved.append((alert_id, len(clip.frames)))
        return True


def test_manager_hands_over_a_clip_per_new_alert_level_alert(tmp_path):
    from test_event_manager import _registry
    engine = make_engine(f"sqlite:///{(tmp_path / 'vi.db').as_posix()}")
    upgrade_database(engine)
    alerts = AlertStore(engine)
    buffer = FrameBuffer("cam0", max_seconds=4.0)
    for i in range(60):  # 6 s at 10 fps
        buffer.append(Frame("cam0", i, i / 10, np.zeros((8, 8, 3), np.uint8)))
    sink = Sink()
    policy = rules({"cooldown_s": 30},
                   {"name": "tray", "level": "warn", "when": {"zone_id": "tray"}})
    raw = graph([zone(5.0), zone(5.5), zone(5.5, zone_id="tray", track="2")], policy)
    compiled = compile_graph(parse_graph(raw), _registry())
    run = Engine(compiled, Services(station_id="s1", frames={"cam0": buffer},
                                    events=EventStore(engine), alerts=alerts, evidence=sink),
                 ExecutionMode.DEPLOYED)
    for ts in (5.0, 5.5):
        assert not run.tick(ts).failed
    [press] = [a for a in alerts.list() if a["level"] == "alert"]
    assert press["count"] == 2  # the repeat merged: still one clip
    # up to the tick (5.0) of what the buffer holds (1.9-5.9 s); 10 fps thinned to 5 fps
    assert sink.saved == [(press["alert_id"], 16)]


def test_api_serves_the_clip_and_flags_it_in_the_list(tmp_path):
    settings = Settings(data_dir=tmp_path)
    with TestClient(create_app(settings)) as client:
        state = client.app.state  # type: ignore[attr-defined]
        alert_id = new_alert(state.alerts, 1.0)
        assert client.get(f"/v1/alerts/{alert_id}/clip").status_code == 404
        assert client.get("/v1/alerts").json()["alerts"][0]["clip"] is False
        write_clip(tmp_path / "evidence" / "alerts" / f"{alert_id}.webm", clip(4))
        reply = client.get(f"/v1/alerts/{alert_id}/clip")
        assert reply.status_code == 200 and reply.headers["content-type"] == "video/webm"
        assert client.get("/v1/alerts").json()["alerts"][0]["clip"] is True
