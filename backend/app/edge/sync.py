"""Edge sync (F8): an enrolled edge PC pulls its deployment from the cloud and pushes its
events, over outbound HTTPS only.

- Enroll once with ``vi edge enroll <cloud-url> <code>``: the device token is kept in
  ``<data_dir>/edge/device.json`` (owner-only file).
- Every ``VI_SYNC_S`` seconds: pull the station's active deployment. A new cloud revision
  is checked (SHA-256 of what was received, and it must compile here) and then deployed
  locally as a new local revision; live monitoring restarts on it by itself. Local deploys
  stay possible; the cloud's next new revision replaces them.
- Taught sets the deployment uses are fetched with it (it is not deployed without them),
  and checked again every round: a set taught again on the cloud replaces the edge's copy
  and restarts live monitoring.
- Then push stored events in batches from the outbox; each batch leaves the outbox only
  after the cloud answered. A lost answer means a resend, which the cloud skips, so every
  event arrives once however long the network was down.
- Events the cloud refuses (for example a field longer than its column) are dropped from
  the outbox and counted, so one bad event never blocks the rest.
"""

import hashlib
import json
import logging
import os
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ValidationError

from app.core.files import replace_atomic
from app.learning.prototypes import PrototypeError, PrototypeSet, from_bundle, set_version
from app.learning.service import prototype_names
from app.platform.deployments import Deployment, DeploymentStore
from app.platform.graph import GraphError, GraphSpec, compile_graph
from app.platform.registry import Registry
from app.storage.alerts import AlertStore, Cursor, cursor_of
from app.storage.events import EventIn, EventStore

log = logging.getLogger(__name__)
BATCH = 500
ALERT_SETTLE_S = 2.0  # alerts changed this recently wait a round: a save may be committing
MAX_BATCHES = 20  # per sync round, so a long backlog never starves the deployment pull
TIMEOUT_S = 30.0
CONTENT_HASH = "X-Content-SHA256"
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


class SyncError(RuntimeError):
    pass


class Identity(BaseModel):
    cloud_url: str
    device_id: str
    station_id: str
    name: str
    token: str
    enrolled_at: datetime


def check_cloud_url(url: str, *, allow_http: bool = False) -> str:
    """The cloud's base URL without a trailing slash. HTTPS, except on this machine or with
    ``allow_http`` (a test lab): the device token must not cross a network in clear text."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise SyncError(f"not a cloud URL: {url!r}")
    if parsed.scheme == "http" and parsed.hostname not in _LOOPBACK and not allow_http:
        raise SyncError("use https:// for the cloud (http only for this machine, or with "
                        "--allow-http in a test lab)")
    return url.strip().rstrip("/")


def identity_path(root: Path) -> Path:
    return root / "device.json"


def load_identity(root: Path) -> Identity | None:
    path = identity_path(root)
    if not path.is_file():
        return None
    try:
        return Identity.model_validate_json(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SyncError(f"cannot read {path}: {exc}") from exc
    except ValidationError as exc:  # field names only: the values hold the token
        fields = ", ".join(".".join(map(str, e["loc"])) or "file" for e in exc.errors())
        raise SyncError(f"cannot read {path}: bad or missing {fields}; enroll again") from None


def enroll(root: Path, cloud_url: str, code: str, station_id: str, *,
           client: httpx.Client | None = None, allow_http: bool = False,
           force: bool = False) -> dict[str, Any]:
    """Trade a one-time code for a device token and keep it. Returns the identity without
    the token."""
    url = check_cloud_url(cloud_url, allow_http=allow_http)
    if identity_path(root).exists() and not force:
        raise SyncError("this edge is already enrolled; repeat with --force to replace it")
    own = client is None
    http = client or httpx.Client(timeout=TIMEOUT_S)
    try:
        reply = http.post(f"{url}/v1/edge/enroll", json={"code": code, "station_id": station_id})
    except httpx.HTTPError as exc:
        raise SyncError(f"cannot reach {url}: {exc}") from exc
    finally:
        if own:
            http.close()
    if reply.status_code != 200:
        raise SyncError(f"enrollment refused ({reply.status_code}): {_detail(reply)}")
    body = reply.json()
    identity = Identity(cloud_url=url, device_id=body["device_id"],
                        station_id=body["station_id"], name=body.get("name", ""),
                        token=body["token"], enrolled_at=datetime.now(UTC))
    root.mkdir(parents=True, exist_ok=True)
    (root / "sync.json").unlink(missing_ok=True)  # revisions of the old enrollment
    path = identity_path(root)
    replace_atomic(path, identity.model_dump_json(indent=2))  # temp files are owner-only
    os.chmod(path, 0o600)
    return identity.model_dump(mode="json", exclude={"token"})


def _detail(reply: httpx.Response) -> str:
    try:
        return str(reply.json().get("detail", reply.text))[:300]
    except ValueError:
        return reply.text[:300]


class EdgeSync:
    def __init__(self, root: Path, *, deployments: DeploymentStore, events: EventStore,
                 registry: Registry, station_id: str, interval_s: float = 10.0,
                 client: httpx.Client | None = None, prototypes_dir: Path | None = None,
                 on_sets_changed: Callable[[str], None] | None = None,
                 alerts: AlertStore | None = None) -> None:
        self.root = root
        self.alerts = alerts
        self.prototypes_dir = prototypes_dir
        self.on_sets_changed = on_sets_changed  # e.g. restart live monitoring
        self._reload_owed = False  # a set changed; live has not been told yet
        self.deployments, self.events, self.registry = deployments, events, registry
        self.station_id = station_id
        self.interval_s = interval_s
        self._client = client
        self._own_client = client is None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._round = threading.Lock()  # one sync round at a time
        self._lock = threading.Lock()  # status fields
        self._status: dict[str, Any] = {"last_pull_at": None, "last_push_at": None,
                                        "pushed": 0, "rejected": 0, "alerts_pushed": 0,
                                        "error": None,
                                        "warning": None}
        # Queue every event written once the device file exists, from this moment on: no
        # gap between enrolling and the next sync round, and none at start-up.
        events.outbox = lambda: identity_path(root).is_file()

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        self._check_enrolled()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="edge-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=TIMEOUT_S + 5)
            if self._thread.is_alive():  # stuck in a request: leave its client open
                log.warning("edge sync did not stop within %.0f s", TIMEOUT_S + 5)
                return
            self._thread = None
        if self._own_client and self._client is not None:
            self._client.close()
            self._client = None

    def wake(self) -> None:
        """Sync now instead of at the next interval."""
        self._wake.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.run_once()
            self._wake.wait(self.interval_s)
            self._wake.clear()

    # -- one round -------------------------------------------------------------

    def _check_enrolled(self) -> Identity | None:
        try:
            return load_identity(self.root)
        except SyncError as exc:
            self._set(error=str(exc))
            return None

    def run_once(self) -> None:
        with self._round:
            identity = self._check_enrolled()
            if identity is None:
                return
            if identity.station_id != self.station_id:
                self._set(error=f"enrolled for station {identity.station_id!r} but "
                                f"VI_STATION_ID is {self.station_id!r}")
                return
            # Pull and push fail apart: a deployment this edge cannot run must not hold
            # back the events of the one it runs.
            errors, warning = [], None
            for step in (self._pull, self._push, self._push_alerts):
                if self._stop.is_set():
                    return
                try:
                    warning = step(identity) or warning
                except SyncError as exc:
                    errors.append(str(exc))
                except httpx.HTTPError as exc:
                    errors.append(f"cloud unreachable: {exc}")
                except Exception as exc:  # the loop must survive anything
                    log.exception("edge sync failed")
                    errors.append(f"{type(exc).__name__}: {exc}")
            self._set(error="; ".join(errors) or None, warning=warning)

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=TIMEOUT_S)
        return self._client

    @staticmethod
    def _auth(identity: Identity) -> dict[str, str]:
        return {"Authorization": f"Bearer {identity.token}"}

    def _refused(self, reply: httpx.Response, what: str) -> SyncError:
        if reply.status_code == 401:
            return SyncError("the cloud refused this device's token (revoked?); enroll again")
        return SyncError(f"{what} failed ({reply.status_code}): {_detail(reply)}")

    def _pull(self, identity: Identity) -> str | None:
        state = self._state(identity)
        params = {"after": state["cloud_revision"]} if state.get("cloud_revision") else {}
        reply = self._http().get(f"{identity.cloud_url}/v1/edge/deployment", params=params,
                                 headers=self._auth(identity))
        if reply.status_code == 204:
            self._set(last_pull_at=_now())
            active = self.deployments.active()
            if active is not None:
                self._fetch_sets(identity, active.graph, strict=False)
            if self._reload_owed:  # also from an earlier round that failed half-way
                self._reload_owed = False
                if self.on_sets_changed is not None:
                    self.on_sets_changed("taught set updated from the cloud")
            return None
        if reply.status_code != 200:
            raise self._refused(reply, "deployment pull")
        sent = reply.headers.get(CONTENT_HASH)
        if not sent or hashlib.sha256(reply.content).hexdigest() != sent:
            raise SyncError("deployment download does not match its SHA-256; not deployed")
        try:
            cloud = Deployment.model_validate_json(reply.content)
        except ValidationError as exc:
            raise SyncError(f"cannot read the cloud deployment: {exc}") from exc
        if cloud.station_id != identity.station_id:
            raise SyncError(f"cloud sent a deployment for {cloud.station_id!r}; not deployed")
        try:
            compiled = compile_graph(cloud.graph, self.registry)
        except GraphError as exc:
            raise SyncError(f"cloud revision {cloud.revision} cannot run on this edge "
                            f"(update the edge software?): {exc}") from exc
        self._fetch_sets(identity, cloud.graph, strict=True)  # before deploying: live needs them
        warning = None
        if compiled.hash != cloud.graph_hash:  # e.g. this release fills in new defaults
            warning = (f"cloud revision {cloud.revision} runs here with a different graph hash; "
                       "edge and cloud software differ")
        note = f"cloud revision {cloud.revision}" + (f": {cloud.note}" if cloud.note else "")
        local, _ = self.deployments.deploy(cloud.graph, note=note[:500])
        self._reload_owed = False  # live restarts on the new revision with the new sets
        self._save_state({"device_id": identity.device_id, "cloud_revision": cloud.revision,
                          "local_revision": local.revision})
        self._set(last_pull_at=_now())
        log.info("deployed cloud revision %s as local revision %s", cloud.revision,
                 local.revision)
        return warning

    def _fetch_sets(self, identity: Identity, graph: GraphSpec, *, strict: bool) -> list[str]:
        """Bring the graph's taught sets up to date; returns the names that changed.
        ``strict``: a set the cloud cannot give and this edge lacks is an error (a new
        deployment); otherwise such sets are left alone (a set taught on this edge)."""
        if self.prototypes_dir is None:
            return []
        changed = []
        for name in dict.fromkeys(prototype_names(graph)):
            try:
                local: PrototypeSet | None = PrototypeSet.load(self.prototypes_dir, name)
            except (PrototypeError, OSError, ValueError, KeyError):
                local = None
            params = {"have": set_version(local)} if local is not None else {}
            reply = self._http().get(f"{identity.cloud_url}/v1/edge/prototypes/{name}",
                                     params=params, headers=self._auth(identity))
            if reply.status_code == 204:
                continue
            if reply.status_code == 404:
                if strict and local is None:
                    raise SyncError(f"taught set {name!r} is on neither the cloud nor this "
                                    f"edge: {_detail(reply)}; not deployed")
                continue
            if reply.status_code != 200:
                raise self._refused(reply, f"taught set {name!r} download")
            sent = reply.headers.get(CONTENT_HASH)
            if not sent or hashlib.sha256(reply.content).hexdigest() != sent:
                raise SyncError(f"taught set {name!r} does not match its SHA-256; not used")
            try:
                fetched = from_bundle(reply.json())
            except (PrototypeError, ValueError) as exc:
                raise SyncError(f"taught set {name!r}: {exc}") from exc
            if fetched.name != name:
                raise SyncError(f"cloud sent set {fetched.name!r} for {name!r}")
            fetched.save(self.prototypes_dir)  # atomic: index.json is the commit point
            self._reload_owed = True
            changed.append(name)
            log.info("taught set %s updated from the cloud", name)
        return changed

    def _push(self, identity: Identity) -> None:
        for _ in range(MAX_BATCHES):
            if self._stop.is_set():
                return
            rows = self.events.outbox_batch(BATCH)
            if not rows:
                break
            # Rows the cloud would refuse (or that cannot even be sent as JSON, e.g. NaN in
            # the evidence) are dropped here, so they never block the batch.
            sendable, local_rejects = [], []
            for row in rows:
                try:
                    EventIn.model_validate(row)
                    sendable.append(row)
                except (ValidationError, ValueError) as exc:
                    local_rejects.append({"event_id": row["event_id"], "error": str(exc)[:200]})
            rejected = list(local_rejects)
            if sendable:
                reply = self._http().post(f"{identity.cloud_url}/v1/edge/events",
                                          json={"events": sendable},
                                          headers=self._auth(identity))
                if reply.status_code != 200:
                    raise self._refused(reply, "event push")
                rejected += reply.json().get("rejected") or []
            for item in rejected[:5]:
                log.warning("cloud refused event %s: %s", item.get("event_id"), item.get("error"))
            self.events.outbox_done([r["event_id"] for r in rows])
            with self._lock:
                self._status["pushed"] += len(rows) - len(rejected)
                self._status["rejected"] += len(rejected)
                self._status["last_push_at"] = _now()
            if len(rows) < BATCH:
                break

    def _push_alerts(self, identity: Identity) -> str | None:
        """Send alerts raised or changed since the last push (status changes included).
        The cloud keeps the newest copy of each, so a resend is harmless."""
        if self.alerts is None:
            return None
        path = self.root / "alerts-sync.json"
        cursor = _alert_cursor(path, identity)
        before = datetime.now(UTC) - timedelta(seconds=ALERT_SETTLE_S)
        for _ in range(MAX_BATCHES):
            if self._stop.is_set():
                return None
            rows = self.alerts.changed(cursor, before=before, limit=BATCH)
            if not rows:
                break
            reply = self._http().post(f"{identity.cloud_url}/v1/edge/alerts",
                                      json={"alerts": rows}, headers=self._auth(identity))
            if reply.status_code == 404:  # a cloud older than alert sync
                return "the cloud does not take alerts yet (update the cloud software)"
            if reply.status_code != 200:
                raise self._refused(reply, "alert push")
            for item in (reply.json().get("rejected") or [])[:5]:
                log.warning("cloud refused alert %s: %s", item.get("alert_id"),
                            item.get("error"))
            cursor = cursor_of(rows[-1], "updated_at")
            replace_atomic(path, json.dumps({"device_id": identity.device_id,
                                             "updated_at": cursor[0].isoformat(),
                                             "alert_id": cursor[1]}))
            with self._lock:
                self._status["alerts_pushed"] += len(rows)
            if len(rows) < BATCH:
                break
        return None

    # -- state -------------------------------------------------------------------

    def _state(self, identity: Identity | None) -> dict[str, Any]:
        """Revisions pulled by this enrollment (empty after enrolling again)."""
        path = self.root / "sync.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict) or identity is None \
                or data.get("device_id") != identity.device_id:
            return {}
        return data

    def _save_state(self, state: dict[str, Any]) -> None:
        replace_atomic(self.root / "sync.json", json.dumps(state, indent=2))

    def _set(self, **fields: Any) -> None:
        with self._lock:
            self._status.update(fields)

    def status(self) -> dict[str, Any]:
        error: str | None = None
        try:
            identity = load_identity(self.root)
        except SyncError as exc:
            identity, error = None, str(exc)
        with self._lock:
            status = dict(self._status)
        if error:
            status["error"] = error
        state = self._state(identity)
        return {"enrolled": identity is not None,
                **(identity.model_dump(mode="json", exclude={"token"}) if identity else {}),
                "cloud_revision": state.get("cloud_revision"),
                "local_revision": state.get("local_revision"),
                "pending": self.events.outbox_pending() if identity else 0,
                "interval_s": self.interval_s, **status}


def _alert_cursor(path: Path, identity: Identity) -> Cursor | None:
    """Where the last alert push stopped; None (send all) for a new enrollment."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("device_id") != identity.device_id:
            return None
        return datetime.fromisoformat(data["updated_at"]), str(data["alert_id"])
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SyncError(f"cannot read {path}: {exc}; delete it to send every alert "
                        "again") from exc


def _now() -> str:
    return datetime.now(UTC).isoformat()
