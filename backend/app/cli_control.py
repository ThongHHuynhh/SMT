"""``vi devices`` (cloud) and ``vi edge`` (edge PC): enroll edge PCs with the cloud.

On the cloud machine:   vi devices add station-1 --name "Line 1 PC"   (prints a one-time code)
                        vi devices list | vi devices revoke <device-id>
                        vi deploy graph.json --station station-1      (the station's edge pulls it)
On the edge PC:         vi edge enroll https://cloud.example.com ABCD-EFGH-JKMN
                        vi edge status
"""

import argparse
import json
import sys
from typing import Any

from app.control.devices import DeviceNotFound, DeviceStore
from app.core.settings import Settings
from app.edge.sync import enroll, load_identity
from app.storage.db import make_engine, upgrade_database
from app.storage.events import EventStore


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, default=str))


def _engine(settings: Settings) -> Any:
    engine = make_engine(settings.resolved_database_url)
    upgrade_database(engine)
    return engine


def cmd_devices_add(args: argparse.Namespace, settings: Settings) -> int:
    try:
        device, code = DeviceStore(_engine(settings)).add(args.station, args.name)
    except ValueError as exc:
        print(json.dumps({"error": f"station {args.station!r}: {exc}"}), file=sys.stderr)
        return 2
    _print({**device, "code": code})
    print(f"Enroll on the edge PC within 24 h:  vi edge enroll <cloud-url> {code}",
          file=sys.stderr)
    return 0


def cmd_devices_list(args: argparse.Namespace, settings: Settings) -> int:
    _print(DeviceStore(_engine(settings)).list(args.station))
    return 0


def cmd_devices_revoke(args: argparse.Namespace, settings: Settings) -> int:
    try:
        _print(DeviceStore(_engine(settings)).revoke(args.device_id))
    except DeviceNotFound as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    return 0


def cmd_edge_enroll(args: argparse.Namespace, settings: Settings) -> int:
    identity = enroll(settings.data_dir / "edge", args.cloud_url, args.code, settings.station_id,
                      allow_http=args.allow_http, force=args.force)
    _print(identity)
    print("Enrolled. A running server starts syncing within its sync interval.", file=sys.stderr)
    return 0


def cmd_edge_status(args: argparse.Namespace, settings: Settings) -> int:
    root = settings.data_dir / "edge"
    identity = load_identity(root)
    if identity is None:
        _print({"enrolled": False})
        return 0
    state_path = root / "sync.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    _print({"enrolled": True, **identity.model_dump(mode="json", exclude={"token"}), **state,
            "pending": EventStore(_engine(settings)).outbox_pending(),
            "station_matches": identity.station_id == settings.station_id})
    return 0


def add_control_commands(sub: Any) -> None:
    devices = sub.add_parser("devices", help="cloud: edge PCs enrolled per station")
    actions = devices.add_subparsers(dest="action", required=True)
    add = actions.add_parser("add", help="add a device and print its one-time enrollment code")
    add.add_argument("station", help="station id, as VI_STATION_ID on that edge PC")
    add.add_argument("--name", default="")
    add.set_defaults(func=cmd_devices_add)
    show = actions.add_parser("list", help="devices, their state and when they were last seen")
    show.add_argument("--station", default=None)
    show.set_defaults(func=cmd_devices_list)
    revoke = actions.add_parser("revoke", help="refuse a device's token from now on")
    revoke.add_argument("device_id")
    revoke.set_defaults(func=cmd_devices_revoke)

    edge = sub.add_parser("edge", help="edge PC: link to the cloud")
    edge_actions = edge.add_subparsers(dest="action", required=True)
    join = edge_actions.add_parser("enroll", help="trade a one-time code for a device token")
    join.add_argument("cloud_url", help="e.g. https://cloud.example.com")
    join.add_argument("code", help="from 'vi devices add' on the cloud")
    join.add_argument("--allow-http", action="store_true",
                      help="allow http:// to another machine (test labs only)")
    join.add_argument("--force", action="store_true", help="replace an existing enrollment")
    join.set_defaults(func=cmd_edge_enroll)
    status = edge_actions.add_parser("status", help="enrollment, revisions, events waiting")
    status.set_defaults(func=cmd_edge_status)
