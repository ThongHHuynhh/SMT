"""Edge devices enrolled with the cloud (F8): one-time enrollment codes, device tokens.

An operator adds a device for a station on the cloud and gets a short code (shown once,
valid for a day). The edge PC sends the code once (``vi edge enroll``) and receives a
long random token; from then on it calls the cloud with ``Authorization: Bearer
<token>``. Only SHA-256 hashes of codes and tokens are stored. A revoked device is
refused at once. A lost token is replaced by revoking the device and adding a new one.
"""

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Engine, select, update
from sqlalchemy.orm import Session

from app.core.names import check_safe_name
from app.storage.device_table import DeviceRow

CODE_TTL = timedelta(hours=24)
SEEN_EVERY = timedelta(minutes=1)  # last_seen_at is written at most this often
_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTVWXYZ23456789"  # no 0/O, 1/I/L, U
_CODE_LENGTH = 12  # about 59 bits; one use, a day


@dataclass(frozen=True, slots=True)
class Device:
    device_id: str
    station_id: str
    name: str


class EnrollError(ValueError):
    pass


class DeviceNotFound(LookupError):
    pass


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def normalize_code(code: str) -> str:
    """Codes are shown as ``ABCD-EFGH-JKMN``; dashes, spaces and case do not matter."""
    return "".join(c for c in code.upper() if c.isalnum())


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)  # SQLite drops the zone


class DeviceStore:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def add(self, station_id: str, name: str = "") -> tuple[dict[str, Any], str]:
        """A new device waiting to enroll, and its code (shown once)."""
        check_safe_name(station_id)
        name = name.strip()[:120] or station_id
        raw = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(_CODE_LENGTH))
        now = datetime.now(UTC)
        row = DeviceRow(device_id=uuid.uuid4().hex[:16], station_id=station_id, name=name,
                        code_hash=_hash(raw), code_expires_at=now + CODE_TTL, created_at=now)
        with Session(self._engine, expire_on_commit=False) as session, session.begin():
            session.add(row)
        code = "-".join(raw[i:i + 4] for i in range(0, _CODE_LENGTH, 4))
        return self._public(row), code

    def enroll(self, code: str, station_id: str) -> tuple[Device, str]:
        """Trade a code for a token, once. ``station_id`` is what the edge is set to; it must
        be the station the device was added for."""
        code_hash = _hash(normalize_code(code))
        now = datetime.now(UTC)
        with Session(self._engine, expire_on_commit=False) as session, session.begin():
            row = session.scalars(select(DeviceRow).where(DeviceRow.code_hash == code_hash)
                                  .with_for_update()).first()
            expires = _utc(row.code_expires_at) if row is not None else None
            if (row is None or row.revoked_at is not None or row.token_hash is not None
                    or expires is None or expires <= now):
                raise EnrollError("unknown, used or expired code; add the device again")
            if row.station_id != station_id:
                raise EnrollError(f"this code is for station {row.station_id!r}, but this edge "
                                  f"is {station_id!r}: set VI_STATION_ID={row.station_id}")
            token = "vit_" + secrets.token_urlsafe(32)
            # Only the first of two concurrent enrolls with one code wins.
            done = session.execute(
                update(DeviceRow).where(DeviceRow.device_id == row.device_id,
                                        DeviceRow.code_hash == code_hash,
                                        DeviceRow.token_hash.is_(None))
                .values(token_hash=_hash(token), code_hash=None, code_expires_at=None,
                        enrolled_at=now, last_seen_at=now))
            if done.rowcount != 1:  # type: ignore[attr-defined]
                raise EnrollError("unknown, used or expired code; add the device again")
            return Device(row.device_id, row.station_id, row.name), token

    def authenticate(self, token: str) -> Device | None:
        """The device a token belongs to, or None (unknown or revoked)."""
        if not token:
            return None
        now = datetime.now(UTC)
        with Session(self._engine, expire_on_commit=False) as session, session.begin():
            row = session.scalars(select(DeviceRow).where(
                DeviceRow.token_hash == _hash(token))).first()
            if row is None or row.revoked_at is not None:
                return None
            seen = _utc(row.last_seen_at)
            if seen is None or now - seen >= SEEN_EVERY:
                row.last_seen_at = now
            return Device(row.device_id, row.station_id, row.name)

    def list(self, station_id: str | None = None) -> list[dict[str, Any]]:
        query = select(DeviceRow).order_by(DeviceRow.created_at.desc())
        if station_id:
            query = query.where(DeviceRow.station_id == station_id)
        with Session(self._engine) as session:
            return [self._public(row) for row in session.scalars(query)]

    def revoke(self, device_id: str) -> dict[str, Any]:
        with Session(self._engine, expire_on_commit=False) as session, session.begin():
            row = session.get(DeviceRow, device_id)
            if row is None:
                raise DeviceNotFound(f"device {device_id!r} does not exist")
            if row.revoked_at is None:
                row.revoked_at = datetime.now(UTC)
                row.code_hash = row.code_expires_at = None
            return self._public(row)

    @staticmethod
    def _public(row: DeviceRow) -> dict[str, Any]:
        """Everything but the hashes."""
        def iso(value: datetime | None) -> str | None:
            v = _utc(value)
            return v.isoformat() if v else None

        if row.revoked_at is not None:
            state = "revoked"
        elif row.token_hash is not None:
            state = "enrolled"
        else:
            expires = _utc(row.code_expires_at)
            state = "waiting" if expires and expires > datetime.now(UTC) else "expired"
        return {"device_id": row.device_id, "station_id": row.station_id, "name": row.name,
                "state": state, "created_at": iso(row.created_at),
                "code_expires_at": iso(row.code_expires_at), "enrolled_at": iso(row.enrolled_at),
                "revoked_at": iso(row.revoked_at), "last_seen_at": iso(row.last_seen_at)}
