"""Blob storage (F8): files by key, on local disk or in S3.

The cloud keeps deployment bundles, prototype sets and evidence here; the edge keeps
the same keys on disk. Keys are relative paths of safe parts (``prototypes/my-set/
index.json``), so a key means the same file in both places and can never leave the
store's folder. Keys are lower case: Windows and macOS disks do not tell ``A`` from
``a``, S3 does, so mixed case would make one key two blobs in the cloud and one file on
the edge.

S3 needs the ``aws`` extra (``uv sync --extra aws``). ``VI_AWS_ENDPOINT_URL`` points
it at a stand-in (moto, LocalStack) instead of AWS.
"""

import re
from pathlib import Path
from typing import Any, Protocol

from app.core.files import replace_atomic
from app.core.names import is_safe_name
from app.core.settings import Settings

MAX_KEY = 512
_PART = re.compile(r"[a-z0-9_\-](?:[a-z0-9_.\-]{0,126}[a-z0-9_\-])?")


class BlobNotFound(KeyError):
    pass


def check_key(key: str) -> str:
    """A relative path of parts made of lower-case letters, digits, ``. _ -``; no part starts
    or ends with a dot or is a Windows device name. Returns the key or raises ValueError."""
    parts = key.split("/")
    if not key or len(key) > MAX_KEY or not all(
            _PART.fullmatch(p) and is_safe_name(p.split(".")[0] or "x") for p in parts):
        raise ValueError(f"bad blob key {key!r}: use parts of lower-case letters, digits, '.', "
                         "'_' or '-' joined by '/', not starting or ending with '.'")
    return key


class BlobStore(Protocol):
    def put(self, key: str, data: bytes) -> None:
        """Write the whole blob; readers see the old or the new content, never a part."""

    def get(self, key: str) -> bytes:
        """The blob's content; BlobNotFound when there is none."""

    def exists(self, key: str) -> bool: ...

    def delete(self, key: str) -> None:
        """Remove the blob; a missing blob is not an error."""

    def list(self, prefix: str = "") -> list[str]:
        """Keys under ``prefix`` (a folder such as ``prototypes/`` or a key start), sorted."""


class LocalBlobStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        path = self.root.joinpath(*check_key(key).split("/"))
        # A link inside the folder (symlink, Windows junction) must not lead out of it. Only
        # this app writes the folder, so a link swapped in between check and use is out of scope.
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError(f"blob key {key!r} leads outside the blob folder")
        return path

    def put(self, key: str, data: bytes) -> None:
        replace_atomic(self._path(key), data)

    def get(self, key: str) -> bytes:
        path = self._path(key)
        if not path.is_file():  # missing, or a folder (Windows refuses to read one)
            raise BlobNotFound(key)
        try:
            return path.read_bytes()
        except FileNotFoundError as exc:  # deleted meanwhile
            raise BlobNotFound(key) from exc

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def delete(self, key: str) -> None:
        path = self._path(key)
        if path.is_file():
            path.unlink(missing_ok=True)

    def list(self, prefix: str = "") -> list[str]:
        if not self.root.is_dir():
            return []
        keys = []
        for path in self.root.rglob("*"):
            if not path.is_file():
                continue
            key = path.relative_to(self.root).as_posix()
            if key.startswith(prefix) and not any(p.startswith(".") for p in key.split("/")):
                keys.append(key)  # temp files of a write in progress start with a dot
        return sorted(keys)


def aws_client(service: str, *, region: str = "", endpoint_url: str = "") -> Any:
    try:
        import boto3
    except ImportError as exc:
        raise RuntimeError(f"{service.upper()} needs the aws extra: uv sync --extra aws") from exc
    return boto3.client(service, region_name=region or None, endpoint_url=endpoint_url or None)


class S3BlobStore:
    """Blobs in one S3 bucket under ``prefix``. Writes are single PUTs, so a reader sees the
    old or the new object, never a part."""

    def __init__(self, bucket: str, prefix: str = "", *, client: Any) -> None:
        if not bucket:
            raise ValueError("S3 blob storage needs a bucket (VI_S3_BUCKET)")
        if prefix:
            check_key(prefix.rstrip("/"))
        self.bucket = bucket
        self.prefix = prefix.rstrip("/") + "/" if prefix else ""
        self.client = client

    def _key(self, key: str) -> str:
        return self.prefix + check_key(key)

    def put(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=self._key(key), Body=data)

    def get(self, key: str) -> bytes:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=self._key(key))
        except self.client.exceptions.NoSuchKey as exc:
            raise BlobNotFound(key) from exc
        body: bytes = response["Body"].read()
        return body

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=self._key(key))
        except self.client.exceptions.ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False
            raise
        return True

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=self._key(key))

    def list(self, prefix: str = "") -> list[str]:
        keys = []
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self.prefix + prefix)
        for page in pages:
            keys += [item["Key"][len(self.prefix):] for item in page.get("Contents", [])]
        return sorted(keys)


def open_blob_store(settings: Settings) -> BlobStore:
    if settings.blob_backend == "s3":
        return S3BlobStore(settings.s3_bucket, settings.s3_prefix, client=aws_client(
            "s3", region=settings.aws_region, endpoint_url=settings.aws_endpoint_url))
    return LocalBlobStore(settings.blobs_dir)
