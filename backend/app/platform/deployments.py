"""Versioned deployments of a graph to a station, with rollback.

Each deploy writes an immutable revision file, then points ``active.json`` at
it. A revision file is created exclusively (hard link from a finished temp
file), so two processes can never take the same number or overwrite one.
``active.json`` is replaced atomically. A rollback is a new revision with an
old graph, so history only grows. Deploying a graph identical to the active
one is a no-op.

Files this code cannot read (written by newer software, or damaged) are logged
and skipped, so a station can always deploy its way out.
"""

import logging
import os
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from app.platform.graph import CompiledGraph, GraphSpec, compile_graph
from app.platform.registry import Registry

log = logging.getLogger(__name__)


class Deployment(BaseModel):
    schema_version: Literal[1] = 1
    revision: int = Field(ge=1)
    graph_hash: str
    deployed_at: datetime
    station_id: str
    note: str = ""
    rollback_of: int | None = None
    graph: GraphSpec

    def summary(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"graph"})


class DeploymentNotFound(LookupError):
    pass


class DeploymentStore:
    def __init__(self, root: Path, registry: Registry, *, station_id: str) -> None:
        self.root = root
        self.registry = registry
        self.station_id = station_id
        self._revisions_dir = root / "revisions"
        self._active_path = root / "active.json"
        self._lock = threading.Lock()
        self._revisions_dir.mkdir(parents=True, exist_ok=True)

    def deploy(self, graph: GraphSpec, *, note: str = "") -> tuple[Deployment, bool]:
        """Validate and activate ``graph``. Returns (deployment, created).

        ``created`` is False when the graph equals the active one. Raises
        ``GraphError`` if the graph does not compile.
        """
        compiled = compile_graph(graph, self.registry)
        with self._lock:
            active = self._read_active()
            if active and active.graph_hash == compiled.hash and active.graph == graph:
                return active, False
            return self._activate(compiled, note=note, rollback_of=None), True

    def rollback(self, revision: int | None = None) -> Deployment:
        """Redeploy an earlier revision's graph.

        Default: the revision before the active one. After a rollback, the
        default steps back from the revision that was restored, so repeated
        rollbacks walk back through history instead of alternating.
        """
        with self._lock:
            if revision is None:
                active = self._read_active()
                if active is None:
                    raise DeploymentNotFound("nothing is deployed")
                current = active.rollback_of or active.revision
                earlier = [r for r in self._revision_files() if r < current]
                if not earlier:
                    raise DeploymentNotFound("no earlier revision to roll back to")
                revision = earlier[-1]
            target = self._read_revision(revision)
            compiled = compile_graph(target.graph, self.registry)
            return self._activate(compiled, note=f"rollback to revision {revision}",
                                  rollback_of=revision)

    def active(self) -> Deployment | None:
        with self._lock:
            return self._read_active()

    def get(self, revision: int) -> Deployment:
        with self._lock:
            return self._read_revision(revision)

    def history(self) -> list[dict[str, Any]]:
        """Summaries, newest first. Unreadable revision files are listed with an error."""
        with self._lock:
            rows: list[dict[str, Any]] = []
            for number, path in sorted(self._revision_files().items(), reverse=True):
                deployment = _read(path)
                rows.append(deployment.summary() if deployment else
                            {"revision": number, "error": f"cannot read {path.name}"})
            return rows

    def _activate(self, compiled: CompiledGraph, *, note: str,
                  rollback_of: int | None) -> Deployment:
        existing = self._revision_files()
        number = (max(existing) + 1) if existing else 1
        while True:
            deployment = Deployment(
                revision=number, graph_hash=compiled.hash, deployed_at=datetime.now(UTC),
                station_id=self.station_id, note=note, rollback_of=rollback_of,
                graph=compiled.spec,
            )
            text = deployment.model_dump_json(indent=2)
            if _create_exclusive(self._revisions_dir / f"{number:06d}.json", text):
                break
            number += 1  # another process took this number
        _replace_atomic(self._active_path, text)
        return deployment

    def _revision_files(self) -> dict[int, Path]:
        return {int(p.stem): p for p in self._revisions_dir.glob("*.json") if p.stem.isdigit()}

    def _read_revision(self, revision: int) -> Deployment:
        path = self._revision_files().get(revision)
        if path is None:
            raise DeploymentNotFound(f"revision {revision} does not exist")
        deployment = _read(path)
        if deployment is None:
            raise DeploymentNotFound(f"revision {revision} cannot be read by this version")
        return deployment

    def _read_active(self) -> Deployment | None:
        if not self._active_path.is_file():
            return None
        return _read(self._active_path)


def _read(path: Path) -> Deployment | None:
    try:
        return Deployment.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError) as exc:
        log.error("cannot read deployment file %s: %s", path, exc)
        return None


def _write_temp(directory: Path, name: str, text: str) -> Path:
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return Path(tmp)


def _create_exclusive(path: Path, text: str) -> bool:
    """Write ``path`` complete or not at all. False if it already exists."""
    tmp = _write_temp(path.parent, path.name, text)
    try:
        os.link(tmp, path)
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)


def _replace_atomic(path: Path, text: str, attempts: int = 5) -> None:
    """Atomic replace. Retries briefly on Windows, where a reader holding the file blocks it."""
    tmp = _write_temp(path.parent, path.name, text)
    try:
        for attempt in range(attempts):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == attempts - 1:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)
