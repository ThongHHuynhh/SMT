"""Saved metric definitions, one JSON file each. Examples in ``configs/metrics`` are
copied in when missing."""

import shutil
import threading
from pathlib import Path

from pydantic import ValidationError

from app.core.files import replace_atomic
from app.core.names import is_safe_name
from app.metrics.compute import MetricSpec


class MetricNotFound(LookupError):
    pass


class MetricInvalid(ValueError):
    """A stored definition that cannot be read, or whose name differs from its file."""


class MetricLibrary:
    def __init__(self, root: Path, *, seed_dir: Path | None = None) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if seed_dir and seed_dir.is_dir():
            for path in seed_dir.glob("*.json"):
                if not (self.root / path.name).exists():
                    shutil.copyfile(path, self.root / path.name)

    def list(self) -> list[MetricSpec]:
        out = []
        for path in sorted(self.root.glob("*.json")):
            try:
                out.append(self._read(path))
            except MetricInvalid:
                continue  # a broken file never hides the others
        return out

    def get(self, name: str) -> MetricSpec:
        path = self._path(name)
        if not path.is_file():
            raise MetricNotFound(f"metric {name!r} not found")
        return self._read(path)

    @staticmethod
    def _read(path: Path) -> MetricSpec:
        try:
            spec = MetricSpec.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError) as exc:
            raise MetricInvalid(f"{path.name} is not a valid metric: {exc}") from exc
        if spec.name != path.stem:
            raise MetricInvalid(f"{path.name} holds metric {spec.name!r}; names must match")
        return spec

    def put(self, spec: MetricSpec) -> MetricSpec:
        with self._lock:
            replace_atomic(self._path(spec.name), spec.model_dump_json(indent=2))
        return spec

    def delete(self, name: str) -> None:
        path = self._path(name)
        if not path.is_file():
            raise MetricNotFound(f"metric {name!r} not found")
        path.unlink()

    def _path(self, name: str) -> Path:
        if not is_safe_name(name):
            raise MetricNotFound(f"metric {name!r} not found")
        return self.root / f"{name}.json"
