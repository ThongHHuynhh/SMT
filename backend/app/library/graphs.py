"""Saved graphs (editor drafts). A saved graph may be invalid; deploying validates it.

Example graphs in ``configs/graphs`` are copied in when missing, except those deleted here
(their names are kept in ``.removed-examples.txt`` so a restart does not bring them back).
"""

import json
import shutil
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.files import replace_atomic
from app.core.names import is_safe_name
from app.platform.graph import GraphSpec


class GraphNotFound(LookupError):
    pass


REMOVED = ".removed-examples.txt"  # one deleted graph name per line; not a *.json file


class GraphLibrary:
    def __init__(self, root: Path, *, seed_dir: Path | None = None) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if seed_dir and seed_dir.is_dir():  # add example graphs the library does not have yet
            removed = self._removed()
            for path in seed_dir.glob("*.json"):
                if path.stem not in removed and not (self.root / path.name).exists():
                    shutil.copyfile(path, self.root / path.name)

    def list(self) -> list[dict[str, Any]]:
        rows = []
        for path in sorted(self.root.glob("*.json")):
            try:
                title = json.loads(path.read_text(encoding="utf-8")).get("name", "")
            except (OSError, ValueError):
                title = ""
            rows.append({"name": path.stem, "title": title,
                         "updated_at": datetime.fromtimestamp(path.stat().st_mtime, UTC)})
        return rows

    def get(self, name: str) -> GraphSpec:
        path = self._path(name)
        if not path.is_file():
            raise GraphNotFound(f"graph {name!r} not found")
        return GraphSpec.model_validate_json(path.read_text(encoding="utf-8"))

    def put(self, name: str, graph: GraphSpec) -> GraphSpec:
        with self._lock:
            replace_atomic(self._path(name), graph.model_dump_json(indent=2, exclude_none=True))
        return graph

    def delete(self, name: str) -> None:
        path = self._path(name)
        with self._lock:
            if not path.is_file():
                raise GraphNotFound(f"graph {name!r} not found")
            removed = self._removed() | {name}
            replace_atomic(self.root / REMOVED, "".join(f"{n}\n" for n in sorted(removed)))
            path.unlink()

    def _removed(self) -> set[str]:
        try:
            text = (self.root / REMOVED).read_text(encoding="utf-8")
        except OSError:
            return set()
        return {line.strip() for line in text.splitlines() if is_safe_name(line.strip())}

    def _path(self, name: str) -> Path:
        if not is_safe_name(name):
            raise GraphNotFound(f"graph {name!r} not found")
        return self.root / f"{name}.json"
