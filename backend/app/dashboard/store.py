"""Saved dashboard layouts, one JSON file per level and key (station id, station/camera,
workflow, workflow/node). A level nobody saved shows its default layout."""

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.core.files import replace_atomic
from app.dashboard.layout import Layout, Level, check_level, default_layout

MAX_KEY = 200


class LayoutError(ValueError):
    pass


class LayoutStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.Lock()

    def _path(self, level: Level, key: str) -> Path:
        if not key or len(key) > MAX_KEY:
            raise LayoutError(f"a dashboard key is 1-{MAX_KEY} characters")
        # Keys are workflow titles too (older revisions): a hash keeps file names safe.
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return self.root / f"{level}-{digest}.json"

    def get(self, level: Level, key: str) -> dict[str, Any]:
        """{layout, saved}: the saved layout, or the level's default (saved False). An
        unreadable file counts as unsaved, so a broken save never blanks a dashboard."""
        path = self._path(level, key)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            layout = Layout.model_validate(data["layout"])
            check_level(layout, level)
            return {"layout": layout.model_dump(mode="json"), "saved": True}
        except (OSError, ValueError, KeyError, TypeError):  # none saved, or unreadable
            pass
        return {"layout": default_layout(level).model_dump(mode="json"), "saved": False}

    def put(self, level: Level, key: str, layout: dict[str, Any]) -> dict[str, Any]:
        try:
            parsed = Layout.model_validate(layout)
            check_level(parsed, level)
        except ValidationError as exc:
            raise LayoutError("; ".join(e["msg"].removeprefix("Value error, ")
                                        for e in exc.errors())) from exc
        except ValueError as exc:
            raise LayoutError(str(exc)) from exc
        path = self._path(level, key)
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            replace_atomic(path, json.dumps({"level": level, "key": key,
                                             "layout": parsed.model_dump(mode="json")},
                                            indent=2))
        return {"layout": parsed.model_dump(mode="json"), "saved": True}

    def reset(self, level: Level, key: str) -> dict[str, Any]:
        """Back to the default layout (deletes the saved one; nothing saved is fine)."""
        with self._lock:
            self._path(level, key).unlink(missing_ok=True)
        return {"layout": default_layout(level).model_dump(mode="json"), "saved": False}
