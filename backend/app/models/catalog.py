"""Model catalogue: the models each function block can run, with where they come from.

A function block (``inference.pose``, ``inference.video_embed``, ...) is one node with a
``model`` setting. Every model for that function returns the same output, so swapping
the model is changing that setting: wires and other settings stay. Each entry records
its licence, source and the install extra it needs, so the tech in use can be checked.
"""

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from typing import Any

from pydantic import Field


@cache
def _importable(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


@dataclass(frozen=True, slots=True)
class ModelEntry:
    id: str  # unique within its function, e.g. "rtmw-balanced"
    function: str  # e.g. "pose"
    title: str
    licence: str
    source: str  # where the code and weights come from
    build: Callable[[Any], Any]  # (block params) -> loaded model, cached by the block
    extra: str = ""  # `uv sync --extra <extra>` needed
    requires: tuple[str, ...] = ()  # Python modules that must be importable
    notes: str = ""
    settings: tuple[str, ...] = field(default=())  # block settings this model uses

    def installed(self) -> bool:
        return all(_importable(m) for m in self.requires)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "function": self.function, "title": self.title,
                "licence": self.licence, "source": self.source, "extra": self.extra,
                "installed": self.installed(), "notes": self.notes,
                "settings": list(self.settings)}


class ModelCatalog:
    def __init__(self) -> None:
        self._entries: dict[str, dict[str, ModelEntry]] = {}

    def register(self, entry: ModelEntry) -> None:
        models = self._entries.setdefault(entry.function, {})
        if entry.id in models:
            raise ValueError(f"model {entry.id!r} is already registered for {entry.function!r}")
        models[entry.id] = entry

    def ids(self, function: str) -> list[str]:
        return list(self._entries.get(function, {}))

    def get(self, function: str, model_id: str) -> ModelEntry:
        entry = self._entries.get(function, {}).get(model_id)
        if entry is None:
            raise ValueError(f"unknown {function} model {model_id!r}; "
                             f"choose one of {', '.join(self.ids(function)) or 'none'}")
        return entry

    def entries(self) -> list[ModelEntry]:
        return [e for models in self._entries.values() for e in models.values()]

    def to_dict(self) -> dict[str, Any]:
        return {"functions": {fn: [e.to_dict() for e in models.values()]
                              for fn, models in self._entries.items()}}

    def model_field(self, function: str, default: str, description: str) -> Any:
        """A ``model`` setting for a function block: a choice of this function's models.

        The options and their labels are read when the schema is built, so a model
        registered later still shows up; labels mark models whose extra is missing.
        """

        def extra(schema: dict[str, Any]) -> None:
            entries = list(self._entries.get(function, {}).values())
            schema["enum"] = [e.id for e in entries]
            schema["x-option-labels"] = {
                e.id: e.title if e.installed() else f"{e.title} (needs --extra {e.extra})"
                for e in entries}

        return Field(default=default, description=description, json_schema_extra=extra)

    def check(self, function: str, value: str) -> str:
        self.get(function, value)
        return value


default_catalog = ModelCatalog()
