"""Loaded models, cached per process by their full configuration, so several
nodes or runs share one copy (one copy on the GPU)."""

import threading
from collections.abc import Callable, Hashable
from typing import Any, TypeVar

T = TypeVar("T")

_cache: dict[Hashable, Any] = {}
_loading: dict[Hashable, threading.Lock] = {}
_lock = threading.Lock()  # guards the two dicts only, never held while a model loads


def cached(key: Hashable, factory: Callable[[], T]) -> T:
    """Load a model once per process. Two callers asking for the same model at once wait
    for one load; a model that is slow to load (or download) never holds up callers of
    other models, also ones already loaded. A failed load is retried by the next caller."""
    with _lock:
        if key in _cache:
            return _cache[key]  # type: ignore[no-any-return]
        loading = _loading.setdefault(key, threading.Lock())
    with loading:
        with _lock:
            if key in _cache:
                return _cache[key]  # type: ignore[no-any-return]
        model = factory()
        with _lock:
            _cache[key] = model
            _loading.pop(key, None)
        return model
