"""Loaded models, cached per process by their full configuration, so several
nodes or runs share one copy (one copy on the GPU)."""

import threading
from collections.abc import Callable, Hashable
from typing import Any, TypeVar

T = TypeVar("T")

_cache: dict[Hashable, Any] = {}
_lock = threading.Lock()


def cached(key: Hashable, factory: Callable[[], T]) -> T:
    """Load a model once per process. Loading happens under the lock on purpose:
    two nodes asking for the same model at once must not load it twice."""
    with _lock:
        model = _cache.get(key)
        if model is None:
            model = factory()
            _cache[key] = model
        return model  # type: ignore[no-any-return]
