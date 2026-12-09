"""Who goes first at a shared in-process model: Live before the editor's test run.

The engine runs every node of a preview run (the editor) as ``background`` work. A model
guarded by ``PriorityLock`` then lets a waiting Live call in before any waiting editor call,
so testing a workflow never slows the line down by more than the one call already running
(a running call is never interrupted). Calls of the same kind go in no particular order.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_background: ContextVar[bool] = ContextVar("vi_background_work", default=False)


@contextmanager
def background_work(on: bool = True) -> Iterator[None]:
    """Mark the calls made inside as background work (they wait for foreground ones)."""
    token = _background.set(on)
    try:
        yield
    finally:
        _background.reset(token)


def is_background() -> bool:
    return _background.get()


class PriorityLock:
    """A lock where waiting foreground callers go before waiting background callers."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._held = False
        self._foreground_waiting = 0

    @contextmanager
    def hold(self) -> Iterator[None]:
        background = is_background()
        with self._cond:
            if not background:
                self._foreground_waiting += 1
            try:
                while self._held or (background and self._foreground_waiting):
                    self._cond.wait()
            finally:
                if not background:
                    self._foreground_waiting -= 1
            self._held = True
        try:
            yield
        finally:
            with self._cond:
                self._held = False
                self._cond.notify_all()
