"""Recent vision-model calls in memory: the pictures and prompt sent, the answer, and the
verdicts read from it (Results → Model calls).

Nothing is written to disk or a database: the newest calls are kept up to a count and a byte
budget, the oldest dropped first, and all are gone when the server stops. Pictures are kept as
small JPEGs. One log serves the whole server; each run gets a ``ModelCallScope`` that stamps
its calls with where they came from (``live`` or ``editor``) and the run id.
"""

import itertools
import math
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.runtime.peek import jpeg

MAX_CALLS = 500
MAX_BYTES = 64 * 1024 * 1024  # pictures and text of every kept call together
PICTURE_SIDE = 512
MAX_PICTURES = 8  # per call; more are thinned evenly, first and last kept
MAX_TEXT = 4000
MAX_VERDICTS = 8  # per call (an answer can feed several readers; actions give several)
SOURCES = ("live", "editor")


@dataclass(slots=True)
class _Call:
    seq: int
    call_id: str
    at: float  # wall clock, seconds
    source: str
    run_id: str
    station_id: str
    node_id: str
    camera_id: str
    frame_ts: float | None
    model_id: str
    prompt: str
    answer: str
    latency_s: float | None
    error: str | None
    truncated: bool
    sent: int  # pictures sent to the model
    pictures: list[bytes]
    verdicts: list[dict[str, Any]] = field(default_factory=list)
    size: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "call_id": self.call_id, "at": self.at, "source": self.source,
                "run_id": self.run_id, "station_id": self.station_id, "node_id": self.node_id,
                "camera_id": self.camera_id, "frame_ts": self.frame_ts,
                "model_id": self.model_id, "prompt": self.prompt, "answer": self.answer,
                "latency_s": self.latency_s, "error": self.error, "truncated": self.truncated,
                "sent": self.sent, "pictures": len(self.pictures),
                "verdicts": [dict(v) for v in self.verdicts]}


def _text(value: str | None) -> str:
    value = value or ""
    return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + "…"


def _plain(value: Any) -> Any:
    """A JSON-safe copy of a read value: numbers, text, yes/no, or short text for the rest."""
    if value is None or isinstance(value, bool | int | str):
        return value if not isinstance(value, str) else value[:200]
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else str(value)
    if isinstance(value, np.generic):
        return _plain(value.item())
    text = repr(value)
    return text if len(text) <= 200 else text[:200] + "…"


def thin(count: int, keep: int) -> list[int]:
    """Indexes of ``keep`` of ``count`` items spread evenly, first and last included."""
    if count <= keep:
        return list(range(count))
    if keep <= 1:
        return [0]
    return sorted({round(i * (count - 1) / (keep - 1)) for i in range(keep)})


class ModelCallLog:
    def __init__(self, *, max_calls: int = MAX_CALLS, max_bytes: int = MAX_BYTES,
                 picture_side: int = PICTURE_SIDE, max_pictures: int = MAX_PICTURES,
                 clock: Callable[[], float] = time.time) -> None:
        self.max_calls, self.max_bytes = max_calls, max_bytes
        self.picture_side, self.max_pictures = picture_side, max_pictures
        self._clock = clock
        self._lock = threading.Lock()
        self._calls: OrderedDict[str, _Call] = OrderedDict()  # oldest first
        self._bytes = 0
        self._seq = itertools.count(1)
        self._last_seq = 0
        self._dropped = 0

    def scope(self, source: str, run_id: str, station_id: str) -> "ModelCallScope":
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        return ModelCallScope(self, source, run_id, station_id)

    # --- writing ----------------------------------------------------------------------------

    def add(self, *, source: str, run_id: str, station_id: str, node_id: str, camera_id: str,
            frame_ts: float | None, prompt: str, images: Sequence[np.ndarray], answer: str,
            model_id: str, latency_s: float | None, error: str | None,
            truncated: bool) -> str:
        # Encode outside the lock: it is the slow part and touches no shared state.
        pictures = []
        for i in thin(len(images), self.max_pictures):
            image = images[i]
            if isinstance(image, np.ndarray) and image.ndim == 3 and image.dtype == np.uint8:
                data = jpeg(image, self.picture_side)
                if data is not None:
                    pictures.append(data)
        call = _Call(seq=0, call_id=uuid.uuid4().hex[:12], at=self._clock(), source=source,
                     run_id=run_id, station_id=station_id, node_id=node_id,
                     camera_id=camera_id, frame_ts=frame_ts, model_id=model_id[:128],
                     prompt=_text(prompt), answer=_text(answer),
                     latency_s=None if latency_s is None else round(latency_s, 4),
                     error=None if error is None else _text(error), truncated=truncated,
                     sent=len(images), pictures=pictures)
        call.size = sum(map(len, pictures)) + len(call.prompt) + len(call.answer) + 512
        with self._lock:
            call.seq = self._last_seq = next(self._seq)
            self._calls[call.call_id] = call
            self._bytes += call.size
            while self._calls and (len(self._calls) > self.max_calls
                                   or self._bytes > self.max_bytes):
                _, old = self._calls.popitem(last=False)
                self._bytes -= old.size
                self._dropped += 1
        return call.call_id

    def add_verdict(self, call_id: str, *, node_id: str, verdict: str, value: Any,
                    reason: str) -> bool:
        """False when the call is no longer kept (dropped as too old) or has enough."""
        entry = {"node_id": node_id, "verdict": verdict, "value": _plain(value),
                 "reason": _text(reason)[:500]}
        with self._lock:
            call = self._calls.get(call_id)
            if call is None or len(call.verdicts) >= MAX_VERDICTS:
                return False
            call.verdicts.append(entry)
            return True

    def clear(self) -> int:
        with self._lock:
            count = len(self._calls)
            self._calls.clear()
            self._bytes = 0
            return count

    # --- reading ----------------------------------------------------------------------------

    def calls(self, *, source: str | None = None, node_id: str | None = None,
              camera_id: str | None = None, run_id: str | None = None,
              limit: int = 100) -> list[dict[str, Any]]:
        """Newest first."""
        out = []
        with self._lock:
            for call in reversed(self._calls.values()):
                if ((source and call.source != source) or (node_id and call.node_id != node_id)
                        or (camera_id and call.camera_id != camera_id)
                        or (run_id and call.run_id != run_id)):
                    continue
                out.append(call.to_dict())
                if len(out) >= limit:
                    break
        return out

    def get(self, call_id: str) -> dict[str, Any] | None:
        with self._lock:
            call = self._calls.get(call_id)
            return None if call is None else call.to_dict()

    def picture(self, call_id: str, index: int) -> bytes | None:
        with self._lock:
            call = self._calls.get(call_id)
            if call is None or not 0 <= index < len(call.pictures):
                return None
            return call.pictures[index]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"kept": len(self._calls), "bytes": self._bytes, "last_seq": self._last_seq,
                    "dropped": self._dropped, "max_calls": self.max_calls,
                    "max_bytes": self.max_bytes}


@dataclass(frozen=True, slots=True)
class ModelCallScope:
    """One run's view of the log (``app.platform.model_calls.ModelCallSink``)."""

    log: ModelCallLog
    source: str
    run_id: str
    station_id: str

    def record(self, *, node_id: str, camera_id: str, frame_ts: float | None, prompt: str,
               images: Sequence[np.ndarray], answer: str, model_id: str,
               latency_s: float | None, error: str | None, truncated: bool) -> str:
        return self.log.add(source=self.source, run_id=self.run_id, station_id=self.station_id,
                            node_id=node_id, camera_id=camera_id, frame_ts=frame_ts,
                            prompt=prompt, images=images, answer=answer, model_id=model_id,
                            latency_s=latency_s, error=error, truncated=truncated)

    def verdict(self, call_id: str, *, node_id: str, verdict: str, value: Any,
                reason: str) -> None:
        self.log.add_verdict(call_id, node_id=node_id, verdict=verdict, value=value,
                             reason=reason)
