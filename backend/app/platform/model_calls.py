"""What a vision model was given and what it said, for people to look at (Results → Model
calls). Nodes report each call and, later, the verdict read from its answer; the runtime
keeps them in memory only (``app.runtime.call_log``). Reporting never stops a node: with no
sink (tests, background runs, teaching) or a failing one, nothing happens."""

import logging
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from app.platform.context import NodeContext

log = logging.getLogger(__name__)


class ModelCallSink(Protocol):
    def record(self, *, node_id: str, camera_id: str, frame_ts: float | None, prompt: str,
               images: Sequence[np.ndarray], answer: str, model_id: str,
               latency_s: float | None, error: str | None, truncated: bool) -> str:
        """Keeps one call; returns its id ("" when it was not kept)."""
        ...

    def verdict(self, call_id: str, *, node_id: str, verdict: str, value: Any,
                reason: str) -> None:
        """Adds what ``node_id`` read from the call's answer."""
        ...


def record_call(ctx: NodeContext, *, camera_id: str, frame_ts: float | None, prompt: str,
                images: Sequence[np.ndarray], answer: str = "", model_id: str = "",
                latency_s: float | None = None, error: str | None = None,
                truncated: bool = False) -> str:
    sink = getattr(ctx.services, "model_calls", None)
    if sink is None:
        return ""
    try:
        return sink.record(node_id=ctx.node_id, camera_id=camera_id, frame_ts=frame_ts,
                           prompt=prompt, images=images, answer=answer, model_id=model_id,
                           latency_s=latency_s, error=error, truncated=truncated)
    except Exception:  # noqa: BLE001 - looking at calls must never stop the graph
        log.exception("%s: could not keep the model call", ctx.node_id)
        return ""


def record_verdict(ctx: NodeContext, call_id: str, *, verdict: str, value: Any,
                   reason: str) -> None:
    sink = getattr(ctx.services, "model_calls", None)
    if sink is None or not call_id:
        return
    try:
        sink.verdict(call_id, node_id=ctx.node_id, verdict=verdict, value=value, reason=reason)
    except Exception:  # noqa: BLE001 - looking at calls must never stop the graph
        log.exception("%s: could not keep the verdict of call %s", ctx.node_id, call_id)
