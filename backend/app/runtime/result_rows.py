"""What a node concluded, as plain rows for Live → Workflow: a label, a verdict, the value
read, why, and the model calls behind it. Only results are rows (events, observations,
actions, answers, counts); pictures, clips and signals are not."""

import math
from collections.abc import Mapping
from typing import Any

from app.platform.observations import (
    Batch,
    Observation,
    OccurrenceUpdate,
    Prediction,
    RawResult,
    value_text,
)
from app.platform.types import Answer, Count, Event, VerificationStatus

MAX_ROWS = 50  # per node per tick
VALUE_KEYS = ("read_as", "value", "number", "state", "count", "answer")


def _short(value: Any, limit: int = 200) -> Any:
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else str(value)
    text = value if isinstance(value, str) else str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _row(kind: str, label: str, verdict: str, value: Any, reason: str, ts: float | None,
         camera: str, call_ids: tuple[str, ...] | list[str] = (), who: str = "",
         **ids: str) -> dict[str, Any]:
    return {"kind": kind, "label": label[:120], "verdict": verdict, "value": _short(value),
            "reason": _short(reason or "", 300), "ts": None if ts is None else round(ts, 3),
            "camera": camera, "who": who, "call_ids": [c for c in call_ids if c],
            **{k: v for k, v in ids.items() if v}}


def _event(e: Event) -> dict[str, Any]:
    ev: Mapping[str, Any] = e.evidence or {}
    value = next((ev[k] for k in VALUE_KEYS if ev.get(k) is not None), None)
    label = e.category.value + (f" · {e.observed_action}" if e.observed_action else "")
    who = " · ".join(str(p) for p in (e.subject, e.track_id and f"#{e.track_id}", e.zone_id) if p)
    # Checks say verified / deviation / unknown; decisions without one (an action confirmed
    # or uncertain) carry their status in the evidence.
    verdict = e.verification.value
    if e.verification is VerificationStatus.NOT_APPLICABLE:
        verdict = str(ev["status"]) if isinstance(ev.get("status"), str) else ""
    return _row("event", label, verdict, value,
                str(ev.get("reason") or ev.get("error") or ""), e.ts, e.camera_id, e.call_ids,
                who, event_id=e.event_id, occurrence_id=str(ev.get("occurrence_id") or ""))


def _item(item: Any) -> dict[str, Any] | None:
    if isinstance(item, Event):
        return _event(item)
    if isinstance(item, Observation):
        plain = item.value is None or isinstance(item.value, bool | int | float | str)
        value = item.value if plain else value_text(item.value)
        return _row("observation", item.predicate, item.validity.value, value, item.reason,
                    item.t_end, item.camera_id, (item.call_id,), item.entity_id,
                    observation_id=item.observation_id)
    if isinstance(item, OccurrenceUpdate):
        return _row("action", item.action, item.status.value,
                    f"{item.completed_windows} confirmation(s)", item.reason,
                    item.completed_ts if item.completed_ts is not None else item.last_ts,
                    ", ".join(item.cameras), (), item.entity_id,
                    occurrence_id=item.occurrence_id,
                    observations=",".join(item.observation_ids))
    if isinstance(item, Prediction):
        verdict = "failed" if item.error else "cut off" if item.truncated else "answered"
        return _row("answer", item.predicate, verdict, item.raw_text, item.error or "",
                    item.evidence.t_end, item.evidence.camera_id, (item.call_id,))
    if isinstance(item, RawResult):
        return _row("answer", "raw prompt", item.validity.value,
                    item.parsed if item.parsed is not None else item.raw_text, item.reason,
                    item.evidence.t_end, item.evidence.camera_id, (item.call_id,))
    if isinstance(item, Answer):
        return _row("answer", item.question, "failed" if item.error else "answered", item.text,
                    item.error or "", item.frame_ts, item.trigger.camera_id, (item.call_id,))
    if isinstance(item, Count):
        return _row("count", "count", "", item.value, "", item.ts, "")
    return None


def one_per_decision(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop the event a node emits next to an action it decided (finalize gives both for one
    occurrence), so each decision is one row."""
    decided = {r["occurrence_id"] for r in rows if r["kind"] == "action" and "occurrence_id" in r}
    return [r for r in rows if r["kind"] != "event" or r.get("occurrence_id") not in decided]


def rows_of(value: Any) -> list[dict[str, Any]]:
    """Rows for one output value: a single result, a list of them or a batch."""
    items = value.items if isinstance(value, Batch) else value \
        if isinstance(value, list | tuple) else (value,)
    out = []
    for item in items:
        row = _item(item)
        if row is not None:
            out.append(row)
            if len(out) >= MAX_ROWS:
                break
    return out
