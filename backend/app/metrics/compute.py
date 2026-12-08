"""Metric definitions and their calculation over stored events.

A metric is an event filter, a measure, a period and an optional grouping, e.g.
"counted events with action placements, count, per hour" or "duration_measured with
action cycle, median seconds, per shift". Events are placed in periods by when they
were recorded (``recorded_at``), on the site's calendar.
"""

import math
import statistics
import time
from collections import Counter as Tally
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field, model_validator

from app.core.names import check_safe_name
from app.logic.rules import measure as number_of
from app.metrics.calendar import Bucket, Calendar, Period, Placer
from app.platform.filters import EventFilter
from app.platform.types import Event, EventCategory, VerificationStatus

Measure = Literal["count", "distinct_tracks", "sum", "mean", "p50", "p95", "max",
                  "share_of_time", "rate", "state_time"]
MetricGroup = Literal["none", "zone", "subject", "track", "action", "camera", "station",
                      "node", "result"]
NUMBER_MEASURES = {"sum", "mean", "p50", "p95", "max", "share_of_time"}
MAX_GROUPS = 8  # more groups fold into "other"


class MetricSpec(BaseModel):
    name: Annotated[str, AfterValidator(check_safe_name)] = Field(description="File name.")
    title: str = Field(default="", max_length=120, description="Shown on the page.")
    where: EventFilter = Field(default=EventFilter(), description="Events to use.",
                               json_schema_extra={"x-widget": "event_filter"})
    measure: Measure = Field(default="count", description="What to calculate per period.")
    field_name: str = Field(default="seconds", max_length=64,
                            description="For sum, mean, p50, p95, max and share_of_time: "
                                        "score, or a number in the event's evidence.")
    period: Period = Field(default="hour", description="Hour, shift or day.")
    group_by: MetricGroup = Field(default="none", description="Also split by this.")
    rate_of: EventFilter | None = Field(default=None, description=(
        "For rate: the share (%) of the events above that also match this, e.g. inspections "
        "with result deviation = failure rate."),
        json_schema_extra={"x-widget": "event_filter"})
    source: Literal["events", "inspections", "occurrences"] = Field(
        default="events", description=(
            "events: stored events. inspections: resolved inspections with their current "
            "(corrected) result, placed by when they were resolved. occurrences: decided "
            "actions with their current (corrected) status."))

    @model_validator(mode="after")
    def _rate_needs_filter(self) -> "MetricSpec":
        if self.measure == "rate" and self.rate_of is None:
            raise ValueError("measure rate needs rate_of")
        return self


def unit_of(spec: MetricSpec) -> str:
    if spec.measure in ("count", "distinct_tracks"):
        return ""
    if spec.measure in ("share_of_time", "rate"):
        return "%"
    if spec.measure == "state_time":
        return "s"
    return "s" if spec.field_name == "seconds" else ""


def _group(row: dict[str, Any], group_by: MetricGroup) -> str:
    key = {"zone": "zone_id", "subject": "subject", "track": "track_id",
           "action": "observed_action", "camera": "camera_id", "station": "station_id",
           "node": "node_id", "result": "verification"}
    value = row.get(key[group_by]) if group_by != "none" else ""
    return str(value) if value else ""


def probe(row: dict[str, Any]) -> Event | None:
    """A stored row as an event, for filters and numbers; None for a kind this release does
    not know (from a newer one)."""
    try:
        category = EventCategory(row["category"])
        verification = VerificationStatus(row.get("verification") or "not_applicable")
    except ValueError:
        return None
    try:
        return Event(category, float(row["ts"]), str(row["camera_id"]),
                     event_id=str(row.get("event_id") or "x"), verification=verification,
                     score=row.get("score"), evidence=row.get("evidence") or {},
                     cycle_id=row.get("cycle_id"), observed_action=row.get("observed_action"),
                     subject=row.get("subject"), track_id=row.get("track_id"),
                     zone_id=row.get("zone_id"))
    except ValueError:
        return None


def _number(row: dict[str, Any], field_name: str) -> float | None:
    event = probe(row)
    return None if event is None else number_of(event, field_name)


STATE_STARTS = {"state_established", "state_changed"}
STATE_KINDS = STATE_STARTS | {"state_unknown"}


def state_intervals(rows: list[dict[str, Any]], value: str, end_ts: float
                    ) -> list[tuple[float, float, dict[str, Any]]]:
    """Confirmed periods of ``value`` (as text: true, false, a choice) per monitor, entity
    and predicate, from state events: each starts at a state event with that value and ends
    at the key's next state event (an unknown state ends at its last support). Unknown time
    is never counted."""
    out: list[tuple[float, float, dict[str, Any]]] = []
    open_: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
    for row in sorted((r for r in rows if r.get("category") in STATE_KINDS),
                      key=lambda r: float(r["ts"])):
        ev = row.get("evidence") or {}
        key = (ev.get("monitor_id"), row.get("track_id"), row.get("subject"))
        ts = float(row["ts"])
        if key in open_:
            start, first = open_.pop(key)
            end = ts
            if row["category"] == "state_unknown" and \
                    isinstance(ev.get("last_supported_ts"), int | float):
                end = min(ts, float(ev["last_supported_ts"]))
            if end > start:
                out.append((start, end, first))
        if row["category"] in STATE_STARTS and _text(ev.get("to")).lower() == value.lower():
            open_[key] = (ts, row)
    for start, first in open_.values():
        if end_ts > start:
            out.append((start, end_ts, first))
    return out


def _text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    return "" if value is None else str(value)


def _value(spec: MetricSpec, rows: list[dict[str, Any]], seconds: float) -> float | None:
    if spec.measure == "count":
        return float(len(rows))
    if spec.measure == "rate":
        assert spec.rate_of is not None
        events = [e for r in rows if (e := probe(r)) is not None]
        if not events:
            return None
        return 100 * sum(1 for e in events if spec.rate_of.matches(e)) / len(events)
    if spec.measure == "distinct_tracks":
        return float(len({r["track_id"] for r in rows if r.get("track_id")}))
    numbers = [n for r in rows if (n := _number(r, spec.field_name)) is not None]
    if spec.measure == "sum":
        return float(sum(numbers))
    if spec.measure == "share_of_time":
        return 100 * sum(numbers) / seconds if seconds > 0 else None
    if not numbers:
        return None
    if spec.measure == "mean":
        return statistics.fmean(numbers)
    if spec.measure == "max":
        return max(numbers)
    numbers.sort()
    q = 0.5 if spec.measure == "p50" else 0.95
    return numbers[min(len(numbers) - 1, max(0, math.ceil(q * len(numbers)) - 1))]  # nearest rank


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def compute(spec: MetricSpec, rows: list[dict[str, Any]], start: datetime, end: datetime,
            calendar: Calendar) -> dict[str, Any]:
    """Values per period in [start, end), with per-group values and the total.

    ``rows`` are stored events (``EventStore`` dicts) recorded in [start, end) that match
    ``spec.where``. Periods are clipped to [start, end) for share_of_time. Groups are a
    list of ``{name, kind, value}``: kind "value" for a real name, "none" for events
    without one, "other" for the folded tail, so no real name can collide with them.
    """
    buckets: list[Bucket] = calendar.buckets(start, end, spec.period)
    placer = Placer(buckets)
    by_bucket: list[list[dict[str, Any]]] = [[] for _ in buckets]
    for row in rows:
        i = placer.index(datetime.fromisoformat(row["recorded_at"]))
        if i is not None:
            by_bucket[i].append(row)

    grouping = spec.group_by != "none"
    sizes = Tally(_group(r, spec.group_by) for r in rows) if grouping else Tally()
    named = [g for g in sizes if g]
    if len(sizes) > MAX_GROUPS:  # keep the largest, fold the rest (one pass, then a sort)
        keep = {g for g, _ in sizes.most_common(MAX_GROUPS - 1)}
    else:
        keep = set(sizes)
    order = {g: i for i, g in enumerate(sorted(named))}

    def key_of(row: dict[str, Any]) -> tuple[str, str]:
        g = _group(row, spec.group_by)
        if g not in keep:
            return ("other", "")
        return ("value", g) if g else ("none", "")

    def sort_key(k: tuple[str, str]) -> tuple[int, int]:
        kind, name = k
        return ({"value": 0, "none": 1, "other": 2}[kind], order.get(name, 0))

    t0, t1 = start.timestamp(), end.timestamp()
    if spec.measure == "state_time":
        return _state_time(spec, rows, buckets, t0, t1, grouping, key_of, sort_key)
    out = []
    for b, in_bucket in zip(buckets, by_bucket, strict=True):
        seconds = min(b.end.timestamp(), t1) - max(b.start.timestamp(), t0)
        groups: list[dict[str, Any]] = []
        if grouping:
            split: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for row in in_bucket:
                split.setdefault(key_of(row), []).append(row)
            groups = [{"name": name, "kind": kind,
                       "value": _round(_value(spec, split[(kind, name)], seconds))}
                      for kind, name in sorted(split, key=sort_key)]
        out.append({"start": b.start.isoformat(), "end": b.end.isoformat(), "label": b.label,
                    "value": _round(_value(spec, in_bucket, seconds)), "groups": groups,
                    "events": len(in_bucket)})
    totals: list[dict[str, Any]] = []
    if grouping:  # each group over the whole range (donut, bar by group)
        whole: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in rows:
            whole.setdefault(key_of(row), []).append(row)
        totals = [{"name": name, "kind": kind, "value": _round(_value(spec, whole[(kind, name)],
                                                                      t1 - t0))}
                  for kind, name in sorted(whole, key=sort_key)]
    return {"spec": spec.model_dump(mode="json"), "unit": unit_of(spec), "buckets": out,
            "total": _round(_value(spec, rows, t1 - t0)), "group_totals": totals,
            "events_read": len(rows)}


def _state_time(spec: MetricSpec, rows: list[dict[str, Any]], buckets: list[Bucket], t0: float,
                t1: float, grouping: bool, key_of: Any, sort_key: Any) -> dict[str, Any]:
    """Seconds a state was confirmed per period, from state event times (live: wall clock).
    ``field_name`` is the state value; periods before the first state event in the range
    count nothing."""
    intervals = state_intervals(rows, spec.field_name, min(t1, time.time()))

    def overlap(items: list[tuple[float, float, dict[str, Any]]], a: float, b: float) -> float:
        return sum(max(0.0, min(e, b) - max(s, a)) for s, e, _ in items)

    out = []
    for b in buckets:
        a, z = max(b.start.timestamp(), t0), min(b.end.timestamp(), t1)
        groups: list[dict[str, Any]] = []
        if grouping:
            split: dict[tuple[str, str], list[tuple[float, float, dict[str, Any]]]] = {}
            for item in intervals:
                split.setdefault(key_of(item[2]), []).append(item)
            groups = [{"name": name, "kind": kind,
                       "value": _round(overlap(split[(kind, name)], a, z))}
                      for kind, name in sorted(split, key=sort_key)]
        out.append({"start": b.start.isoformat(), "end": b.end.isoformat(), "label": b.label,
                    "value": _round(overlap(intervals, a, z)), "groups": groups,
                    "events": sum(1 for s, e, _ in intervals if s < z and e > a)})
    return {"spec": spec.model_dump(mode="json"), "unit": unit_of(spec), "buckets": out,
            "total": _round(overlap(intervals, t0, t1)), "events_read": len(rows)}
