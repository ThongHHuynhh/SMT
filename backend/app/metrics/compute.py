"""Metric definitions and their calculation over stored events.

A metric is an event filter, a measure, a period and an optional grouping, e.g.
"counted events with action placements, count, per hour" or "duration_measured with
action cycle, median seconds, per shift". Events are placed in periods by when they
were recorded (``recorded_at``), on the site's calendar.
"""

import math
import statistics
from collections import Counter as Tally
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field

from app.core.names import check_safe_name
from app.logic.rules import measure as number_of
from app.metrics.calendar import Bucket, Calendar, Period, Placer
from app.platform.filters import EventFilter
from app.platform.types import Event, EventCategory

Measure = Literal["count", "distinct_tracks", "sum", "mean", "p50", "p95", "max",
                  "share_of_time"]
MetricGroup = Literal["none", "zone", "subject", "track", "action", "camera", "station"]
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


def unit_of(spec: MetricSpec) -> str:
    if spec.measure in ("count", "distinct_tracks"):
        return ""
    if spec.measure == "share_of_time":
        return "%"
    return "s" if spec.field_name == "seconds" else ""


def _group(row: dict[str, Any], group_by: MetricGroup) -> str:
    key = {"zone": "zone_id", "subject": "subject", "track": "track_id",
           "action": "observed_action", "camera": "camera_id", "station": "station_id"}
    value = row.get(key[group_by]) if group_by != "none" else ""
    return str(value) if value else ""


def _number(row: dict[str, Any], field_name: str) -> float | None:
    try:
        category = EventCategory(row["category"])
    except ValueError:  # a category from a newer release: it has no number for this one
        return None
    probe = Event(category, float(row["ts"]), str(row["camera_id"]),
                  score=row.get("score"), evidence=row.get("evidence") or {})
    return number_of(probe, field_name)


def _value(spec: MetricSpec, rows: list[dict[str, Any]], seconds: float) -> float | None:
    if spec.measure == "count":
        return float(len(rows))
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
    return {"spec": spec.model_dump(mode="json"), "unit": unit_of(spec), "buckets": out,
            "total": _round(_value(spec, rows, t1 - t0)), "events_read": len(rows)}
