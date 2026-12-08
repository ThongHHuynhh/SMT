"""Dashboard layouts: widgets on a 12-column grid, and the rules that say which chart can
show which data (after the AI_CORE dashboard, adapted to stored results).

A layout belongs to one level: a station, a camera of it, a workflow, or a node of a
workflow. A widget reads stored results in its level's scope over a time window.
"""

from datetime import timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.metrics.calendar import Period
from app.metrics.compute import Measure, MetricGroup, MetricSpec
from app.platform.filters import EventFilter
from app.platform.types import EventCategory as C

COLUMNS = 12
MAX_WIDGETS = 40
MAX_HEIGHT = 8

Level = Literal["station", "camera", "workflow", "node"]
Chart = Literal["tile", "line", "bar", "donut", "passfail", "table", "nodes", "picture"]
Source = Literal["events", "inspections", "occurrences", "nodes"]
Window = Literal["1h", "8h", "24h", "today", "7d", "30d"]
NodeMeasure = Literal["runs", "failed", "skipped", "events", "mean_ms", "p95_ms"]

#: Window -> (how far back, bucket). "today" starts at local midnight (length unused).
WINDOWS: dict[str, tuple[timedelta, Period]] = {
    "1h": (timedelta(hours=1), "5min"), "8h": (timedelta(hours=8), "hour"),
    "24h": (timedelta(hours=24), "hour"), "today": (timedelta(hours=24), "hour"),
    "7d": (timedelta(days=7), "day"), "30d": (timedelta(days=30), "day")}

#: Events a person acts on; the rest (zones, checks, durations, motion) is detail.
OUTCOMES = [C.COUNTED, C.OCCURRENCE_CONFIRMED, C.INSPECTION_RESOLVED, C.RULE_TRIGGERED,
            C.ACTION_COMPLETED, C.PRODUCT_COMPLETED, C.PRODUCT_VERIFICATION_FAILED,
            C.UNEXPECTED_ACTION, C.POSSIBLE_MISSING_STEP, C.REWORK_DETECTED, C.STATE_CHANGED]
#: Signs the monitoring itself is in trouble.
PROBLEMS = [C.CAMERA_DISCONNECTED, C.COVERAGE_GAP, C.FUSION_CONFLICT, C.INSUFFICIENT_EVIDENCE,
            C.STATE_CHECK_FAILED, C.PROCESS_INTERRUPTED]

METRIC_CHARTS = {"tile", "line", "bar", "donut", "passfail"}
#: Levels a chart makes sense on (a picture needs a camera, node health a workflow).
CHART_LEVELS: dict[str, set[str]] = {
    "picture": {"camera"}, "nodes": {"station", "workflow", "node"}}


class Widget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")
    title: str = Field(default="", max_length=120)
    chart: Chart
    source: Source = "events"
    where: EventFilter = Field(default_factory=EventFilter)
    measure: Measure = "count"
    field_name: str = Field(default="seconds", max_length=64)
    group_by: MetricGroup = "none"
    rate_of: EventFilter | None = None
    node_measure: NodeMeasure = "runs"
    window: Window = "24h"
    x: int = Field(ge=0, le=COLUMNS - 1)
    y: int = Field(ge=0, le=400)
    w: int = Field(ge=1, le=COLUMNS)
    h: int = Field(ge=1, le=MAX_HEIGHT)

    @model_validator(mode="after")
    def _fits(self) -> "Widget":
        if self.x + self.w > COLUMNS:
            raise ValueError(f"widget {self.id} extends beyond the {COLUMNS} columns")
        problem = chart_problem(self)
        if problem:
            raise ValueError(f"widget {self.id}: {problem}")
        return self

    def metric(self) -> MetricSpec:
        """The metric this widget computes (metric charts on stored results)."""
        return MetricSpec(name="widget", title=self.title, where=self.where,
                          measure=self.measure, field_name=self.field_name,
                          period=WINDOWS[self.window][1],
                          group_by="result" if self.chart == "passfail" else self.group_by,
                          rate_of=self.rate_of,
                          source="events" if self.source == "nodes" else self.source)


def chart_problem(w: Widget) -> str | None:
    """Why this chart cannot show this data, or None."""
    if w.chart in ("table", "passfail") and w.source == "nodes":
        return f"{w.chart} shows stored results, not node behaviour"
    if w.chart == "donut" and w.group_by == "none":
        return "a donut needs Split by"
    if w.chart == "donut" and w.source == "nodes" and w.group_by != "node":
        return "node behaviour splits by node only"
    if w.chart in METRIC_CHARTS and w.source != "nodes":
        try:
            w.metric()
        except ValidationError as exc:
            return "; ".join(e["msg"].removeprefix("Value error, ") for e in exc.errors())
    return None


class Layout(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    widgets: list[Widget] = Field(default_factory=list, max_length=MAX_WIDGETS)

    @model_validator(mode="after")
    def _unique(self) -> "Layout":
        ids = [w.id for w in self.widgets]
        if len(set(ids)) != len(ids):
            raise ValueError("two widgets share an id")
        return self


def check_level(layout: Layout, level: Level) -> None:
    for w in layout.widgets:
        allowed = CHART_LEVELS.get(w.chart)
        if allowed is not None and level not in allowed:
            raise ValueError(f"widget {w.id}: a {w.chart} widget does not fit a {level} dashboard")


# --- default layouts -----------------------------------------------------------------------

def _w(i: int, chart: str, title: str, x: int, y: int, w: int, h: int, **kw: object) -> Widget:
    return Widget.model_validate({"id": f"w{i}", "chart": chart, "title": title,
                                  "x": x, "y": y, "w": w, "h": h, **kw})


def _outcomes(**kw: object) -> dict[str, object]:
    return {"where": {"categories": [c.value for c in OUTCOMES]}, **kw}


def _problems(**kw: object) -> dict[str, object]:
    return {"where": {"categories": [c.value for c in PROBLEMS]}, **kw}


def default_layout(level: Level) -> Layout:
    """What a level shows before anyone edits it: outcomes first, problems next to them."""
    if level == "station":
        widgets = [
            _w(1, "tile", "Results today", 0, 0, 3, 2, window="today", **_outcomes()),
            _w(2, "tile", "Confirmed actions today", 3, 0, 3, 2, source="occurrences",
               window="today", where={"categories": ["occurrence_confirmed"]}),
            _w(3, "passfail", "Inspections today", 6, 0, 3, 2, source="inspections",
               window="today", where={"categories": ["inspection_resolved"]}),
            _w(4, "tile", "Problems today", 9, 0, 3, 2, window="today", **_problems()),
            _w(5, "line", "Results per hour", 0, 2, 8, 3, **_outcomes(group_by="action")),
            _w(6, "donut", "Results by camera", 8, 2, 4, 3, **_outcomes(group_by="camera")),
            _w(7, "nodes", "Running workflow", 0, 5, 12, 3, source="nodes", window="1h"),
        ]
    elif level == "camera":
        widgets = [
            _w(1, "picture", "Picture", 0, 0, 4, 3),
            _w(2, "tile", "Results today", 4, 0, 4, 1, window="today", **_outcomes()),
            _w(3, "tile", "Problems today", 8, 0, 4, 1, window="today", **_problems()),
            _w(4, "line", "Results per hour", 4, 1, 8, 2, **_outcomes(group_by="action")),
            _w(5, "table", "Latest results", 0, 3, 12, 3, **_outcomes()),
        ]
    elif level == "workflow":
        widgets = [
            _w(1, "nodes", "Nodes", 0, 0, 12, 3, source="nodes", window="1h"),
            _w(2, "line", "Results per hour by node", 0, 3, 8, 3, **_outcomes(group_by="node")),
            _w(3, "tile", "Problems today", 8, 3, 4, 3, window="today", **_problems()),
            _w(4, "table", "Latest results", 0, 6, 12, 3, **_outcomes()),
        ]
    else:  # node
        widgets = [
            _w(1, "tile", "Runs (1 h)", 0, 0, 3, 1, source="nodes", node_measure="runs",
               window="1h"),
            _w(2, "tile", "Failed (1 h)", 3, 0, 3, 1, source="nodes", node_measure="failed",
               window="1h"),
            _w(3, "tile", "Run time p95 ms (1 h)", 6, 0, 3, 1, source="nodes",
               node_measure="p95_ms", window="1h"),
            _w(4, "tile", "Events today", 9, 0, 3, 1, window="today"),
            _w(5, "line", "Run time p95 ms", 0, 1, 6, 3, source="nodes", node_measure="p95_ms",
               window="8h"),
            _w(6, "bar", "Events per hour", 6, 1, 6, 3, group_by="action"),
            _w(7, "table", "Latest events", 0, 4, 12, 3),
        ]
    return Layout(widgets=widgets)

