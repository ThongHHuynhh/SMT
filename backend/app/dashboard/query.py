"""What one dashboard widget shows: stored results in its level's scope over its window.

Metric charts reuse the metrics engine (``compute``); node charts read the per-minute node
rows (``node_stats``). A workflow is every deployment revision of the same saved workflow;
a station-level node chart shows the active revision.
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.dashboard.layout import WINDOWS, Widget, Window
from app.metrics.calendar import Calendar, Period, Placer
from app.metrics.compute import compute, probe
from app.platform.deployments import DeploymentStore
from app.platform.graph import GraphSpec
from app.runtime.graph_inputs import WINDOW_NODES
from app.storage.events import EventStore
from app.storage.records import RecordStore

MAX_ROWS = 1_000_000
TABLE_ROWS = 20


class Scope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    station: str | None = Field(default=None, max_length=64)
    camera: str | None = Field(default=None, max_length=64,
                               description="Camera id in results (the workflow's, e.g. cam0).")
    workflow: str | None = Field(default=None, max_length=200)
    node: str | None = Field(default=None, max_length=64)


@dataclass(frozen=True, slots=True)
class Stores:
    events: EventStore
    records: RecordStore | None
    deployments: DeploymentStore
    calendar: Calendar


def window_range(window: Window, calendar: Calendar, now: datetime
                 ) -> tuple[datetime, datetime, Period]:
    length, period = WINDOWS[window]
    if window == "today":
        return calendar.bucket(now, "day").start, now, period
    return now - length, now, period


def workflow_revisions(deployments: DeploymentStore, workflow: str) -> list[int]:
    return sorted(int(s["revision"]) for s in deployments.history()
                  if "error" not in s and (s.get("workflow") or s.get("graph_name")) == workflow)


def widget_data(widget: Widget, scope: Scope, stores: Stores, now: datetime) -> dict[str, Any]:
    start, end, period = window_range(widget.window, stores.calendar, now)
    head = {"from": start.isoformat(), "to": end.isoformat()}
    if widget.chart == "picture":
        return head
    revisions = (workflow_revisions(stores.deployments, scope.workflow)
                 if scope.workflow else None)
    if widget.chart == "nodes" or widget.source == "nodes":
        if revisions is None:  # a station shows what runs now
            active = stores.deployments.active()
            revisions = [active.revision] if active else []
        rows = (stores.records.node_stats_between(start, end, station_id=scope.station,
                                                  revisions=revisions)
                if stores.records is not None else [])
        if scope.node:
            rows = [r for r in rows if r["node_id"] == scope.node]
        if scope.camera:  # node rows have no camera: keep the nodes that camera feeds
            fed = {rev: camera_nodes(stores.deployments.get(rev).graph, scope.camera)
                   for rev in {r["deployment_revision"] for r in rows}}
            rows = [r for r in rows if r["node_id"] in fed[r["deployment_revision"]]]
        if widget.chart == "nodes":
            return {**head, "revisions": revisions, "nodes": node_table(rows)}
        return {**head, **node_series(rows, widget, start, end, period, stores.calendar)}
    if scope.node and widget.source != "events":
        return {**head, "note": f"{widget.source} are kept per workflow, not per node",
                "rows": [], "buckets": [], "total": None, "group_totals": []}
    where = widget.where.model_copy(update={"camera_id": scope.camera}) if scope.camera \
        else widget.where
    rows, truncated = _rows(widget.source, stores, start, end, where, scope, revisions)
    if widget.chart == "table":
        return {**head, "rows": list(reversed(rows[-TABLE_ROWS:])), "truncated": truncated}
    spec = widget.metric().model_copy(update={"where": where})
    return {**head, **compute(spec, rows, start, end, stores.calendar), "truncated": truncated}


def camera_nodes(graph: GraphSpec, camera: str) -> set[str]:
    """Nodes that get frames, or results made from frames, of ``camera``: its window and
    Video / image nodes and everything downstream of them (fusion nodes included)."""
    start = [n.id for n in graph.nodes if n.type in WINDOW_NODES
             and str(n.params.get("camera_id", "cam0")) == camera]
    after: dict[str, list[str]] = defaultdict(list)
    for e in graph.edges:
        after[e.source].append(e.target)
    seen = set(start)
    todo = list(start)
    while todo:
        for nxt in after[todo.pop()]:
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return seen


def _rows(source: str, stores: Stores, start: datetime, end: datetime, where: Any,
          scope: Scope, revisions: list[int] | None) -> tuple[list[dict[str, Any]], bool]:
    if source == "events":
        return stores.events.between(start, end, where=where, station_id=scope.station,
                                     limit=MAX_ROWS, revisions=revisions, node_id=scope.node)
    if stores.records is None:
        return [], False
    between = (stores.records.inspections_between if source == "inspections"
               else stores.records.occurrences_between)
    found, truncated = between(start, end, station_id=scope.station, limit=MAX_ROWS)
    keep = set(revisions) if revisions is not None else None
    rows = [r for r in found
            if (keep is None or r.get("deployment_revision") in keep)
            and (e := probe(r)) is not None and where.matches(e)]
    return rows, truncated


def node_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per node over the rows: runs by status, mean / p95 (upper bound) / max ms, events,
    and the newest error."""
    by_node: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_node[r["node_id"]].append(r)
    out = []
    for node_id, items in sorted(by_node.items()):
        runs = sum(r["runs"] for r in items)
        errors = [r for r in items if r.get("last_error")]
        out.append({"node_id": node_id, "runs": runs,
                    "ok": sum(r["ok"] for r in items),
                    "failed": sum(r["failed"] for r in items),
                    "skipped": sum(r["skipped"] for r in items),
                    "mean_ms": round(sum(r["ms_sum"] for r in items) / runs, 2) if runs else None,
                    "p95_ms": max(r["ms_p95"] for r in items),
                    "max_ms": max(r["ms_max"] for r in items),
                    "events": sum(r["events"] for r in items),
                    "last_error": errors[-1]["last_error"] if errors else None,
                    "last_minute": items[-1]["minute"]})
    return out


def _measure(items: list[dict[str, Any]], measure: str) -> float | None:
    if measure in ("runs", "failed", "skipped", "events"):
        return float(sum(r[measure] for r in items))
    if not items:
        return None
    if measure == "mean_ms":
        runs = sum(r["runs"] for r in items)
        return round(sum(r["ms_sum"] for r in items) / runs, 2) if runs else None
    return max(r["ms_p95"] for r in items)  # p95_ms: an upper bound across minutes


def node_series(rows: list[dict[str, Any]], widget: Widget, start: datetime, end: datetime,
                period: Period, calendar: Calendar) -> dict[str, Any]:
    """Node behaviour per bucket, shaped like a metric result (buckets, total, groups)."""
    buckets = calendar.buckets(start, end, period)
    placer = Placer(buckets)
    in_bucket: list[list[dict[str, Any]]] = [[] for _ in buckets]
    for r in rows:
        i = placer.index(datetime.fromisoformat(r["minute"]))
        if i is not None:
            in_bucket[i].append(r)
    split = widget.group_by == "node"
    nodes = sorted({r["node_id"] for r in rows}) if split else []

    def groups(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{"name": n, "kind": "value",
                 "value": _measure([r for r in items if r["node_id"] == n], widget.node_measure)}
                for n in nodes]

    out = [{"start": b.start.isoformat(), "end": b.end.isoformat(), "label": b.label,
            "value": _measure(items, widget.node_measure), "groups": groups(items),
            "events": len(items)}
           for b, items in zip(buckets, in_bucket, strict=True)]
    unit = "ms" if widget.node_measure.endswith("_ms") else ""
    return {"unit": unit, "buckets": out, "total": _measure(rows, widget.node_measure),
            "group_totals": groups(rows), "events_read": len(rows)}
