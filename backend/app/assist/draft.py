"""Draft a graph from a written goal: ask the LLM, compile its graph, send the problems
back, up to ``max_rounds`` replies. The result is a draft for a person to review; nothing
is saved to the graph library or deployed here. Every draft (prompt, replies, result) is
kept in ``drafts/<id>.json`` for audit, and the graph carries the draft id in ``ui``.
"""

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.assist.prompt import goal_message, repair_message
from app.assist.providers import Message, Provider, ProviderError
from app.core.files import replace_atomic
from app.core.names import is_safe_name
from app.metrics.compute import MetricSpec
from app.platform.graph import GraphError, GraphSpec, Severity, compile_graph, parse_graph
from app.platform.registry import Registry, SideEffect

MAX_GOAL_CHARS = 4000
MAX_REPLY_CHARS = 1_000_000
MAX_METRICS = 20
STORE_NODE = "result.event_store"
COLUMN_X, ROW_Y = 240, 160


class DraftParseError(ValueError):
    pass


@dataclass
class Draft:
    id: str
    ok: bool
    goal: str
    provider: str
    model: str
    rounds: int
    summary: str = ""
    graph: dict[str, Any] | None = None
    metrics: list[dict[str, Any]] = field(default_factory=list)
    todo: list[str] = field(default_factory=list)
    review: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str = ""  # the provider failed in a later round; earlier work is kept
    elapsed_s: float = 0.0
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_json(text: str) -> dict[str, Any]:
    """The first JSON object in ``text`` that has a "graph" key (code fences and
    surrounding prose are ignored)."""
    if len(text) > MAX_REPLY_CHARS:
        raise DraftParseError(f"the reply is longer than {MAX_REPLY_CHARS} characters")
    decoder = json.JSONDecoder()
    start = text.find("{")
    first_object: dict[str, Any] | None = None
    while start != -1:
        try:
            value, _ = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            value = None
        if isinstance(value, dict):
            if "graph" in value:
                return value
            first_object = first_object or value
        start = text.find("{", start + 1)
    if first_object is not None:
        raise DraftParseError('the JSON object has no "graph"')
    raise DraftParseError("no JSON object found in the reply")


@dataclass
class Checked:
    graph: GraphSpec | None
    metrics: list[MetricSpec]
    problems: list[str]
    warnings: list[str]


def check_reply(reply: dict[str, Any], registry: Registry) -> Checked:
    problems: list[str] = []
    warnings: list[str] = []
    graph: GraphSpec | None = None
    try:
        graph = parse_graph(reply.get("graph"))
        compiled = compile_graph(graph, registry)
        warnings += [_issue(i.node_id, i.message) for i in compiled.warnings]
    except GraphError as exc:
        problems += [_issue(i.node_id, i.message) for i in exc.issues
                     if i.severity is Severity.ERROR]
        warnings += [_issue(i.node_id, i.message) for i in exc.issues
                     if i.severity is Severity.WARNING]
    if graph is not None and registry.get(STORE_NODE) is not None \
            and not any(n.type == STORE_NODE for n in graph.nodes):
        problems.append(f"no {STORE_NODE} node: events would not be stored")

    metrics: list[MetricSpec] = []
    raw_metrics = reply.get("metrics") or []
    if not isinstance(raw_metrics, list):
        problems.append('"metrics" must be a list')
        raw_metrics = []
    if len(raw_metrics) > MAX_METRICS:
        problems.append(f"at most {MAX_METRICS} metrics")
        raw_metrics = raw_metrics[:MAX_METRICS]
    names: set[str] = set()
    for index, raw in enumerate(raw_metrics, start=1):
        try:
            metric = MetricSpec.model_validate(raw)
        except ValidationError as exc:
            err = exc.errors()[0]
            where = ".".join(str(p) for p in err.get("loc", ()))
            problems.append(f"metric {index}: {where}: {err.get('msg')}" if where
                            else f"metric {index}: {err.get('msg')}")
            continue
        if not is_safe_name(metric.name):
            problems.append(f"metric {index}: name {metric.name!r} must be 1-64 letters, "
                            f"digits, - or _")
        elif metric.name in names:
            problems.append(f"metric {index}: name {metric.name!r} is used twice")
        names.add(metric.name)
        metrics.append(metric)
    return Checked(graph, metrics, problems, warnings)


class Drafter:
    def __init__(self, registry: Registry, system: str, drafts_dir: Path,
                 max_rounds: int = 3) -> None:
        self.registry = registry
        self.system = system
        self.drafts_dir = drafts_dir
        self.max_rounds = max_rounds

    def draft(self, goal: str, provider: Provider) -> Draft:
        goal = goal.strip()
        if not goal:
            raise ValueError("write a goal first")
        if len(goal) > MAX_GOAL_CHARS:
            raise ValueError(f"the goal is longer than {MAX_GOAL_CHARS} characters")
        started = time.monotonic()
        draft_id = uuid.uuid4().hex[:12]
        messages = [Message("user", goal_message(goal))]
        replies: list[dict[str, Any]] = []
        model = ""
        checked: Checked | None = None
        reply: dict[str, Any] = {}
        error = ""
        for _ in range(self.max_rounds):
            try:
                completion = provider.complete(self.system, messages)
            except ProviderError as exc:
                if not replies:
                    raise  # nothing to show yet: the caller reports the provider error
                error = str(exc)
                break
            model = completion.model
            replies.append({"text": completion.text, "model": completion.model,
                            "elapsed_s": round(completion.elapsed_s, 2)})
            try:
                reply = extract_json(completion.text)
            except DraftParseError as exc:
                checked = Checked(None, [], [f"reply is not usable: {exc}"], [])
            else:
                checked = check_reply(reply, self.registry)
            if not checked.problems:
                break
            messages += [Message("assistant", completion.text),
                         Message("user", repair_message(checked.problems))]
        assert checked is not None

        result = Draft(
            id=draft_id, ok=not checked.problems and not error, goal=goal, provider=provider.name,
            model=model, rounds=len(replies), summary=_text(reply.get("summary")),
            problems=checked.problems, warnings=checked.warnings, error=error,
            metrics=[m.model_dump(mode="json") for m in checked.metrics],
            elapsed_s=round(time.monotonic() - started, 2),
            created_at=datetime.now(UTC).isoformat())
        if checked.graph is not None:
            notes = reply.get("notes") if isinstance(reply.get("notes"), dict) else {}
            result.graph = self._finish(checked.graph, notes or {}, result)
            result.todo = _todo(reply.get("todo"), checked.graph)
            result.review = self._review(checked.graph)
        else:
            result.todo = _todo(reply.get("todo"), None)
        self._save(result, messages, replies)
        return result

    def _finish(self, graph: GraphSpec, notes: dict[str, Any], draft: Draft) -> dict[str, Any]:
        """Editor-ready graph: each node's reason in ``ui.assist_note``, a left-to-right
        layout where positions are missing, and the draft id in ``ui.assist``."""
        columns = _columns(graph)
        rows: dict[int, int] = {}
        nodes = []
        for node in graph.nodes:
            data = node.model_dump(mode="json", exclude_none=True)
            note = _text(notes.get(node.id))
            if note:
                data["ui"] = {**data.get("ui", {}), "assist_note": note}
            if node.position is None:
                column = columns.get(node.id, 0)
                row = rows.get(column, 0)
                rows[column] = row + 1
                data["position"] = {"x": column * COLUMN_X, "y": row * ROW_Y}
            nodes.append(data)
        out = graph.model_dump(mode="json", exclude_none=True)
        out["nodes"] = nodes
        out["ui"] = {**out.get("ui", {}), "assist": {
            "draft_id": draft.id, "goal": draft.goal, "provider": draft.provider,
            "model": draft.model}}
        return out

    def _review(self, graph: GraphSpec) -> list[str]:
        flagged = []
        for node in graph.nodes:
            spec = self.registry.get(node.type)
            if spec is not None and spec.side_effect is SideEffect.EXTERNAL:
                flagged.append(f"{node.id} ({node.type}) writes outside the run when deployed")
        return flagged

    def _save(self, draft: Draft, messages: list[Message], replies: list[dict[str, Any]]
              ) -> None:
        record = {
            "draft": draft.to_dict(),
            "system_prompt_sha256": hashlib.sha256(self.system.encode()).hexdigest(),
            "messages": [asdict(m) for m in messages],
            "replies": replies,
        }
        replace_atomic(self.drafts_dir / f"{draft.id}.json", json.dumps(record, indent=2))

    def load(self, draft_id: str) -> dict[str, Any]:
        if not is_safe_name(draft_id):
            raise FileNotFoundError(draft_id)
        record: dict[str, Any] = json.loads(
            (self.drafts_dir / f"{draft_id}.json").read_text(encoding="utf-8"))
        return record


def _columns(graph: GraphSpec) -> dict[str, int]:
    """Longest path from a source, so every wire points right."""
    upstream: dict[str, set[str]] = {n.id: set() for n in graph.nodes}
    for edge in graph.edges:
        if edge.target in upstream and edge.source in upstream:
            upstream[edge.target].add(edge.source)
    depth: dict[str, int] = {}
    for _ in range(len(upstream) + 1):
        changed = False
        for node_id, sources in upstream.items():
            value = 1 + max((depth.get(s, 0) for s in sources), default=-1)
            if depth.get(node_id) != value:
                depth[node_id], changed = value, True
        if not changed:
            break
    return depth


def _todo(raw: Any, graph: GraphSpec | None) -> list[str]:
    items = [_text(item) for item in raw if _text(item)] if isinstance(raw, list) else []
    if graph is not None:
        for node in graph.nodes:
            if node.type == "logic.zones":
                zones = node.params.get("zones")
                for zone in zones if isinstance(zones, list) else []:
                    if isinstance(zone, dict) and zone.get("id"):
                        items.append(f"Draw zone '{zone['id']}' (node {node.id}) on a camera "
                                     f"frame")
    return list(dict.fromkeys(items))[:30]


def _text(value: Any, limit: int = 500) -> str:
    return value.strip()[:limit] if isinstance(value, str) else ""


def _issue(node_id: str | None, message: str) -> str:
    return f"node {node_id!r}: {message}" if node_id else message
