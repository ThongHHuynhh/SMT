"""Monitor packs: a ready group of nodes and alert rules added to a graph in one step.

A pack (``configs/packs/<id>.json``) lists nodes, the wires between them and the Event
manager rules it needs. Adding it to a graph under a name:

- ``{name}`` in any text of its nodes and rules becomes the name, so two packs of one kind
  keep their zones, actions and rules apart;
- a node marked ``share`` reuses the graph's first node of the same type instead of adding
  a second one (one camera window, one pose model, one detector); list params named in
  ``share`` are merged into it (e.g. the detector's object names). ``share_when`` reuses only
  a node whose params hold one of the listed values (e.g. a real-time detector model; a
  param left at its default does not match), else the pack adds its own; ``share_min``
  raises numeric params of a reused node to at least the given value (e.g. its fps);
- the other nodes get ids ``<name>-<id>``, ``ui.group = <name>`` (the editor colours
  the group) and ``ui.pack = <pack id>@<version>`` (provenance: records made by the node name
  the pack; the graph hash ignores ``ui``), placed below the graph; a shared node added new
  keeps its own id and no group, since later packs reuse it;
- a ``camera_id`` param takes the camera of the graph's first camera window, so every
  window reads the one camera a station runs, unless the node says ``keep_camera`` (the
  second camera of a two-camera pack);
- its rules go to the graph's Event manager (one is added when there is none), named
  ``<name>-<rule>``; a rule marked ``shared`` is added once per graph under its own name
  (e.g. one "missed step" rule for every recipe).

The result is a plain graph that compiles like any other; only ``ui.pack`` records which
pack added a node. Problems (a zone still to draw, a taught set to pick) show when it is checked.
"""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.names import check_safe_name
from app.platform.graph import GraphEdge, GraphNode, GraphSpec, NodePosition

MANAGER = "result.event_manager"
WINDOW = "input.window"
_PLACEHOLDER = "{name}"


class PackError(ValueError):
    pass


class PackNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z0-9_\-]{1,32}$")
    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    position: NodePosition = NodePosition(x=0, y=0)
    share: bool | list[str] = Field(default=False, description=(
        "Reuse the graph's node of this type; a list names list params merged into it."))
    share_when: dict[str, list[Any]] = Field(default_factory=dict, description=(
        "Reuse only a node whose params hold one of these values."))
    share_min: dict[str, float] = Field(default_factory=dict, description=(
        "Raise these numeric params of a reused node to at least this."))
    keep_camera: bool = Field(default=False, description=(
        "Keep this node's own camera_id (a second camera) instead of the graph's first."))


class PackRule(BaseModel):
    model_config = ConfigDict(extra="allow")  # the rest is a PolicyRule, checked on compile

    name: str
    shared: bool = False


class Pack(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9\-]{1,40}$")
    title: str = Field(max_length=40)
    description: str = Field(max_length=120, description="One line.")
    details: str = Field(default="", max_length=2000)
    monitor: str = Field(description="safety, action or procedure")
    default_name: str = Field(pattern=r"^[A-Za-z0-9_\-]{1,24}$")
    version: int = Field(default=1, ge=1, description="Raised when the pack's nodes change.")
    nodes: list[PackNode]
    edges: list[GraphEdge] = Field(default_factory=list)
    rules: list[PackRule] = Field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "title": self.title, "description": self.description,
                "details": self.details, "monitor": self.monitor,
                "default_name": self.default_name, "version": self.version}


def load_packs(folder: Path) -> dict[str, Pack]:
    packs: dict[str, Pack] = {}
    for path in sorted(folder.glob("*.json")):
        try:
            pack = Pack.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise PackError(f"{path.name}: {exc}") from exc
        packs[pack.id] = pack
    return packs


def _fill(value: Any, name: str) -> Any:
    if isinstance(value, str):
        return value.replace(_PLACEHOLDER, name)
    if isinstance(value, list):
        return [_fill(v, name) for v in value]
    if isinstance(value, dict):
        return {k: _fill(v, name) for k, v in value.items()}
    return value


def _unique(base: str, taken: set[str]) -> str:
    if base not in taken:
        return base
    for i in range(2, 1000):
        candidate = f"{base[:60]}-{i}"
        if candidate not in taken:
            return candidate
    raise PackError(f"no free id for {base!r}")


def add_pack(graph: GraphSpec, pack: Pack, name: str) -> tuple[GraphSpec, dict[str, Any]]:
    """``graph`` with ``pack`` added under ``name``; also says which nodes were reused,
    added and changed. ``graph`` itself is not changed."""
    try:
        check_safe_name(name)
    except ValueError as exc:
        raise PackError(f"name: {exc}") from exc
    if len(name) > 24:
        raise PackError("name: at most 24 characters")
    out = graph.model_copy(deep=True)
    taken = {n.id for n in out.nodes}
    if any(n.ui.get("group") == name for n in out.nodes):
        raise PackError(f"a monitor named {name!r} is in the graph already")
    bottom = max((n.position.y for n in out.nodes if n.position), default=-200.0)
    window = next((n for n in out.nodes if n.type == WINDOW), None)
    camera = window.params.get("camera_id") if window is not None else None
    ids: dict[str, str] = {}
    report: dict[str, list[str]] = {"added": [], "reused": [], "changed": []}
    for item in pack.nodes:
        params = _fill(item.params, name)
        if camera is not None and "camera_id" in params and not item.keep_camera:
            params["camera_id"] = camera
        existing = next((n for n in out.nodes if n.type == item.type and all(
            n.params.get(key) in allowed for key, allowed in item.share_when.items())),
            None) if item.share else None
        if existing is not None:
            ids[item.id] = existing.id
            report["reused"].append(existing.id)
            merged = False
            for key, least in item.share_min.items():
                have = existing.params.get(key)
                if not isinstance(have, int | float) or isinstance(have, bool) or have < least:
                    existing.params[key] = least
                    merged = True
            for key in item.share if isinstance(item.share, list) else []:
                have = existing.params.get(key)
                want = params.get(key) or []
                if isinstance(have, list):
                    extra = [v for v in want if v not in have]
                    if extra:
                        existing.params[key] = [*have, *extra]
                        merged = True
                elif have is None and want:  # the node used its default: keep it and add
                    existing.params[key] = want
                    merged = True
            if merged:
                report["changed"].append(existing.id)
            continue
        # A shared node added new keeps its own id and no group, for later packs to reuse;
        # one that could not share (share_when) is this pack's own, beside the other.
        own = not item.share or any(n.type == item.type for n in out.nodes)
        node_id = _unique(f"{name}-{item.id}"[:64] if own else item.id, taken)
        taken.add(node_id)
        ids[item.id] = node_id
        out.nodes.append(GraphNode(
            id=node_id, type=item.type, params=params,
            ui={"group": name, "pack": f"{pack.id}@{pack.version}"} if own else {},
            position=NodePosition(x=item.position.x, y=bottom + 200 + item.position.y)))
        report["added"].append(node_id)
    wires = {(e.source, e.source_port, e.target, e.target_port) for e in out.edges}
    for edge in pack.edges:
        if edge.source not in ids or edge.target not in ids:
            raise PackError(f"pack {pack.id}: a wire names a node it does not list")
        wire = (ids[edge.source], edge.source_port, ids[edge.target], edge.target_port)
        if wire not in wires:
            wires.add(wire)
            out.edges.append(GraphEdge(source=wire[0], source_port=wire[1], target=wire[2],
                                       target_port=wire[3]))
    if pack.rules:
        manager = next((n for n in out.nodes if n.type == MANAGER), None)
        if manager is None:
            manager_id = _unique("manager", taken)
            manager = GraphNode(id=manager_id, type=MANAGER, params={"rules": []},
                                position=NodePosition(x=-260, y=bottom + 200))
            out.nodes.append(manager)
            report["added"].append(manager_id)
        rules = list(manager.params.get("rules") or [])
        names = {r.get("name") for r in rules if isinstance(r, dict)}
        before = len(rules)
        for rule in pack.rules:
            body = _fill(rule.model_dump(exclude={"shared"}), name)
            if rule.shared:
                if body["name"] in names:
                    continue
            else:
                body["name"] = _unique(f"{name}-{body['name']}"[:64], names)  # type: ignore[arg-type]
            names.add(body["name"])
            rules.append(body)
        if len(rules) != before:
            manager.params["rules"] = rules
            if manager.id not in report["added"]:
                report["changed"].append(manager.id)
    return out, report
