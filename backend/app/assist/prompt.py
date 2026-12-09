"""The instructions an LLM gets to draft a graph: rules, the node catalogue, the metric
schema and one worked example. Built once per server from the live registry."""

import json
from pathlib import Path
from typing import Any

from app.metrics.compute import MetricSpec
from app.platform.registry import Registry, SideEffect
from app.platform.types import PORT_TYPE_DOCS

RULES = """\
You design monitoring graphs for a video analytics platform. A graph is nodes wired by \
typed ports. It runs once per tick (about once a second) over the latest frames of one \
camera. Detector nodes find people, hands and body points; logic nodes turn them into \
events (zone entered or left, counted, durations, idle, alerts); result.event_store stores \
the events. Metrics (counts per hour, median cycle time, idle share) are computed later \
from stored events.

Rules:
- Use only node types from the catalogue below. Connect an output to an input only when \
their port types match ("any" matches every type). Wire every required input. Each input \
takes one wire. No cycles.
- Node ids: 1-64 letters, digits, _ or -, unique. Give nodes short meaningful ids.
- Params must follow each node's params schema. Leave out a param when its default fits.
- Events must reach a result.event_store node, or nothing is stored and no metric can be \
computed. Join several event streams with logic.merge_events first.
- Logic nodes write their `name` param into each event's observed_action. Metrics select \
events by category and action, so give every counter, timer and threshold a clear name.
- You cannot see the camera. For logic.zones give each zone a clear id and a rough \
rectangle (corners as shares of the frame, 0 to 1); the person draws the real one.
- Decisions are rules (counters, timers, thresholds, idle), never a model's guess.
- Use the fewest nodes that meet the goal. If the catalogue cannot see something the goal \
needs (for example objects or faces), do not fake it: build what is possible and say what \
is missing in "todo".

Reply with one JSON object and nothing else, in this shape:
{"summary": "one or two sentences: what the graph does",
 "graph": {"schema_version": 1, "name": "...", "nodes": [...], "edges": [...]},
 "metrics": [metric definitions, possibly empty],
 "notes": {"<node id>": "one line: why this node and these params"},
 "todo": ["what the person must still do, one line each"]}
A node is {"id", "type", "params"}. An edge is {"source", "source_port", "target", \
"target_port"}."""


def strip_schema(schema: Any, in_properties: bool = False) -> Any:
    """Drop titles and editor hints from a JSON Schema so the prompt stays short."""
    if isinstance(schema, dict):
        out = {}
        for key, value in schema.items():
            if not in_properties and (key == "title" or key.startswith("x-")):
                continue
            out[key] = strip_schema(value, in_properties=key in ("properties", "$defs")
                                    and not in_properties)
        return out
    if isinstance(schema, list):
        return [strip_schema(item) for item in schema]
    return schema


def catalogue_lines(registry: Registry) -> list[str]:
    lines = []
    for spec in sorted(registry, key=lambda s: s.type):
        if spec.deprecated or spec.hidden:
            continue
        entry: dict[str, Any] = {
            "type": spec.type,
            "description": spec.description,
            "inputs": [f"{p.name}:{p.type.value}{'' if p.required else ' (optional)'}"
                       for p in spec.inputs],
            "outputs": [f"{p.name}:{p.type.value}" for p in spec.outputs],
            "params": strip_schema(spec.params.model_json_schema()),
        }
        if spec.side_effect is SideEffect.EXTERNAL:
            entry["writes_outside_the_run"] = True
        lines.append(json.dumps(entry, separators=(",", ":")))
    return lines


def system_prompt(registry: Registry, example_graph: dict[str, Any] | None = None,
                  example_metrics: list[dict[str, Any]] | None = None) -> str:
    parts = [RULES, "Port types:"]
    parts += [f"- {port.value}: {doc}" for port, doc in PORT_TYPE_DOCS.items()]
    parts += ["", "Node catalogue (one JSON object per line):", *catalogue_lines(registry)]
    parts += ["", "Metric definition schema:",
              json.dumps(strip_schema(MetricSpec.model_json_schema()), separators=(",", ":"))]
    if example_graph:
        parts += ["", "Example graph (a desk station: count glasses put down in one spot, "
                  "cycle time between placements, idle after 30 s, alert on slow cycles):",
                  json.dumps(_without_layout(example_graph), separators=(",", ":"))]
    if example_metrics:
        parts += ["", "Example metrics:",
                  *(json.dumps(m, separators=(",", ":")) for m in example_metrics)]
    return "\n".join(parts)


def system_prompt_with_examples(registry: Registry, configs: Path) -> str:
    """Instructions with the desk-station graph and the example metrics from ``configs``."""
    try:
        graph = json.loads((configs / "graphs" / "desk-station.json").read_text("utf-8"))
        metrics = [json.loads(p.read_text("utf-8"))
                   for p in sorted((configs / "metrics").glob("*.json"))]
    except (OSError, ValueError):
        graph, metrics = None, []  # an install without the examples still drafts
    return system_prompt(registry, graph, metrics)


def goal_message(goal: str) -> str:
    return f"Goal:\n{goal.strip()}\n\nReply with the JSON object only."


def repair_message(problems: list[str]) -> str:
    listed = "\n".join(f"- {p}" for p in problems)
    return ("Your draft has problems. Fix all of them and reply with the whole corrected "
            f"JSON object only.\nProblems:\n{listed}")


def _without_layout(graph: dict[str, Any]) -> dict[str, Any]:
    nodes = [{k: v for k, v in node.items() if k not in ("position", "ui")}
             for node in graph.get("nodes", [])]
    return {**{k: v for k, v in graph.items() if k != "ui"}, "nodes": nodes}
