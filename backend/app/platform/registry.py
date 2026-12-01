"""Node registry: each node is one handler function plus the metadata an editor needs.

``handler(ctx, inputs, params) -> {output_name: payload}``. Params are a Pydantic
model, so the editor builds its inspector form from the model's JSON Schema.
Adding a node is one decorated function; the catalogue, validation and editor
follow from its spec.
"""

import builtins
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from app.platform.context import NodeContext
from app.platform.types import PORT_TYPE_DOCS, PortType


class Stage(StrEnum):
    """Palette groups, in dataflow order."""

    INPUT = "input"
    PREPROCESS = "preprocess"
    INFERENCE = "inference"
    LOGIC = "logic"
    RESULT = "result"


class SideEffect(StrEnum):
    NONE = "none"
    EXTERNAL = "external"  # writes outside the run; skipped in preview


class NoParams(BaseModel):
    pass


Handler = Callable[[NodeContext, dict[str, Any], Any], dict[str, Any]]
StateFactory = Callable[[Any], Any]


@dataclass(frozen=True, slots=True)
class Port:
    name: str
    type: PortType
    required: bool = True
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.type.value, "required": self.required,
                "description": self.description}


@dataclass(frozen=True, slots=True)
class NodeSpec:
    type: str
    stage: Stage
    title: str
    description: str
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    params: builtins.type[BaseModel]
    handler: Handler
    side_effect: SideEffect = SideEffect.NONE
    state_factory: StateFactory | None = None
    deprecated: bool = False
    # Run every tick even when an input got no value (its source skipped), so nodes that
    # keep time (moving windows, timeouts, idle) still see the clock advance.
    every_tick: bool = False

    def input(self, name: str) -> Port | None:
        return next((port for port in self.inputs if port.name == name), None)

    def output(self, name: str) -> Port | None:
        return next((port for port in self.outputs if port.name == name), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "stage": self.stage.value,
            "title": self.title,
            "description": self.description,
            "inputs": [port.to_dict() for port in self.inputs],
            "outputs": [port.to_dict() for port in self.outputs],
            "params_schema": self.params.model_json_schema(),
            "side_effect": self.side_effect.value,
            "stateful": self.state_factory is not None,
            "deprecated": self.deprecated,
            "every_tick": self.every_tick,
        }


class Registry:
    def __init__(self) -> None:
        self._specs: dict[str, NodeSpec] = {}

    def register(self, spec: NodeSpec) -> None:
        if spec.type in self._specs:
            raise ValueError(f"node type {spec.type!r} is already registered")
        for kind, ports in (("input", spec.inputs), ("output", spec.outputs)):
            names = [port.name for port in ports]
            if len(names) != len(set(names)):
                raise ValueError(f"node type {spec.type!r} has duplicate {kind} port names")
        self._specs[spec.type] = spec

    def node(self, node_type: str, *, stage: Stage, title: str,
             inputs: tuple[Port, ...] = (), outputs: tuple[Port, ...] = (),
             params: type[BaseModel] = NoParams, side_effect: SideEffect = SideEffect.NONE,
             state: StateFactory | None = None, deprecated: bool = False,
             description: str = "", every_tick: bool = False) -> Callable[[Handler], Handler]:
        """Decorator that registers ``handler`` as node type ``node_type``.

        ``state`` is a factory ``(params) -> state`` for nodes that remember
        things between ticks. The engine owns the state and resets it on redeploy.
        ``every_tick`` runs the node even when an input got no value this tick; the
        input is then None.
        """

        def decorator(handler: Handler) -> Handler:
            doc = (handler.__doc__ or "").strip().split("\n")[0]
            self.register(NodeSpec(
                type=node_type, stage=stage, title=title, description=description or doc,
                inputs=inputs, outputs=outputs, params=params, handler=handler,
                side_effect=side_effect, state_factory=state, deprecated=deprecated,
                every_tick=every_tick,
            ))
            return handler

        return decorator

    def get(self, node_type: str) -> NodeSpec | None:
        return self._specs.get(node_type)

    def __iter__(self) -> Iterator[NodeSpec]:
        return iter(self._specs.values())

    def __len__(self) -> int:
        return len(self._specs)

    def catalog(self) -> dict[str, Any]:
        """The node catalogue an editor builds its palette from."""
        stage_order = list(Stage)
        specs = sorted(self._specs.values(), key=lambda s: (stage_order.index(s.stage), s.title))
        return {
            "stages": [stage.value for stage in Stage],
            "port_types": {port.value: doc for port, doc in PORT_TYPE_DOCS.items()},
            "nodes": [spec.to_dict() for spec in specs],
        }


default_registry = Registry()
node = default_registry.node
