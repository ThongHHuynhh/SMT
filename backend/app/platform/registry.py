"""Node registry: each node is one handler function plus the metadata an editor needs.

``handler(ctx, inputs, params) -> {output_name: payload}``. Params are a Pydantic
model, so the editor builds its inspector form from the model's JSON Schema.
Adding a node is one decorated function; the catalogue, validation and editor
follow from its spec.
"""

import builtins
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from app.platform.context import NodeContext
from app.platform.observations import BATCH_TYPES, ValueType
from app.platform.types import PORT_TYPE_DOCS, PortType

# Batch port types an async node may output (a model's answers arrive as predictions, or
# already read against a fixed answer contract as observations).
ASYNC_BATCH_TYPES = frozenset({PortType.PREDICTIONS, PortType.RAW_RESULTS,
                               PortType.OBSERVATIONS})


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
# (ctx, inputs, params, reason) -> outputs that report a job that was skipped, failed or timed out
FailureHandler = Callable[[NodeContext, dict[str, Any], Any, str], dict[str, Any]]

# Outputs an async node may have, so results of several jobs finished by one tick join: lists
# (joined end to end) or versioned batches (joined by their own ``merge``).
ASYNC_OUTPUT_TYPES = frozenset({PortType.EVENTS, PortType.ANSWERS, *ASYNC_BATCH_TYPES})


def check_async_output(port_type: PortType, value: Any) -> None:
    """Raise unless ``value`` is what an async output of ``port_type`` must be."""
    batch = BATCH_TYPES.get(port_type)
    if batch is not None:
        if not isinstance(value, batch):
            raise TypeError(f"async output of type {port_type.value} must be a "
                            f"{batch.__name__}, got {type(value).__name__}")
    elif not isinstance(value, list | tuple):
        raise TypeError(f"async output must be a list, got {type(value).__name__}")


def merge_async_outputs(port_type: PortType, values: list[Any]) -> Any:
    """Join what several finished jobs gave on one port, oldest first."""
    batch = BATCH_TYPES.get(port_type)
    if batch is not None:
        return batch.merge(values)
    return [item for value in values for item in value]


def valid_timeout(value: object) -> bool:
    """A usable timeout: a real number, finite (also for huge integers) and above 0."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(float(value)) and value > 0
    except OverflowError:
        return False


@dataclass(frozen=True, slots=True)
class AsyncPolicy:
    """Run the handler on a background worker so a slow model never holds up the tick.

    The tick hands the inputs to the worker and moves on; the same or a later tick
    emits what the job returned. Jobs run one at a time per engine, oldest first, and
    their results and failure reports come out in submission order. ``timeout_s``
    counts from when a job starts and is replaced by the node's own ``timeout_s`` param
    when it has one. ``on_failure`` builds the outputs that report a refused, crashed
    or timed-out job; without it the problem shows only in the node's tick status.
    """

    max_pending: int = 4  # jobs waiting or running; a new one past this is skipped
    timeout_s: float = 30.0
    on_failure: FailureHandler | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"max_pending": self.max_pending, "timeout_s": self.timeout_s}


@dataclass(frozen=True, slots=True)
class Port:
    name: str
    type: PortType
    required: bool = True
    description: str = ""
    # Observations only: the answer kinds this input can use (empty: any). A wire from a
    # node that says what it gives (``observation_types()`` on its params) and gives none
    # of these is refused when the graph is built.
    accepts: frozenset[ValueType] = frozenset()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "type": self.type.value,
                               "required": self.required, "description": self.description}
        if self.accepts:  # listed only where it limits something
            out["accepts"] = sorted(kind.value for kind in self.accepts)
        return out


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
    # Left out of the palette and the assistant's catalogue (a newer node does the job), but
    # a normal node otherwise: no warning, no "old" badge, saved workflows run unchanged.
    hidden: bool = False
    # Run every tick even when an input got no value (its source skipped), so nodes that
    # keep time (moving windows, timeouts, idle) still see the clock advance.
    every_tick: bool = False
    asynchronous: AsyncPolicy | None = None
    # Gets every event the graph emitted this tick on its one input ``events`` (no wire);
    # runs after every other node; at most one per graph (the event manager).
    all_events: bool = False
    # What the node shows on the Live page now, from its state: ``view(state, params)``
    # returns JSON (e.g. a procedure's current step). Called after a tick, never during one.
    view: Callable[[Any, BaseModel], Any] | None = None
    # Loads what the node needs (a model) before the first tick, when the runtime asks for
    # warm-up; ``warmup(params)`` may take long and raises when the model is unavailable.
    warmup: Callable[[Any], None] | None = None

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
            "hidden": self.hidden,
            "every_tick": self.every_tick,
            "async": self.asynchronous.to_dict() if self.asynchronous else None,
            "all_events": self.all_events,
            "warmup": self.warmup is not None,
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
        if spec.asynchronous is not None:
            if spec.state_factory is not None:
                raise ValueError(f"async node type {spec.type!r} cannot keep state: its jobs "
                                 "run on another thread")
            if spec.every_tick:
                raise ValueError(f"async node type {spec.type!r} cannot be every_tick")
            wrong = [p.name for p in spec.outputs if p.type not in ASYNC_OUTPUT_TYPES]
            if wrong:
                raise ValueError(f"async node type {spec.type!r} outputs {wrong} must be one of "
                                 f"{sorted(t.value for t in ASYNC_OUTPUT_TYPES)}")
            policy = spec.asynchronous
            if (not isinstance(policy.max_pending, int) or policy.max_pending < 1
                    or not valid_timeout(policy.timeout_s)):
                raise ValueError(f"async node type {spec.type!r} needs max_pending >= 1 and "
                                 "a finite timeout_s > 0")
        if spec.all_events:
            if [(p.name, p.type) for p in spec.inputs] != [("events", PortType.EVENTS)]:
                raise ValueError(f"all_events node type {spec.type!r} needs exactly one input, "
                                 "'events' of type events")
            if spec.outputs or spec.asynchronous is not None or spec.every_tick:
                raise ValueError(f"all_events node type {spec.type!r} runs last: it can have no "
                                 "outputs and cannot be async or every_tick")
        self._specs[spec.type] = spec

    def node(self, node_type: str, *, stage: Stage, title: str,
             inputs: tuple[Port, ...] = (), outputs: tuple[Port, ...] = (),
             params: type[BaseModel] = NoParams, side_effect: SideEffect = SideEffect.NONE,
             state: StateFactory | None = None, deprecated: bool = False,
             hidden: bool = False,
             description: str = "", every_tick: bool = False,
             asynchronous: AsyncPolicy | None = None,
             all_events: bool = False,
             view: Callable[[Any, BaseModel], Any] | None = None,
             warmup: Callable[[Any], None] | None = None) -> Callable[[Handler], Handler]:
        """Decorator that registers ``handler`` as node type ``node_type``.

        ``state`` is a factory ``(params) -> state`` for nodes that remember
        things between ticks. The engine owns the state and resets it on redeploy.
        ``every_tick`` runs the node even when an input got no value this tick; the
        input is then None. ``asynchronous`` runs the handler on a background worker
        (see ``AsyncPolicy``). ``all_events`` gives the node every event of the tick (see
        ``NodeSpec.all_events``). ``view`` gives what the Live page shows of the node's
        state (see ``NodeSpec.view``).
        """

        def decorator(handler: Handler) -> Handler:
            doc = (handler.__doc__ or "").strip().split("\n")[0]
            self.register(NodeSpec(
                type=node_type, stage=stage, title=title, description=description or doc,
                inputs=inputs, outputs=outputs, params=params, handler=handler,
                side_effect=side_effect, state_factory=state, deprecated=deprecated, hidden=hidden,
                every_tick=every_tick, asynchronous=asynchronous, all_events=all_events,
                view=view, warmup=warmup,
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
            # Port types whose payload is a versioned batch, with the version they carry.
            "port_schemas": {port.value: batch().schema_version
                             for port, batch in BATCH_TYPES.items()},
            "nodes": [spec.to_dict() for spec in specs],
        }


default_registry = Registry()
node = default_registry.node
