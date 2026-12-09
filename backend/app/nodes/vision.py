"""Vision task: one vision-model question with a fixed answer contract, read strictly.

The user picks the type and writes only the thing to look at; the node builds the question,
the answer format and the strict reading, so the output is always the same typed data:

- ``yes_no@1``: is the statement true? -> true / false
- ``state@1``: which of the listed states? -> one state name
- ``count@1``: how many? -> a whole number, 0 or more
- ``actions@1``: did the action happen in the window? -> zero or more candidates, each with
  its phase and the pictures that show it, for Track actions -> Confirm actions -> Counter

An answer that does not fit is invalid, "unknown" is unobservable, no answer (timeout,
crash, full queue) is failed; none of them is false or 0. Each observation names its
contract in ``provenance.answer_schema`` and its exact task in ``task_version``. Free
questions with any answer are Vision prompt (``inference.raw_prompt``).
"""

from dataclasses import replace
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.logic.validate import DEFAULT_UNOBSERVABLE
from app.models.vlm_tasks import (
    VALUE_TYPES,
    ActionDef,
    ActionTask,
    ConditionTask,
    MeasureTask,
    StateDef,
    StateTask,
    TaskSpec,
)
from app.nodes.observe import ValidateParams, task_observations
from app.nodes.tasks import (
    EVIDENCE_IN,
    TEXT_LIST,
    ModelParams,
    failed_predictions,
    run_task,
    warm_model,
)
from app.platform.context import NodeContext
from app.platform.observations import ObservationBatch, PredictionBatch, ValueType
from app.platform.registry import AsyncPolicy, Port, Stage, node
from app.platform.types import PortType

Kind = Literal["yes_no", "state", "count", "actions"]
CONTRACTS: dict[str, str] = {"yes_no": "yes_no@1", "state": "state@1", "count": "count@1",
                             "actions": "actions@1"}
KIND_LABELS: dict[str, Any] = {"yes_no": "Yes / No", "state": "State", "count": "Count",
                               "actions": "Actions"}
OPTION_LABELS: dict[str, Any] = {"x-option-labels": KIND_LABELS}  # JsonDict for pydantic


class _TaskFields(BaseModel):
    task: Kind = Field(default="yes_no", title="Type",
                       json_schema_extra=OPTION_LABELS, description=(
                           "The answer contract. Yes / No: true or false. State: one of the "
                           "states. Count: a whole number. Actions: each time the action "
                           "happens, for Track actions."))
    thing: str = Field(default="The lid of the item is closed.", min_length=1, max_length=300,
                       title="Look for", description=(
                           "Yes / No: a statement, e.g. The man has left the station. "
                           "State: what the states describe, e.g. the lid. "
                           "Count: what to count, e.g. people at the station. "
                           "Actions: the action, e.g. A worker puts an item into the "
                           "output area."))
    states: list[str] = Field(default_factory=list, max_length=12,
                              json_schema_extra=TEXT_LIST, description=(
                                  "State only: the allowed states, e.g. open, closed."))
    done_when: str = Field(default="", max_length=400, title="Done when", description=(
        "Actions only (optional): the moment it counts as done, e.g. the hand let go."))
    not_this: str = Field(default="", max_length=400, title="Not this", description=(
        "Actions only (optional): similar things that must not count."))
    name: str = Field(default="check", min_length=1, max_length=40, title="Result name",
                      description=("Name of the result in observations, e.g. left_station; "
                                   "for Actions also the action's name in its events, e.g. "
                                   "release, unless Action name is set."))
    action_name: str = Field(default="", max_length=40, title="Action name", description=(
        "Actions only (optional): the action's name in its events when it differs from the "
        "result name."))

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        ConditionTask(name=value)
        return value

    @field_validator("thing")
    @classmethod
    def _thing(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("write what to look for")
        return value.strip()

    @field_validator("states")
    @classmethod
    def _states(cls, value: list[str]) -> list[str]:
        out = [s.strip() for s in value]
        # a state named like "unclear" could never be read: that answer means "cannot see"
        taken = [s for s in out if s.lower() in DEFAULT_UNOBSERVABLE]
        if taken:
            raise ValueError(f"state {taken[0]!r} is reserved: it means the model cannot see")
        return out

    @model_validator(mode="after")
    def _valid(self) -> "_TaskFields":
        if self.task == "state" and len(self.states) < 2:
            raise ValueError("type State needs at least two states")
        self.spec()  # state names are checked here
        return self

    def observation_types(self) -> frozenset[ValueType]:
        """What this node gives, so the graph refuses a wire to a node that cannot use it."""
        return frozenset({VALUE_TYPES[self.spec().kind]})

    def spec(self) -> TaskSpec:
        if self.task == "state":
            return StateTask(name=self.name, subject=self.thing,
                             states=[StateDef(name=s) for s in self.states])
        if self.task == "actions":
            return ActionTask(name=self.name, actions=[ActionDef(
                name=self.action_name.strip() or self.name, definition=self.thing,
                completion=self.done_when.strip(),
                exclusions=self.not_this.strip())])
        if self.task == "count":
            return MeasureTask(name=self.name, quantity=self.thing, unit="", min_value=0,
                               max_value=None, whole=True)
        return ConditionTask(name=self.name, condition=self.thing)



class VisionTaskParams(ModelParams, _TaskFields):
    """The task fields first, the model settings after them (pydantic lists the fields of
    the last base first)."""


def _observations(ctx: NodeContext, params: VisionTaskParams,
                  predictions: PredictionBatch) -> ObservationBatch:
    contract = CONTRACTS[params.task]
    reading = ValidateParams()
    return ObservationBatch(tuple(
        replace(o, provenance=replace(o.provenance, answer_schema=contract))
        for p in predictions.items for o in task_observations(p, reading, ctx)))


def _vision_failed(ctx: NodeContext, inputs: dict, params: VisionTaskParams,
                   reason: str) -> dict[str, Any]:
    report = failed_predictions(lambda p: p.spec())
    predictions = report(ctx, inputs, params, reason)["predictions"]
    return {"observations": _observations(ctx, params, predictions)}


@node("inference.vision_task", stage=Stage.INFERENCE, title="Vision task",
      params=VisionTaskParams, inputs=EVIDENCE_IN,
      outputs=(Port("observations", PortType.OBSERVATIONS, description=(
          "Typed answers per window (true / false, a state, a whole number, or the actions "
          "seen with their phase), or invalid / unobservable / failed with the reason; tagged "
          "with its contract.")),),
      asynchronous=AsyncPolicy(max_pending=4, timeout_s=60.0, on_failure=_vision_failed),
      warmup=warm_model)
def vision_task(ctx: NodeContext, inputs: dict, params: VisionTaskParams) -> dict:
    """Asks the vision model one fixed-format question per window and reads the answer
    strictly: Yes / No, State, Count or Actions. You write only what to look for."""
    predictions = run_task(ctx, inputs["evidence"], params, params.spec())
    return {"observations": _observations(ctx, params, predictions)}
