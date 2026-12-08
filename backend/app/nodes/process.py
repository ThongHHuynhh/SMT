"""Process node (F5): a recipe of ordered steps checked over product cycles.

Logic lives in ``app.logic.process``. Wire step events (``logic.action_events``)
into it; it emits cycle_started, possible_missing_step, unexpected_action,
rework_detected, product_completed and process_interrupted, each with the
recipe name and the cycle id.
"""

from dataclasses import dataclass, field
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

from app.core.names import check_safe_name
from app.logic.process import CycleKey, CycleManager, RecipeStep
from app.platform.context import NodeContext
from app.platform.filters import EventFilter
from app.platform.registry import Port, Stage, node
from app.platform.types import Event, EventCategory, PortType

SafeName = Annotated[str, AfterValidator(check_safe_name)]


class RecipeStepParams(BaseModel):
    id: SafeName = Field(description="Step id, as on the Label page.")
    optional: bool = Field(default=False, description="May be skipped without a deviation.")
    max_repeats: int = Field(default=1, ge=1, le=20,
                             description="Starts in a row before it counts as rework.")


class ProcessParams(BaseModel):
    steps: list[RecipeStepParams] = Field(
        default_factory=list, max_length=100, validate_default=True,
        json_schema_extra={"x-widget": "recipe"},
        description="Steps in the order they must happen.")
    name: SafeName = Field(default="process", description="Recipe name on its events.")
    timeout_s: float = Field(default=300.0, gt=0, le=86400,
                             description="No step for this long ends the cycle.")
    cycle_key: CycleKey = Field(default="camera", description=(
        "One cycle per camera (as before), or per entity, track, zone or subject (e.g. one "
        "item seen by two cameras)."))
    visibility_gaps: bool = Field(default=False, description=(
        "A camera drop, an unknown state or too little evidence makes steps skipped meanwhile "
        "unverified, not missing."))
    restart_unverified: bool = Field(default=False, description=(
        "After a restart, a cycle that starts mid-recipe reports earlier steps as unverified."))

    @field_validator("steps")
    @classmethod
    def _steps(cls, steps: list[RecipeStepParams]) -> list[RecipeStepParams]:
        if not steps:
            raise ValueError("add at least one step")
        ids = [s.id for s in steps]
        if len(set(ids)) != len(ids):
            raise ValueError("step ids must be unique")
        return steps


def _manager(params: ProcessParams) -> CycleManager:
    return CycleManager([RecipeStep(s.id, s.optional, s.max_repeats) for s in params.steps],
                        recipe_id=params.name, timeout_s=params.timeout_s,
                        cycle_key=params.cycle_key, visibility_gaps=params.visibility_gaps,
                        restart_unverified=params.restart_unverified)


@dataclass(slots=True)
class ProcessState:
    manager: CycleManager
    last_ts: float | None = None


@node("logic.process", stage=Stage.LOGIC, title="Process recipe", params=ProcessParams,
      state=lambda p: ProcessState(_manager(p)), every_tick=True,
      view=lambda state, params: state.manager.snapshot(),
      inputs=(Port("events", PortType.EVENTS,
                   description="Step events: action_started, action_completed."),),
      outputs=(Port("events", PortType.EVENTS,
                    description="Cycle, missing step, out of order, rework, product completed "
                                "and interrupted events."),))
def process(ctx: NodeContext, inputs: dict, params: ProcessParams) -> dict:
    """Check that steps happen in recipe order in each product cycle; flag missing,
    out-of-order and repeated steps, and count finished products."""
    state: ProcessState = ctx.state
    if state.last_ts is not None and ctx.tick_ts < state.last_ts:  # source restarted
        state.manager = _manager(params)
    state.last_ts = ctx.tick_ts
    return {"events": state.manager.feed(ctx.tick_ts, inputs.get("events") or [])}


# --- steps from any event ----------------------------------------------------------------

class StepRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: SafeName = Field(description="Step id, as in the recipe.")
    start: EventFilter = Field(description="Event that starts the step, e.g. a hand enters "
                                           "bin A.", json_schema_extra={"x-widget": "event_filter"})
    end: EventFilter | None = Field(default=None, description="Event that completes it. "
                                                              "Empty: complete at once.",
                                    json_schema_extra={"x-widget": "event_filter"})


class StepEventsParams(BaseModel):
    steps: list[StepRule] = Field(default_factory=list, max_length=100, validate_default=True,
                                  json_schema_extra={"x-widget": "step_rules"},
                                  description="When each step starts and completes.")

    @field_validator("steps")
    @classmethod
    def _steps(cls, steps: list[StepRule]) -> list[StepRule]:
        if not steps:
            raise ValueError("add at least one step")
        ids = [s.id for s in steps]
        if len(set(ids)) != len(ids):
            raise ValueError("step ids must be unique")
        return steps


@dataclass(slots=True)
class StepEventsState:
    open: dict[tuple[str, str], float] = field(default_factory=dict)  # (camera, step) -> start
    last_ts: float | None = None


@node("logic.step_events", stage=Stage.LOGIC, title="Steps from events",
      params=StepEventsParams, state=lambda p: StepEventsState(),
      inputs=(Port("events", PortType.EVENTS,
                   description="Any events, e.g. zone enters and exits, touches."),),
      outputs=(Port("events", PortType.EVENTS,
                    description="action_started and action_completed per step, for the "
                                "process recipe."),))
def step_events(ctx: NodeContext, inputs: dict, params: StepEventsParams) -> dict:
    """Steps from places and objects instead of taught videos, e.g. pick = hand enters bin A."""
    state: StepEventsState = ctx.state
    if state.last_ts is not None and ctx.tick_ts < state.last_ts:  # source restarted
        state.open = {}
    state.last_ts = ctx.tick_ts
    out: list[Event] = []
    for event in sorted(inputs.get("events") or [], key=lambda e: e.ts):
        for step in params.steps:
            key = (event.camera_id, step.id)
            if key in state.open and step.end is not None and step.end.matches(event):
                del state.open[key]
                out.append(_step(EventCategory.ACTION_COMPLETED, event, step.id))
            elif key not in state.open and step.start.matches(event):
                out.append(_step(EventCategory.ACTION_STARTED, event, step.id))
                if step.end is None:
                    out.append(_step(EventCategory.ACTION_COMPLETED, event, step.id))
                else:
                    state.open[key] = event.ts
    return {"events": out}


def _step(category: EventCategory, source: Event, step: str) -> Event:
    return Event(category, source.ts, source.camera_id, observed_action=step,
                 subject=source.subject, track_id=source.track_id, zone_id=source.zone_id,
                 evidence={"source_event_id": source.event_id,
                           "source_category": source.category.value})
