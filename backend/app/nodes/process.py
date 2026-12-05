"""Process node (F5): a recipe of ordered steps checked over product cycles.

Logic lives in ``app.logic.process``. Wire step events (``logic.action_events``)
into it; it emits cycle_started, possible_missing_step, unexpected_action,
rework_detected, product_completed and process_interrupted, each with the
recipe name and the cycle id.
"""

from dataclasses import dataclass
from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field, field_validator

from app.core.names import check_safe_name
from app.logic.process import CycleManager, RecipeStep
from app.platform.context import NodeContext
from app.platform.registry import Port, Stage, node
from app.platform.types import PortType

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
                        recipe_id=params.name, timeout_s=params.timeout_s)


@dataclass(slots=True)
class ProcessState:
    manager: CycleManager
    last_ts: float | None = None


@node("logic.process", stage=Stage.LOGIC, title="Process recipe", params=ProcessParams,
      state=lambda p: ProcessState(_manager(p)), every_tick=True,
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
