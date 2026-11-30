"""Event nodes: turn signals into events, and store events."""

from dataclasses import dataclass

from pydantic import BaseModel, Field

from app.platform.context import NodeContext
from app.platform.registry import Port, SideEffect, Stage, node
from app.platform.types import Event, EventCategory, PortType, Signal


class ChangeParams(BaseModel):
    on_rise: EventCategory | None = Field(default=EventCategory.MOTION_STARTED,
                                          description="Event when the signal turns true.")
    on_fall: EventCategory | None = Field(default=EventCategory.MOTION_STOPPED,
                                          description="Event when the signal turns false.")


@dataclass(slots=True)
class ChangeState:
    last: bool = False


@node("logic.event_on_change", stage=Stage.LOGIC, title="Event on change", params=ChangeParams,
      state=lambda params: ChangeState(),
      inputs=(Port("signal", PortType.SIGNAL),),
      outputs=(Port("events", PortType.EVENTS, description="Empty on ticks with no change."),))
def event_on_change(ctx: NodeContext, inputs: dict, params: ChangeParams) -> dict:
    """Emit an event when a true/false signal changes. Starts from false."""
    signal: Signal = inputs["signal"]
    state: ChangeState = ctx.state
    events: list[Event] = []
    if signal.value != state.last:
        category = params.on_rise if signal.value else params.on_fall
        if category is not None:
            events.append(Event(category=category, ts=signal.ts, camera_id=signal.camera_id,
                                score=signal.score))
        state.last = signal.value
    return {"events": events}


@node("result.event_store", stage=Stage.RESULT, title="Store events",
      side_effect=SideEffect.EXTERNAL, inputs=(Port("events", PortType.EVENTS),))
def event_store(ctx: NodeContext, inputs: dict, params: BaseModel) -> dict:
    """Write events to the station's event database."""
    events: list[Event] = inputs["events"]
    if not events:
        return {}
    if ctx.services.events is None:
        raise RuntimeError("no event store configured in this runtime")
    ctx.services.events.write(events, station_id=ctx.services.station_id,
                              deployment_revision=ctx.services.deployment_revision)
    return {}
