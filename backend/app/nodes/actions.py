"""Action nodes: match an embedding to taught steps, and turn labels into events."""

from collections import deque
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from app.learning.matching import Matcher, Method
from app.learning.prototypes import PrototypeSet
from app.platform.context import NodeContext
from app.platform.registry import Port, Stage, node
from app.platform.types import (
    IDLE,
    UNKNOWN,
    ActionScores,
    Embedding,
    Event,
    EventCategory,
    PortType,
    VerificationStatus,
)


class MatchParams(BaseModel):
    prototypes: str = Field(default="", description="Name of a taught prototype set.",
                            json_schema_extra={"x-widget": "prototypes"})
    method: Method = Field(default=Method.KNN,
                           description="knn keeps step variations apart; prototype averages them.")
    k: int = Field(default=3, ge=1, le=50, description="References averaged per step (knn).")
    unknown_threshold: float = Field(default=0.5, ge=-1, le=1,
                                     description="Below this similarity the label is unknown.")


@dataclass(slots=True)
class MatchState:
    matcher: Matcher | None = None


@node("inference.match_action", stage=Stage.INFERENCE, title="Match taught steps",
      params=MatchParams, state=lambda params: MatchState(),
      inputs=(Port("embedding", PortType.EMBEDDING),),
      outputs=(Port("scores", PortType.ACTION_SCORES,
                    description="Similarity to every step and idle, plus the raw best label."),))
def match_action(ctx: NodeContext, inputs: dict, params: MatchParams) -> dict:
    """Few-shot step recognition: compare the clip to the taught demo windows."""
    state: MatchState = ctx.state
    if state.matcher is None:
        if not params.prototypes:
            raise RuntimeError("set 'prototypes' to a taught prototype set")
        if ctx.services.prototypes_dir is None:
            raise RuntimeError("this runtime has no prototypes folder")
        prototypes = PrototypeSet.load(ctx.services.prototypes_dir, params.prototypes)
        state.matcher = Matcher(prototypes, method=params.method, k=params.k,
                                unknown_threshold=params.unknown_threshold)
    embedding: Embedding = inputs["embedding"]
    taught = state.matcher.prototypes.encoder_id
    if embedding.encoder_id != taught:
        raise RuntimeError(f"prototypes were taught with {taught}, but this graph's model "
                           f"node produces {embedding.encoder_id}; reteach or swap back")
    scores = state.matcher.scores(embedding.vector)
    return {"scores": ActionScores(embedding.t_end, embedding.camera_id,
                                   state.matcher.label(scores), scores)}


class ActionEventParams(BaseModel):
    confirm_ticks: int = Field(default=2, ge=1, le=20,
                               description="Ticks a new label must hold before it counts.")


@dataclass(slots=True)
class ActionState:
    current: str = IDLE  # last confirmed step or IDLE; never UNKNOWN
    uncertain: bool = False  # the view of ``current`` is lost (confirmed unknown)
    recent: deque[str] = field(default_factory=deque)


@node("logic.action_events", stage=Stage.LOGIC, title="Action events",
      params=ActionEventParams, state=lambda params: ActionState(),
      inputs=(Port("scores", PortType.ACTION_SCORES),),
      outputs=(Port("events", PortType.EVENTS, description="Empty on ticks with no change."),))
def action_events(ctx: NodeContext, inputs: dict, params: ActionEventParams) -> dict:
    """Started, completed and uncertain events from step labels, after smoothing.

    Unknown never completes a step: the step stays open as uncertain. If the
    same step comes back, nothing is emitted. If another step or idle follows,
    the open step is completed with verification ``unknown``.
    """
    scores: ActionScores = inputs["scores"]
    state: ActionState = ctx.state
    state.recent.append(scores.label)
    while len(state.recent) > params.confirm_ticks:
        state.recent.popleft()
    if len(state.recent) < params.confirm_ticks or len(set(state.recent)) != 1:
        return {"events": []}
    new = state.recent[-1]
    events: list[Event] = []

    def emit(category: EventCategory, action: str, verification: VerificationStatus) -> None:
        events.append(Event(category, scores.ts, scores.camera_id, observed_action=action,
                            score=scores.scores.get(action), verification=verification,
                            evidence={"top": scores.top(3)}))

    if new == UNKNOWN:
        if not state.uncertain:
            emit(EventCategory.ACTION_UNCERTAIN, state.current, VerificationStatus.UNKNOWN)
            state.uncertain = True
        return {"events": events}
    if new == state.current:
        state.uncertain = False  # same step seen again: resumed
        return {"events": events}
    if state.current != IDLE:
        emit(EventCategory.ACTION_COMPLETED, state.current,
             VerificationStatus.UNKNOWN if state.uncertain else VerificationStatus.NOT_APPLICABLE)
    if new != IDLE:
        emit(EventCategory.ACTION_STARTED, new, VerificationStatus.NOT_APPLICABLE)
    state.current, state.uncertain = new, False
    return {"events": events}
