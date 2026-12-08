"""Cross-checking cameras (plan: docs/vlm-fusion-plan.md).

``logic.associate_entity`` maps each camera's own name for an item to one station entity
from a fixed table (no automatic re-identification). ``logic.merge_observations`` joins up
to four observation streams. ``logic.fuse_evidence`` aligns observations of one entity by
observation time and applies a fusion policy (see ``app.logic.fusion``), emitting a fused
record that keeps every source and, for conflicts and too little evidence, an event.
"""

import logging
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.logic.fusion import Decision, Fuser, FusionPolicy
from app.nodes.logic import SafeName
from app.platform.context import NodeContext
from app.platform.observations import (
    FUSED_CAMERA,
    FusionOutcome,
    ObservationBatch,
    policy_version,
    short_hash,
)
from app.platform.registry import Port, Stage, node
from app.platform.types import Event, EventCategory, PortType

log = logging.getLogger(__name__)

MAX_SEEN = 2048  # observation ids remembered by Merge observations


# --- association ----------------------------------------------------------------------------


class EntityMapping(BaseModel):
    camera_id: str = Field(default="*", min_length=1, max_length=64,
                           description="Camera, or * for any.")
    local: str = Field(default="*", min_length=1, max_length=128, description=(
        "The camera's own name for the item (from Evidence window), * and ? allowed."))
    entity_id: SafeName = Field(description="The station's name for the item.")


class AssociateParams(BaseModel):
    mappings: list[EntityMapping] = Field(default_factory=list, max_length=64,
                                          json_schema_extra={"x-widget": "table"}, description=(
        "First matching row wins. Fixed station layout only: cameras are not matched by "
        "appearance."))
    unmapped: Literal["drop", "keep"] = Field(default="drop", description=(
        "drop: observations no row matches are left out. keep: they pass with their own "
        "name."))


@dataclass(slots=True)
class AssociateState:
    dropped: int = 0


@node("logic.associate_entity", stage=Stage.LOGIC, title="Same item on each camera",
      params=AssociateParams, state=lambda params: AssociateState(),
      inputs=(Port("observations", PortType.OBSERVATIONS),),
      outputs=(Port("observations", PortType.OBSERVATIONS, description=(
          "Observations renamed to the station entity; the camera's name is kept as "
          "local_entity_id.")),))
def associate_entity(ctx: NodeContext, inputs: dict, params: AssociateParams) -> dict:
    """Names an item the same on every camera, from a fixed table.

    E.g. cam0 'item' and cam1 'item' are both station entity 'tray-item'. No appearance
    matching: a station whose cameras see different items needs one row per camera.
    """
    state: AssociateState = ctx.state
    out = []
    for obs in inputs["observations"].items:
        row = next((m for m in params.mappings
                    if fnmatchcase(obs.camera_id, m.camera_id)
                    and fnmatchcase(obs.local_entity_id or obs.entity_id, m.local)), None)
        if row is None:
            if params.unmapped == "keep":
                out.append(obs)
            else:
                state.dropped += 1
            continue
        out.append(replace(obs, entity_id=row.entity_id,
                           local_entity_id=obs.local_entity_id or obs.entity_id))
    return {"observations": ObservationBatch(tuple(out))}


# --- merge ----------------------------------------------------------------------------------


@dataclass(slots=True)
class MergeState:
    seen: dict[str, None] = field(default_factory=dict)


@node("logic.merge_observations", stage=Stage.LOGIC, title="Merge observations",
      state=lambda params: MergeState(),
      inputs=tuple(Port(name, PortType.OBSERVATIONS, required=False,
                        description="Observations of one camera or branch.")
                   for name in ("a", "b", "c", "d")),
      outputs=(Port("observations", PortType.OBSERVATIONS,
                    description="All of them, once per observation id, oldest first."),))
def merge_observations(ctx: NodeContext, inputs: dict, params: BaseModel) -> dict:
    """Joins up to four observation streams (e.g. one per camera) into one."""
    state: MergeState = ctx.state
    items = []
    for name in ("a", "b", "c", "d"):
        batch: ObservationBatch | None = inputs.get(name)
        for obs in batch.items if batch else ():
            if obs.observation_id not in state.seen:
                state.seen[obs.observation_id] = None
                items.append(obs)
    while len(state.seen) > MAX_SEEN:
        del state.seen[next(iter(state.seen))]
    return {"observations": ObservationBatch(tuple(sorted(items, key=lambda o: o.t_end)))}


# --- fusion ---------------------------------------------------------------------------------


class FuseParams(BaseModel):
    policy: Literal["all_required_agree", "any_valid_positive", "preferred_source"] = Field(
        default="all_required_agree", description=(
            "all_required_agree: every camera must agree. any_valid_positive: one valid "
            "Positive answer is enough; a negative needs Negative coverage. "
            "preferred_source: the first camera in Preferred with a valid answer decides."))
    cameras: list[str] = Field(default_factory=lambda: ["cam0", "cam1"], min_length=1,
                               max_length=8, json_schema_extra={"x-widget": "list"},
                               description="Required cameras.")
    preferred: list[str] = Field(default_factory=list, max_length=8,
                                 json_schema_extra={"x-widget": "list"},
                                 description="preferred_source: camera order.")
    align_s: float = Field(default=1.0, ge=0, le=30, description=(
        "Observations whose frames lie this close in time are about the same moment."))
    max_wait_s: float = Field(default=3.0, ge=0, le=120, description=(
        "Wait at most this long for the other cameras, then decide with what came."))
    stale_s: float = Field(default=30.0, gt=0, le=3600,
                           description="Answers about frames older than this are stale.")
    positive: str = Field(default="true", min_length=1, max_length=40,
                          description="any_valid_positive: the positive value.")
    negative_needs: Literal["all", "one"] = Field(default="all", description=(
        "any_valid_positive: a negative needs every camera's valid negative (all) or one "
        "valid negative and no positive (one)."))
    recheck_max: int = Field(default=0, ge=0, le=3, description=(
        "On conflict or too little evidence, wait this many more times for newer answers."))
    recheck_s: float = Field(default=2.0, ge=0, le=30, description="Length of each recheck.")
    emit: list[Literal["conflict", "insufficient"]] = Field(
        default_factory=lambda: ["conflict", "insufficient"],  # type: ignore[arg-type]
        json_schema_extra={"x-widget": "multi"}, description="Events for these outcomes.")

    @field_validator("cameras", "preferred")
    @classmethod
    def _cameras(cls, value: list[str]) -> list[str]:
        if any(not c or len(c) > 64 or c == FUSED_CAMERA for c in value):
            raise ValueError(f"camera ids are 1-64 characters and not {FUSED_CAMERA}")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> "FuseParams":
        self.fusion_policy()
        return self

    def fusion_policy(self) -> FusionPolicy:
        return FusionPolicy(policy=self.policy, cameras=tuple(self.cameras),
                            preferred=tuple(self.preferred), align_s=self.align_s,
                            max_wait_s=self.max_wait_s, stale_s=self.stale_s,
                            positive=self.positive, negative_needs=self.negative_needs,
                            recheck_max=self.recheck_max, recheck_s=self.recheck_s,
                            version=policy_version(self))


def _fuse_view(state: Fuser, params: BaseModel) -> Any:
    return {"kind": "fusion", "open_groups": len(state.groups), "ignored": state.ignored,
            "duplicates": state.duplicates, "overflow": state.overflow}


def _event(d: Decision, node_id: str) -> Event:
    fused = d.fused
    category = (EventCategory.FUSION_CONFLICT if d.outcome is FusionOutcome.CONFLICT
                else EventCategory.INSUFFICIENT_EVIDENCE)
    evidence: dict[str, Any] = {
        "monitor_id": fused.monitor_id, "entity_id": fused.entity_id,
        "predicate": fused.predicate, "outcome": d.outcome.value, "reason": fused.reason,
        "sources": [s.to_dict() for s in fused.sources], "observation_id": fused.observation_id,
        "policy_version": fused.provenance.policy_version, "synthetic": fused.synthetic}
    return Event(category, fused.t_start, FUSED_CAMERA,
                 event_id=short_hash([node_id, fused.observation_id, d.outcome.value], 32),
                 cycle_id=fused.cycle_id, evidence=evidence,
                 subject=f"state:{fused.predicate}"[:128], track_id=fused.entity_id[:64],
                 observed_action=fused.monitor_id[:256])


@node("logic.fuse_evidence", stage=Stage.LOGIC, title="Cross-check cameras",
      params=FuseParams, state=lambda params: Fuser(params.fusion_policy()),
      inputs=(Port("observations", PortType.OBSERVATIONS, required=False, description=(
          "Observations of the same entities from the required cameras (after Same item on "
          "each camera). Runs every tick so waits end on time.")),),
      outputs=(Port("observations", PortType.OBSERVATIONS, description=(
          "One fused record per moment and entity (camera @fused), with every source's "
          "role.")),
               Port("events", PortType.EVENTS,
                    description="fusion_conflict / insufficient_evidence.")),
      view=_fuse_view)
def fuse_evidence(ctx: NodeContext, inputs: dict, params: FuseParams) -> dict:
    """Cross-checks one entity across cameras at the same moment.

    Observations are matched by the time of their frames (within Align), never by when the
    answer arrived; a group waits at most Max wait for the other cameras. The policy picks
    the value; a fused record keeps which cameras supported, contradicted, could not see,
    were missing or came too late. Conflicts and too little evidence are not values: they
    become events, and Confirm state does not count them.
    """
    fuser: Fuser = ctx.state
    fuser.node_id = ctx.node_id
    batch: ObservationBatch | None = inputs.get("observations")
    decisions = fuser.feed(ctx.tick_ts, list(batch.items) if batch else [])
    wanted = {FusionOutcome.CONFLICT: "conflict", FusionOutcome.INSUFFICIENT: "insufficient"}
    events = [_event(d, ctx.node_id) for d in decisions
              if wanted.get(d.outcome) in params.emit]
    return {"observations": ObservationBatch(tuple(d.fused for d in decisions)),
            "events": events}
