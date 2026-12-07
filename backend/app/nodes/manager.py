"""Event manager: the one standard output of a graph.

Gets every event the graph emitted this tick (no wires), finds the first policy rule
each one matches, saves matched events (or all of them) and raises an alert record for
``warn`` and ``alert`` rules. Policy logic lives in ``app.logic.policy``.
"""

import logging
import uuid
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.logic.policy import (
    MAX_RULES,
    RECORDED_LEVELS,
    Cooldowns,
    PolicyRule,
    Seen,
    first_match,
    group_key,
    render,
)
from app.platform.context import AlertDraft, AlertOp, NodeContext
from app.platform.registry import Port, SideEffect, Stage, node
from app.platform.types import Event, PortType

log = logging.getLogger(__name__)


class EventManagerParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rules: list[PolicyRule] = Field(default_factory=list, max_length=MAX_RULES, description=(
        "Checked in order; the first rule an event matches decides its level."),
        json_schema_extra={"x-widget": "policy_rules"})
    store_all: bool = Field(default=False, description=(
        "Also save events no rule matches. Off: only matched events are saved."))

    @field_validator("rules")
    @classmethod
    def _unique_names(cls, rules: list[PolicyRule]) -> list[PolicyRule]:
        names = [rule.name for rule in rules]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"rule names must be unique: {', '.join(duplicates)}")
        return rules


CLIP_FPS = 6.0  # frames per second taken for an alert's evidence clip
MAX_RETRY = 1_000  # alert-level events kept for the next tick when saving alerts failed

Pending = list[tuple[Event, PolicyRule]]


@dataclass(slots=True)
class ManagerState:
    cooldowns: Cooldowns = field(default_factory=Cooldowns)
    last_ts: float | None = None
    retry: Pending = field(default_factory=list)  # this source run's failed alerts
    # Failed alerts of source runs that have since restarted (a replay started again),
    # each with its own run's cooldowns, so runs never mix; oldest first.
    retry_old: list[tuple[Cooldowns, Pending]] = field(default_factory=list)
    raised: Seen = field(default_factory=Seen)  # (event id, rule) already raised


@node("result.event_manager", stage=Stage.RESULT, title="Event manager",
      params=EventManagerParams, side_effect=SideEffect.EXTERNAL,
      state=lambda params: ManagerState(), all_events=True,
      inputs=(Port("events", PortType.EVENTS, required=False,
                   description="Every event of the graph, filled in by the engine."),))
def event_manager(ctx: NodeContext, inputs: dict, params: EventManagerParams) -> dict:
    """Map every event of the graph to a level (alert, warn, info) and raise alerts."""
    state: ManagerState = ctx.state
    if state.last_ts is not None and ctx.tick_ts < state.last_ts:  # source restarted
        if state.retry:
            state.retry_old.append((state.cooldowns, state.retry))
            while sum(len(p) for _, p in state.retry_old) > MAX_RETRY:
                state.retry_old.pop(0)
        state.cooldowns, state.retry = Cooldowns(), []
    state.last_ts = ctx.tick_ts
    state.cooldowns.expire(ctx.tick_ts)
    events: list[Event] = inputs.get("events") or []
    matched = [(event, first_match(params.rules, event)) for event in events]
    keep = [event for event, rule in matched if rule is not None or params.store_all]
    fresh = [(event, rule) for event, rule in matched
             if rule is not None and rule.level in RECORDED_LEVELS]
    if not keep and not state.retry and not state.retry_old:
        return {}
    services = ctx.services
    if services.events is None:
        raise RuntimeError("no event store configured in this runtime")
    if services.alerts is None and (fresh or state.retry or state.retry_old):
        raise RuntimeError("no alert store configured in this runtime")
    # Facts first: an alert never points at an event that was not saved.
    services.events.write(keep, station_id=services.station_id,
                          deployment_revision=services.deployment_revision)
    # Alerts that failed to save last tick go first; their events are already saved.
    pending, state.retry = state.retry + fresh, []
    try:
        while state.retry_old:  # earlier runs first, each with its own cooldowns
            cooldowns, old = state.retry_old[0]
            _raise(ctx, old, cooldowns, state.raised)
            state.retry_old.pop(0)
        _raise(ctx, pending, state.cooldowns, state.raised)
    except Exception:
        # Nothing of the failed batch was saved; one bound for every run's retries.
        room = MAX_RETRY - sum(len(p) for _, p in state.retry_old)
        state.retry = pending[-room:] if room > 0 else []
        raise
    return {}


def _raise(ctx: NodeContext, pending: Pending, cooldowns: Cooldowns, raised: Seen) -> None:
    """Raise or add to alerts for ``pending``, oldest first, in one transaction; each
    (event, rule) once, ever (bounded). ``cooldowns`` changes only when the save succeeds."""
    unique = {(event.event_id, rule.name): (event, rule) for event, rule in pending
              if (event.event_id, rule.name) not in raised}
    items = sorted(unique.values(), key=lambda item: item[0].ts)
    if not items:
        return
    services = ctx.services
    assert services.alerts is not None
    batch = cooldowns.batch()
    ops: list[AlertOp] = []
    for event, rule in items:  # oldest first, so a repeat in the same tick merges too
        key = group_key(rule, event)
        target = batch.merge_target(key, event.ts, rule.cooldown_s)
        alert_id = target or uuid.uuid4().hex
        ops.append(AlertOp(AlertDraft(rule=rule.name, level=rule.level,
                                      message=render(rule, event), event=event,
                                      station_id=services.station_id,
                                      deployment_revision=services.deployment_revision),
                           alert_id, merge=target is not None, cooldown_s=rule.cooldown_s))
        batch.remember(key, alert_id, event.ts, rule.cooldown_s)
    finals = services.alerts.raise_alerts(ops)
    moved: dict[str, str] = {}
    spans: dict[str, tuple[float, float]] = {}
    for op, final in zip(ops, finals, strict=True):
        if final != op.alert_id:
            moved[op.alert_id] = final
            ts = op.draft.event.ts
            first, last = spans.get(final, (ts, ts))
            spans[final] = (min(first, ts), max(last, ts))
    batch.commit(moved, spans)
    for pair in unique:
        raised.add(pair)
    _clips(ctx, ops, finals)


def _clips(ctx: NodeContext, ops: list[AlertOp], finals: list[str]) -> None:
    """Hand the frames before each new ``alert``-level alert to the evidence writer. The
    alerts are saved already, so a clip that cannot be taken is only logged."""
    services = ctx.services
    if services.evidence is None:
        return
    taken: set[str] = set()
    for op, final in zip(ops, finals, strict=True):
        if op.draft.level != "alert" or (op.merge and final == op.alert_id) or final in taken:
            continue  # a repeat added to an alert that has its clip already
        taken.add(final)
        reader = services.frames.get(op.draft.event.camera_id)
        if reader is None:
            continue
        try:
            clip = reader.window(reader.max_seconds, end_ts=ctx.tick_ts, sample_fps=CLIP_FPS)
            if clip is not None:
                services.evidence.save(final, clip)
        except Exception:
            log.exception("evidence clip for alert %s not taken", final)
