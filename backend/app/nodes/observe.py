"""Typed VLM observations (plan: docs/vlm-fusion-plan.md).

``select.evidence_window`` cuts frames of a region or tracked object (on an event, or every
N seconds) and records exactly which frames and regions, of which camera and source
session, for which monitor and entity. ``inference.observe`` asks the chosen vision model
one focused question per evidence item, in the background. ``logic.validate_observations``
reads each answer strictly: a typed value, or invalid / unobservable / failed with the
reason. ``logic.answers_to_observations`` turns the older Ask about picture answers into
observations, so existing graphs can feed the new state nodes. ``input.observations``
replays recorded observations (``vi replay-observations``).

The application supplies every id, time and version; the model is never asked for
timestamps, ids or confidence.
"""

import logging
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from app.logic.validate import DEFAULT_UNOBSERVABLE, read
from app.models.catalog import default_catalog
from app.models.vlm_tasks import Reading, parse, task_from_dict, task_version
from app.nodes.ask import (
    Sighting,
    TrackKey,
    cut,
    remember_tracks,
    track_region,
)
from app.nodes.logic import FILTER_WIDGET, SafeName
from app.platform.context import NodeContext, NodeSkip
from app.platform.filters import EventFilter
from app.platform.model_calls import record_call, record_verdict
from app.platform.observations import (
    MAX_PROMPT,
    MAX_TEXT,
    NO_ACTION,
    EvidenceBatch,
    EvidenceItem,
    FrameRef,
    Observation,
    ObservationBatch,
    Prediction,
    PredictionBatch,
    Provenance,
    Validity,
    ValueType,
    evidence_id,
    inspection_id_for,
    new_id,
    policy_version,
    short_hash,
)
from app.platform.registry import AsyncPolicy, Port, Stage, node
from app.platform.types import FULL_FRAME, Answer, Clip, Event, Points, PortType, Region

log = logging.getLogger(__name__)

MAX_WAITING = 32  # triggers waiting for their frames, per node
MAX_READY = 32  # evidence items waiting to go out, per node
MAX_SEEN = 1024  # trigger ids remembered so a repeated event takes no second picture
PROMPT_TEMPLATE = 1  # bump when the instruction wording below changes


# --- evidence ------------------------------------------------------------------------------


class EvidenceParams(BaseModel):
    monitor_id: SafeName = Field(default="monitor", description=(
        "Name of the monitor this evidence belongs to; states and events carry it."))
    trigger: Literal["event", "interval"] = Field(default="event", description=(
        "event: when a matching event happens. interval: every Every seconds (live checks; "
        "a newer picture replaces one still waiting)."))
    where: EventFilter = Field(default=EventFilter(), json_schema_extra=FILTER_WIDGET,
                               description="event: events that take evidence.")
    every_s: float = Field(default=2.0, ge=0.2, le=3600,
                           description="interval: seconds between pieces of evidence.")
    entity: Literal["fixed", "track", "zone"] = Field(default="fixed", description=(
        "Which item the evidence is about. fixed: always Entity. track: the event's object "
        "(subject#track). zone: the event's zone. interval needs fixed."))
    entity_id: SafeName = Field(default="item", description=(
        "fixed: the item's name; track / zone: a prefix (Entity:track or Entity:zone)."))
    delay_s: float = Field(default=0.5, ge=0, le=10,
                           description="event: seconds after the event to take the first frame.")
    frames: int = Field(default=1, ge=1, le=8,
                        description="Frames per piece of evidence, spread over Span.")
    span_s: float = Field(default=1.0, gt=0, le=3, description="Seconds the frames cover.")
    follow: Literal["region", "track"] = Field(default="region", description=(
        "region: the fixed part of the frame below. track: around the event's object at "
        "each frame's time (needs Points)."))
    margin: float = Field(default=0.3, ge=0, le=3,
                          description="track: space around the object's box, share of its size.")
    x: float = Field(default=0.0, ge=0, lt=1, description="Left edge, share of width.")
    y: float = Field(default=0.0, ge=0, lt=1, description="Top edge, share of height.")
    width: float = Field(default=1.0, gt=0, le=1, description="Share of width.")
    height: float = Field(default=1.0, gt=0, le=1, description="Share of height.")
    max_side: int = Field(default=768, ge=64, le=1536,
                          description="Longest side of each picture in pixels.")

    @model_validator(mode="after")
    def _consistent(self) -> "EvidenceParams":
        if self.x + self.width > 1 + 1e-9 or self.y + self.height > 1 + 1e-9:
            raise ValueError("region must lie inside the frame")
        if self.trigger == "interval" and (self.entity != "fixed" or self.follow != "region"):
            raise ValueError("interval evidence needs entity 'fixed' and follow 'region'")
        return self

    def wiring_problem(self, wired: set[str]) -> str | None:
        if self.follow == "track" and "points" not in wired:
            return "follow 'track' needs the points input wired (e.g. from Points from objects)"
        if self.trigger == "event" and "events" not in wired:
            return "trigger 'event' needs the events input wired"
        return None


@dataclass(slots=True)
class EvidenceState:
    waiting: list[Event] = field(default_factory=list)
    ready: list[EvidenceItem] = field(default_factory=list)
    seen: dict[str, None] = field(default_factory=dict)
    tracks: dict[TrackKey, deque[Sighting]] = field(default_factory=dict)
    last_end: float | None = None
    session: str | None = None
    next_due: float | None = None
    dropped: int = 0  # evidence dropped (queue full or replaced by newer), since start


def _entity(params: EvidenceParams, event: Event | None) -> str:
    if params.entity == "track" and event is not None and event.track_id:
        return f"{params.entity_id}:{event.subject or 'track'}#{event.track_id}"[:128]
    if params.entity == "zone" and event is not None and event.zone_id:
        return f"{params.entity_id}:{event.zone_id}"[:128]
    return params.entity_id


def _take(ctx: NodeContext, clip: Clip, state: EvidenceState, params: EvidenceParams,
          start: float, event: Event | None) -> EvidenceItem:
    span = params.span_s if params.frames > 1 else 0.0
    times = [start + span * k / (params.frames - 1) if params.frames > 1 else start
             for k in range(params.frames)]
    indices = [min(int(np.searchsorted(clip.timestamps, t, side="left")), len(clip) - 1)
               for t in times]
    region: Region = (params.x, params.y, params.width, params.height)
    images, refs = [], []
    for index in indices:
        ts = float(clip.timestamps[index])
        shown_region = region
        if params.follow == "track" and event is not None and event.subject and event.track_id:
            follow = track_region(state.tracks.get((event.subject, event.track_id)), ts,
                                  params)  # type: ignore[arg-type]
            if follow is not None:
                shown_region = follow
        try:
            image, shown = cut(clip, index, shown_region, params.max_side)
        except ValueError:  # the followed region lies outside this clip's part of the frame
            image, shown = cut(clip, index, region, params.max_side)
        images.append(image)
        refs.append(FrameRef(clip.camera_id, clip.session, ts, shown))
    steps = np.diff(clip.timestamps)
    uncertainty = float(np.median(steps)) / 2 if len(steps) else 0.0
    services = ctx.services
    return EvidenceItem(
        evidence_id=evidence_id(refs), request_id=new_id(), monitor_id=params.monitor_id,
        station_id=services.station_id, entity_id=_entity(params, event),
        camera_id=clip.camera_id, source_session=clip.session, frames=tuple(refs),
        t_start=refs[0].ts, t_end=refs[-1].ts, uncertainty_s=round(uncertainty, 4),
        cycle_id=event.cycle_id if event else None,
        inspection_id=((event.evidence.get("inspection_id") or inspection_id_for(event.event_id))
                       if event else None),
        trigger_event_id=event.event_id if event else None,
        provenance=Provenance(node_id=ctx.node_id, graph_hash=services.graph_hash,
                              deployment_revision=services.deployment_revision,
                              pack=services.node_packs.get(ctx.node_id),
                              policy_version=policy_version(params)),
        images=tuple(images), trigger=event)


@node("select.evidence_window", stage=Stage.PREPROCESS, title="Evidence window",
      params=EvidenceParams, state=lambda params: EvidenceState(),
      inputs=(Port("events", PortType.EVENTS, required=False,
                   description="event: events that take evidence."),
              Port("clip", PortType.CLIP),
              Port("points", PortType.POINTS, required=False,
                   description="follow 'track': where each tracked object is.")),
      outputs=(Port("evidence", PortType.EVIDENCE, description=(
          "One piece of evidence per tick at most (others wait their turn, newest dropped "
          "past 32), with camera, session, frame times and regions.")),))
def evidence_window(ctx: NodeContext, inputs: dict, params: EvidenceParams) -> dict:
    """Frames of a region or a tracked object for a vision-model question, with lineage.

    event: the first frame at or after the event time plus Delay, waiting for later ticks
    until it arrives. interval: the newest frames every Every seconds; a newer piece
    replaces one not yet sent, so a slow model always gets the latest picture. Each piece
    names its monitor, entity (fixed, the event's track or zone), cycle and inspection, and
    every frame's camera, source session, time and the region actually cut.
    """
    state: EvidenceState = ctx.state
    clip: Clip = inputs["clip"]
    if (state.last_end is not None and clip.t_end < state.last_end) or \
            (state.session is not None and clip.session != state.session):
        # the source restarted or reconnected: nothing taken before it may be used
        dropped = len(state.waiting) + len(state.ready)
        if dropped:
            log.info("%s: source restarted, %d pending pieces of evidence dropped",
                     ctx.node_id, dropped)
        state.waiting, state.ready, state.seen, state.tracks = [], [], {}, {}
        state.next_due = None
        state.dropped += dropped
    state.last_end, state.session = clip.t_end, clip.session
    if params.follow == "track":
        points: Points | None = inputs.get("points")
        if points is not None and points.camera_id != clip.camera_id:
            raise ValueError(f"points from camera {points.camera_id!r} but frames from "
                             f"{clip.camera_id!r}: wire points of the same camera")
        remember_tracks(state, points, clip.t_end)  # type: ignore[arg-type]
    span = params.span_s if params.frames > 1 else 0.0
    if params.trigger == "interval":
        if state.next_due is None or clip.t_end >= state.next_due:
            start = max(clip.t_start, clip.t_end - span)
            if state.ready:
                state.dropped += len(state.ready)  # replaced by a newer picture
            state.ready = [_take(ctx, clip, state, params, start, None)]
            state.next_due = clip.t_end + params.every_s
    else:
        for event in inputs.get("events") or []:
            if params.where.matches(event) and event.event_id not in state.seen:
                state.seen[event.event_id] = None
                state.waiting.append(event)
        while len(state.seen) > MAX_SEEN:
            del state.seen[next(iter(state.seen))]
        state.waiting.sort(key=lambda e: e.ts)
        if len(state.waiting) > MAX_WAITING:
            extra = len(state.waiting) - MAX_WAITING
            log.warning("%s: %d events dropped, more than %d waiting", ctx.node_id, extra,
                        MAX_WAITING)
            state.waiting = state.waiting[:MAX_WAITING]
            state.dropped += extra
        due = [e for e in state.waiting if e.ts + params.delay_s + span <= clip.t_end]
        state.waiting = [e for e in state.waiting if e.ts + params.delay_s + span > clip.t_end]
        for event in due:
            state.ready.append(_take(ctx, clip, state, params, event.ts + params.delay_s, event))
        state.ready.sort(key=lambda item: item.t_start)
        if len(state.ready) > MAX_READY:
            extra = len(state.ready) - MAX_READY
            log.warning("%s: %d pieces of evidence dropped, more than %d waiting",
                        ctx.node_id, extra, MAX_READY)
            state.ready = state.ready[:MAX_READY]
            state.dropped += extra
    if not state.ready:
        raise NodeSkip("no evidence due")
    return {"evidence": EvidenceBatch((state.ready.pop(0),))}


# --- the vision model block ------------------------------------------------------------------

AnswerType = Literal["yes_no", "choice", "number"]
VALUE_TYPES: dict[str, ValueType] = {"yes_no": ValueType.BOOL, "choice": ValueType.CHOICE,
                                     "number": ValueType.NUMBER}


class ObserveParams(BaseModel):
    model: str = default_catalog.model_field(
        "ask_image", "qwen3-vl-2b", "Vision model that answers the question.")
    predicate: SafeName = Field(default="state", description=(
        "Short name of what is asked, e.g. lid_closed; states are kept per predicate."))
    question: str = Field(default="Is the lid of the item closed?", min_length=1,
                          max_length=300, description=(
                              "One focused question. The answer format is added for you."))
    answer_type: AnswerType = Field(default="yes_no",
                                    description="yes/no, one of Choices, or a number.")
    choices: list[str] = Field(default_factory=list, max_length=12,
                               json_schema_extra={"x-widget": "list"},
                               description="choice: the allowed answers.")
    timeout_s: float = Field(default=60.0, gt=0, le=600, description=(
        "Give up on a piece of evidence after this many seconds (the first also loads the "
        "model)."))
    device: Literal["auto", "cuda", "cpu"] = Field(
        default="auto", description="In-process models only; auto uses the GPU if present.")

    @field_validator("model")
    @classmethod
    def _known_model(cls, value: str) -> str:
        return default_catalog.check("ask_image", value)

    @field_validator("question")
    @classmethod
    def _printable(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value or not value.isprintable():
            raise ValueError("the question must be printable text")
        return value

    @field_validator("choices")
    @classmethod
    def _clean(cls, value: list[str]) -> list[str]:
        cleaned = [" ".join(v.split()) for v in value]
        if any(not v or len(v) > 40 or not v.isprintable() or "|" in v for v in cleaned):
            raise ValueError("each choice is 1-40 printable characters without |")
        if len({v.lower() for v in cleaned}) != len(cleaned):
            raise ValueError("choices must be different")
        return cleaned

    @model_validator(mode="after")
    def _choices_for_choice(self) -> "ObserveParams":
        if self.answer_type == "choice" and len(self.choices) < 2:
            raise ValueError("answer type choice needs at least two choices")
        return self


def prompt_for(params: ObserveParams) -> str:
    """The question plus the answer format. Never asks for times, ids or confidence."""
    if params.answer_type == "yes_no":
        form = "Answer with one word: yes or no."
    elif params.answer_type == "choice":
        form = "Answer with exactly one of: " + ", ".join(params.choices) + "."
    else:
        form = "Answer with one number only."
    return f"{params.question} {form} If you cannot see it, answer: unknown."


def answer_schema(params: ObserveParams) -> str:
    if params.answer_type == "choice":
        return f"choice:{'|'.join(params.choices)}@1"
    return f"{params.answer_type}@1"


def prompt_version(params: ObserveParams) -> str:
    return short_hash([PROMPT_TEMPLATE, prompt_for(params)])


def _prediction(item: EvidenceItem, params: ObserveParams, text: str, model_id: str,
                latency: float | None, completed: float, error: str | None,
                call_id: str = "") -> Prediction:
    return Prediction(request_id=item.request_id, evidence=item.without_images(),
                      predicate=params.predicate, value_type=VALUE_TYPES[params.answer_type],
                      raw_text=text[:MAX_TEXT], model_id=model_id[:128],
                      prompt_version=prompt_version(params), answer_schema=answer_schema(params),
                      latency_s=latency, completed_ts=completed,
                      error=None if error is None else error[:MAX_TEXT],
                      choices=tuple(params.choices), call_id=call_id)


def _observe_failed(ctx: NodeContext, inputs: dict, params: ObserveParams, reason: str) -> dict:
    batch: EvidenceBatch | None = inputs.get("evidence")
    return {"predictions": PredictionBatch(tuple(
        _prediction(item, params, "", params.model, None, ctx.tick_ts, reason)
        for item in (batch.items if batch else ())))}


@node("inference.observe", stage=Stage.INFERENCE, title="Observe",
      params=ObserveParams, inputs=(Port("evidence", PortType.EVIDENCE),),
      outputs=(Port("predictions", PortType.PREDICTIONS, description=(
          "The model's raw answer per piece of evidence, or why there is none.")),),
      asynchronous=AsyncPolicy(max_pending=4, timeout_s=60.0, on_failure=_observe_failed),
      warmup=lambda params: default_catalog.get("ask_image", params.model).build(params))
def observe(ctx: NodeContext, inputs: dict, params: ObserveParams) -> dict:
    """Asks the chosen vision model one focused question per piece of evidence.

    Runs in the background: answers come out in order a few seconds later. The answer
    format (yes/no, a choice, a number, or "unknown" when it cannot see) is added to the
    question; the model is never asked for times, ids or confidence. A crash, a timeout or
    a full queue gives a prediction with the reason instead of an answer.
    """
    batch: EvidenceBatch = inputs["evidence"]
    model = default_catalog.get("ask_image", params.model).build(params)
    prompt = prompt_for(params)
    out = []
    for item in batch.items:
        started = time.monotonic()
        try:
            if not item.images:
                raise ValueError("evidence without pictures")
            reply = model.ask(item.images[0], prompt, params.timeout_s, item.images[1:]) \
                if len(item.images) > 1 else model.ask(item.images[0], prompt, params.timeout_s)
        except Exception as exc:  # noqa: BLE001 - reported in the prediction, never silent
            log.warning("%s: no answer for evidence %s: %s", ctx.node_id, item.evidence_id, exc)
            error = f"{type(exc).__name__}: {exc}"
            call_id = record_call(ctx, camera_id=item.camera_id, frame_ts=item.t_end,
                                  prompt=prompt, images=item.images, model_id=params.model,
                                  error=error) if item.images else ""
            out.append(_prediction(item, params, "", params.model, None,
                                   ctx.tick_ts + time.monotonic() - started, error, call_id))
            continue
        call_id = record_call(ctx, camera_id=item.camera_id, frame_ts=item.t_end, prompt=prompt,
                              images=item.images, answer=reply.text, model_id=reply.model_id,
                              latency_s=reply.latency_s,
                              truncated=bool(getattr(reply, "truncated", False)))
        # completion on the evidence clock: submission tick + time the job ran
        out.append(_prediction(item, params, reply.text, reply.model_id, reply.latency_s,
                               ctx.tick_ts + time.monotonic() - started, None, call_id))
    return {"predictions": PredictionBatch(tuple(out))}


# --- validation -----------------------------------------------------------------------------


class ValidateParams(BaseModel):
    strict: bool = Field(default=True, description=(
        "Accept only an answer that is exactly an allowed word or number. Off: the first "
        "yes/no word, first number or the one choice named (older Check answers rules)."))
    unobservable: list[str] = Field(default_factory=lambda: list(DEFAULT_UNOBSERVABLE),
                                    max_length=24,
                                    json_schema_extra={"x-widget": "list"}, description=(
                                        "Answers meaning the model could not see it."))


def _task_observations(p: Prediction, params: ValidateParams,
                       ctx: NodeContext) -> list[Observation]:
    """A task block's answer read against its task: actions give one observation per
    candidate, times and frames taken from the pictures it cites."""
    ev = p.evidence
    task = task_from_dict({k: v for k, v in (p.task_spec or {}).items() if k != "version"})
    version = str((p.task_spec or {}).get("version") or task_version(task))
    if p.error is not None:
        readings = [Reading(Validity.FAILED, None, p.error)]
    elif p.truncated:
        readings = [Reading(Validity.INVALID, None, "answer cut off at the token limit")]
    else:
        readings = parse(task, p.raw_text, len(ev.frames))
    provenance = replace(ev.provenance, node_id=ctx.node_id, model_id=p.model_id,
                         prompt_version=p.prompt_version, answer_schema=p.answer_schema,
                         policy_version=policy_version(params), task_version=version)
    window = ev.frames[ev.context_frames:] or ev.frames
    out = []
    for k, r in enumerate(readings):
        cited = tuple(ev.frames[n - 1] for n in r.pictures if 0 < n <= len(ev.frames))
        # actions keep only the frames the model cited (none: the window's span, no frames),
        # so frames shared between windows really are the same seen frames
        frames = cited if p.value_type is ValueType.ACTION else window
        span = cited or window
        t0 = min((f.ts for f in span), default=ev.t_start)
        t1 = max((f.ts for f in span), default=ev.t_end)
        record_verdict(ctx, p.call_id, verdict=r.validity.value, value=r.value,
                       reason=r.reason)
        out.append(Observation(
            observation_id=short_hash([p.request_id, p.predicate, k], 32),
            request_id=p.request_id, monitor_id=ev.monitor_id, station_id=ev.station_id,
            entity_id=ev.entity_id, camera_id=ev.camera_id, source_session=ev.source_session,
            predicate=p.predicate, value=r.value, value_type=p.value_type,
            validity=r.validity, t_start=t0, t_end=t1, completed_ts=p.completed_ts,
            clock=ev.clock, uncertainty_s=ev.uncertainty_s, reason=r.reason[:MAX_TEXT],
            cycle_id=ev.cycle_id, inspection_id=ev.inspection_id,
            trigger_event_id=ev.trigger_event_id, evidence_ids=(ev.evidence_id,),
            frames=frames, provenance=provenance,
            phase=r.phase if r.validity is Validity.VALID and p.value_type is ValueType.ACTION
            and r.value != NO_ACTION else None,
            window_id=ev.window_id, prompt=p.prompt_text[:MAX_PROMPT],
            raw=p.raw_text[:MAX_TEXT], call_id=p.call_id))
    return out


def _observation(p: Prediction, params: ValidateParams, ctx: NodeContext) -> Observation:
    ev = p.evidence
    if p.error is not None:
        validity, value, reason = Validity.FAILED, None, p.error
    else:
        reading = read(p.raw_text, p.value_type, choices=p.choices, strict=params.strict,
                       unobservable=tuple(params.unobservable))
        validity, value, reason = reading.validity, reading.value, reading.reason
    record_verdict(ctx, p.call_id, verdict=validity.value, value=value, reason=reason)
    provenance = replace(ev.provenance, node_id=ctx.node_id, model_id=p.model_id,
                         prompt_version=p.prompt_version, answer_schema=p.answer_schema,
                         policy_version=policy_version(params))
    return Observation(
        observation_id=new_id(), request_id=p.request_id, monitor_id=ev.monitor_id,
        station_id=ev.station_id, entity_id=ev.entity_id, camera_id=ev.camera_id,
        source_session=ev.source_session, predicate=p.predicate, value=value,
        value_type=p.value_type, validity=validity, t_start=ev.t_start, t_end=ev.t_end,
        completed_ts=p.completed_ts, clock=ev.clock, uncertainty_s=ev.uncertainty_s,
        reason=reason[:MAX_TEXT], cycle_id=ev.cycle_id, inspection_id=ev.inspection_id,
        trigger_event_id=ev.trigger_event_id, evidence_ids=(ev.evidence_id,),
        frames=ev.frames, provenance=provenance, window_id=ev.window_id,
        prompt=p.prompt_text[:MAX_PROMPT], raw=p.raw_text[:MAX_TEXT], call_id=p.call_id)


@node("logic.validate_observations", stage=Stage.LOGIC, title="Validate answers",
      params=ValidateParams, inputs=(Port("predictions", PortType.PREDICTIONS),),
      outputs=(Port("observations", PortType.OBSERVATIONS, description=(
          "One observation per answer: a typed value, or invalid / unobservable / failed "
          "with the reason.")),))
def validate_observations(ctx: NodeContext, inputs: dict, params: ValidateParams) -> dict:
    """Reads each answer against its question's answer type.

    A valid answer becomes a typed value (yes/no, a choice, a number). An answer that does
    not fit (cut off, extra words, a choice not offered) is invalid; "unknown" or "cannot
    see" is unobservable; no answer (timeout, crash, full queue) is failed. None of those is
    false. The observation keeps the evidence's ids, frames and times.
    """
    batch: PredictionBatch = inputs["predictions"]
    out: list[Observation] = []
    for p in batch.items:
        if p.task_spec is not None:
            out.extend(_task_observations(p, params, ctx))
        else:
            out.append(_observation(p, params, ctx))
    return {"observations": ObservationBatch(tuple(out))}


# --- adapter from Ask about picture ----------------------------------------------------------


class AnswersToObservationsParams(BaseModel):
    monitor_id: SafeName = Field(default="monitor", description="Monitor name.")
    predicate: SafeName = Field(default="state", description="What was asked, e.g. lid_closed.")
    answer_type: AnswerType = Field(default="yes_no", description="How to read the answers.")
    choices: list[str] = Field(default_factory=list, max_length=12,
                               json_schema_extra={"x-widget": "list"},
                               description="choice: the allowed answers.")
    entity: Literal["fixed", "track", "zone"] = Field(
        default="fixed", description="Which item: fixed name, the trigger's track or zone.")
    entity_id: SafeName = Field(default="item", description="fixed: name; else a prefix.")
    strict: bool = Field(default=False, description=(
        "Off (default): read like Check answers (first word, first number). On: exact."))

    @model_validator(mode="after")
    def _choices_for_choice(self) -> "AnswersToObservationsParams":
        if self.answer_type == "choice" and len(self.choices) < 2:
            raise ValueError("answer type choice needs at least two choices")
        return self


@node("logic.answers_to_observations", stage=Stage.LOGIC, title="Answers to observations",
      params=AnswersToObservationsParams, inputs=(Port("answers", PortType.ANSWERS),),
      outputs=(Port("observations", PortType.OBSERVATIONS),))
def answers_to_observations(ctx: NodeContext, inputs: dict,
                            params: AnswersToObservationsParams) -> dict:
    """Turns Ask about picture answers into observations, for graphs built before Observe.

    The picture's region was not recorded by Ask about picture, so frames show the whole
    camera frame and the interval is the picture's time. The Check answers node beside it
    keeps working unchanged.
    """
    value_type = VALUE_TYPES[params.answer_type]
    out = []
    answers: list[Answer] = inputs.get("answers") or []
    for a in answers:
        t = a.trigger
        frame = FrameRef(t.camera_id, "", a.frame_ts, FULL_FRAME)
        if a.error is not None:
            validity, value, reason = Validity.FAILED, None, a.error
        else:
            reading = read(a.text, value_type, choices=tuple(params.choices),
                           strict=params.strict)
            validity, value, reason = reading.validity, reading.value, reading.reason
        record_verdict(ctx, a.call_id, verdict=validity.value, value=value, reason=reason)
        evidence = EvidenceParams(entity=params.entity, entity_id=params.entity_id,
                                  trigger="event")
        out.append(Observation(
            observation_id=new_id(), request_id=t.event_id, monitor_id=params.monitor_id,
            station_id=ctx.services.station_id, entity_id=_entity(evidence, t),
            camera_id=t.camera_id, source_session="", predicate=params.predicate,
            value=value, value_type=value_type, validity=validity, t_start=a.frame_ts,
            t_end=a.frame_ts, completed_ts=a.frame_ts + (a.latency_s or 0.0),
            reason=reason[:MAX_TEXT], cycle_id=t.cycle_id, trigger_event_id=t.event_id,
            evidence_ids=(evidence_id([frame]),), frames=(frame,),
            provenance=Provenance(node_id=ctx.node_id, graph_hash=ctx.services.graph_hash,
                                  deployment_revision=ctx.services.deployment_revision,
                                  model_id=a.model_id[:128],
                                  prompt_version=short_hash([a.question]),
                                  answer_schema=f"{params.answer_type}@1",
                                  policy_version=policy_version(params)),
            call_id=a.call_id))
    return {"observations": ObservationBatch(tuple(out))}


# --- replay ---------------------------------------------------------------------------------


class RecordedObservationsParams(BaseModel):
    cameras: list[str] = Field(default_factory=list, max_length=16,
                               json_schema_extra={"x-widget": "list"}, description=(
        "Only observations of these cameras (fused records: @fused). Empty: all."))


@node("input.observations", stage=Stage.INPUT, title="Recorded observations",
      params=RecordedObservationsParams,
      outputs=(Port("observations", PortType.OBSERVATIONS, description=(
          "Observations whose answer was ready by this tick, oldest first; empty when "
          "none.")),))
def recorded_observations(ctx: NodeContext, inputs: dict,
                          params: RecordedObservationsParams) -> dict:
    """Observations from a recorded file, each at the time its answer was ready.

    Only in a replay (``vi replay-observations``); a live or video run has no recorded
    observations and fails with a message. A file marked synthetic is a test fixture: its
    results never count as a model's.
    """
    reader = ctx.services.observations
    if reader is None:
        raise RuntimeError("no recorded observations here: run the graph with "
                           "`vi replay-observations <file> --graph <graph>`")
    items = tuple(o for o in reader.due(ctx.node_id, ctx.tick_ts)
                  if not params.cameras or o.camera_id in params.cameras)
    return {"observations": ObservationBatch(items)}
