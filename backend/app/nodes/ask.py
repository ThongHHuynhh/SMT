"""Yes/no state checks with a vision model, set up by a question (G5c).

``select.event_crops`` takes a picture when a chosen event happens (optionally a moment
later, and only part of the frame). ``inference.ask_image`` is the function block that
asks a vision model a question about each picture; it runs on a background worker, so a
slow answer never holds up the tick. ``logic.answer_events`` turns each answer into a
``state_checked`` event (yes, no or unsure against the expected answer) stamped at the
trigger time, or ``state_check_failed`` when no answer came.
"""

import logging
import math
import re
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from app.core.settings import get_settings
from app.models.cache import cached
from app.models.catalog import ModelEntry, default_catalog
from app.models.vlm import OLLAMA_QWEN3_VL_2B, ServerVision, TransformersQwen, VisionModel
from app.nodes.logic import FILTER_WIDGET, SafeName
from app.platform.context import NodeContext, NodeSkip
from app.platform.filters import EventFilter
from app.platform.model_calls import record_call, record_verdict
from app.platform.registry import AsyncPolicy, Port, Stage, node
from app.platform.types import (
    Answer,
    Box,
    Clip,
    Crop,
    Crops,
    Event,
    EventCategory,
    Points,
    PortType,
    Region,
    VerificationStatus,
)

log = logging.getLogger(__name__)

MAX_WAITING = 32  # triggers waiting for their delayed frame, per node
MAX_SEEN = 1024  # trigger ids remembered so a repeated event takes no second picture
TRACK_HISTORY_S = 15.0  # where each tracked object was, kept this long for pictures
MAX_TRACKS = 256  # tracks remembered at once; the longest unseen go first


# --- pictures at events -----------------------------------------------------------------


class EventCropsParams(BaseModel):
    where: EventFilter = Field(default=EventFilter(), json_schema_extra=FILTER_WIDGET,
                               description="Events that take a picture.")
    delay_s: float = Field(default=0.5, ge=0, le=10,
                           description="Seconds after the event to take the picture.")
    follow: Literal["region", "track"] = Field(default="region", description=(
        "region: the fixed part of the frame below. track: around the object or hand that "
        "caused the event, where it is at picture time (needs the Points input); the fixed "
        "region is used only while that track was never seen."))
    margin: float = Field(default=0.3, ge=0, le=3, description=(
        "track: space added around the object's box on each side, as a share of its size."))
    x: float = Field(default=0.0, ge=0, lt=1, description="Left edge, share of width.")
    y: float = Field(default=0.0, ge=0, lt=1, description="Top edge, share of height.")
    width: float = Field(default=1.0, gt=0, le=1, description=(
        "Share of width. track: also the picture width around a point without a box "
        "(a hand)."))
    height: float = Field(default=1.0, gt=0, le=1, description=(
        "Share of height. track: also the picture height around a point without a box."))
    max_side: int = Field(default=768, ge=64, le=1536,
                          description="Longest side of the picture in pixels.")
    frames: int = Field(default=1, ge=1, le=8, description=(
        "Pictures per event, spread over span_s, sent together so the model sees motion "
        "(e.g. was the lid closed). 1: one picture."))
    span_s: float = Field(default=1.0, gt=0, le=3, description=(
        "Seconds the pictures cover, from the event time plus delay_s; the camera window "
        "must be at least delay_s + span_s long."))

    @model_validator(mode="after")
    def _inside_frame(self) -> "EventCropsParams":
        if self.x + self.width > 1 + 1e-9 or self.y + self.height > 1 + 1e-9:
            raise ValueError("region must lie inside the frame")
        return self

    def wiring_problem(self, wired: set[str]) -> str | None:
        if self.follow == "track" and "points" not in wired:
            return "follow 'track' needs the points input wired (e.g. from Points from objects)"
        return None


# (ts, x, y, box) of one track; box None for points without one (hands)
Sighting = tuple[float, float, float, Box | None]
# A track is a subject and its id: both hands of one person share the person's id.
TrackKey = tuple[str, str]


@dataclass(slots=True)
class EventCropsState:
    waiting: list[Event] = field(default_factory=list)
    last_end: float | None = None
    seen: dict[str, None] = field(default_factory=dict)  # recent trigger ids, oldest first
    ready: list[Crop] = field(default_factory=list)  # taken, waiting for their turn to go out
    # follow 'track': recent sightings per (subject, track id), least recently seen first
    tracks: dict[TrackKey, deque[Sighting]] = field(default_factory=dict)


def remember_tracks(state: EventCropsState, points: Points | None, now: float) -> None:
    """Add this tick's sightings and forget those older than ``TRACK_HISTORY_S``."""
    for frame in points.frames if points else ():
        for point in frame.points:
            if point.track_id is None:
                continue
            key = (point.subject, point.track_id)
            history = state.tracks.pop(key, None) or deque()
            history.append((frame.ts, point.x, point.y, point.box))
            state.tracks[key] = history  # moved to the end: seen most recently
    for track_id in list(state.tracks):
        history = state.tracks[track_id]
        while history and history[0][0] < now - TRACK_HISTORY_S:
            history.popleft()
        if not history:
            del state.tracks[track_id]
    while len(state.tracks) > MAX_TRACKS:
        del state.tracks[next(iter(state.tracks))]


def track_region(history: deque[Sighting] | None, ts: float,
                 params: EventCropsParams) -> Region | None:
    """The part of the camera frame showing the track at ``ts``: its sighting nearest in
    time (the last one when it has left), its box plus ``margin`` or, for a point without a
    box, a ``width`` x ``height`` region centred on it; cut to the frame. None when the track
    was never seen."""
    if not history:
        return None
    _, x, y, box = min(history, key=lambda s: abs(s[0] - ts))
    if box is not None:
        x0, y0, x1, y1 = box
        dx, dy = (x1 - x0) * params.margin, (y1 - y0) * params.margin
        x0, y0, x1, y1 = x0 - dx, y0 - dy, x1 + dx, y1 + dy
    else:
        x0, y0 = x - params.width / 2, y - params.height / 2
        x1, y1 = x0 + params.width, y0 + params.height
    x0, y0, x1, y1 = max(x0, 0.0), max(y0, 0.0), min(x1, 1.0), min(y1, 1.0)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def cut(clip: Clip, index: int, region: Region, max_side: int) -> tuple[np.ndarray, Region]:
    """The part of frame ``index`` showing ``region`` of the camera frame, scaled down to
    ``max_side``; also returns the region actually shown (cut to what the clip holds)."""
    cx, cy, cw, ch = clip.region
    x0, y0 = max(region[0], cx), max(region[1], cy)
    x1, y1 = min(region[0] + region[2], cx + cw), min(region[1] + region[3], cy + ch)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("the picture region is outside the part of the frame this clip shows")
    frame = clip.frames[index]
    h, w = frame.shape[:2]
    px0 = min(max(round((x0 - cx) / cw * w), 0), w - 1)
    py0 = min(max(round((y0 - cy) / ch * h), 0), h - 1)
    px1 = min(max(round((x1 - cx) / cw * w), px0 + 1), w)
    py1 = min(max(round((y1 - cy) / ch * h), py0 + 1), h)
    image = frame[py0:py1, px0:px1]
    scale = min(1.0, max_side / max(image.shape[:2]))
    if scale < 1.0:
        image = cv2.resize(image, (max(1, round(image.shape[1] * scale)),
                                   max(1, round(image.shape[0] * scale))),
                           interpolation=cv2.INTER_AREA)
    shown = (cx + px0 / w * cw, cy + py0 / h * ch, (px1 - px0) / w * cw, (py1 - py0) / h * ch)
    # An own copy: a view would keep the whole clip alive while the picture waits for the model.
    return np.array(image, order="C", copy=True), shown


def _picture(node_id: str, clip: Clip, index: int, event: Event, state: EventCropsState,
             region: Region, params: EventCropsParams) -> tuple[np.ndarray, Region]:
    """Frame ``index`` cut to the fixed region, or (follow 'track') to where the event's
    track is at that frame's time; the fixed region when that track is unknown or outside
    the part of the frame the clip shows."""
    if params.follow == "track":
        history = (state.tracks.get((event.subject, event.track_id))
                   if event.subject and event.track_id else None)
        follow = track_region(history, float(clip.timestamps[index]), params)
        if follow is not None:
            try:
                return cut(clip, index, follow, params.max_side)
            except ValueError:
                pass  # outside the clip's part of the frame: the fixed region below
        log.warning("%s: track %r not seen in the clip; picture of the fixed region",
                    node_id, event.track_id)
    return cut(clip, index, region, params.max_side)


@node("select.event_crops", stage=Stage.PREPROCESS, title="Picture at event", hidden=True,
      params=EventCropsParams, state=lambda params: EventCropsState(),
      inputs=(Port("events", PortType.EVENTS, required=False,
                   description="Events that may take a picture."),
              Port("clip", PortType.CLIP),
              Port("points", PortType.POINTS, required=False, description=(
                  "follow 'track': where each tracked object or hand is, so the picture "
                  "follows the one that caused the event."))),
      outputs=(Port("crops", PortType.CROPS, description=(
          "One picture per matching event, at most one per tick (others wait their turn), "
          "so each gets the model's full timeout."),),))
def event_crops(ctx: NodeContext, inputs: dict, params: EventCropsParams) -> dict:
    """A picture of the camera (or part of it) when a matching event happens.

    With follow 'track' the picture is cut around the object (its box plus a margin) or
    hand that caused the event, at the picture's own time, so a mug leaving the station is
    shown wherever it went.

    The picture is the first frame at or after the event time plus ``delay_s``; the event
    waits for later ticks until that frame arrives. When that frame has already left the
    buffer, the oldest frame at hand is used and its time is kept with the picture. Pictures
    go out one per tick, oldest trigger first; up to 32 wait their turn, past that the
    newest are dropped with a warning in the log.
    """
    state: EventCropsState = ctx.state
    clip: Clip = inputs["clip"]
    if state.last_end is not None and clip.t_end < state.last_end:
        state.waiting = []  # the source restarted (a looping file, a reconnected camera)
        state.seen = {}
        state.ready = []
        state.tracks = {}
    state.last_end = clip.t_end
    if params.follow == "track":
        points: Points | None = inputs.get("points")
        if points is not None and points.camera_id != clip.camera_id:
            raise ValueError(f"points from camera {points.camera_id!r} but frames from "
                             f"{clip.camera_id!r}: wire points of the same camera")
        remember_tracks(state, points, clip.t_end)
    for event in inputs.get("events") or []:
        if params.where.matches(event) and event.event_id not in state.seen:
            state.seen[event.event_id] = None  # the same event twice takes one picture
            state.waiting.append(event)
    while len(state.seen) > MAX_SEEN:
        del state.seen[next(iter(state.seen))]
    if len(state.waiting) > MAX_WAITING:  # the newest go, as for pictures below
        state.waiting.sort(key=lambda e: e.ts)
        log.warning("%s: %d events dropped, more than %d were waiting for a picture",
                    ctx.node_id, len(state.waiting) - MAX_WAITING, MAX_WAITING)
        state.waiting = state.waiting[:MAX_WAITING]
    span = params.span_s if params.frames > 1 else 0.0
    due = [e for e in state.waiting if e.ts + params.delay_s + span <= clip.t_end]
    state.waiting = [e for e in state.waiting if e.ts + params.delay_s + span > clip.t_end]
    region = (params.x, params.y, params.width, params.height)
    for event in sorted(due, key=lambda e: e.ts):  # taken now, while the frames are at hand
        start = event.ts + params.delay_s
        times = [start + span * k / (params.frames - 1) if params.frames > 1 else start
                 for k in range(params.frames)]
        indices = [min(int(np.searchsorted(clip.timestamps, t, side="left")), len(clip) - 1)
                   for t in times]
        pictures = [_picture(ctx.node_id, clip, i, event, state, region, params)
                    for i in indices]
        image, shown = pictures[0]
        state.ready.append(Crop(event, float(clip.timestamps[indices[0]]), image, shown,
                                tuple(p[0] for p in pictures[1:])))
    state.ready.sort(key=lambda c: c.trigger.ts)  # oldest trigger first, also a late one
    if len(state.ready) > MAX_WAITING:  # the newest go: the oldest were promised first
        log.warning("%s: %d pictures dropped, more than %d were waiting to be asked about",
                    ctx.node_id, len(state.ready) - MAX_WAITING, MAX_WAITING)
        state.ready = state.ready[:MAX_WAITING]
    if not state.ready:
        raise NodeSkip("no picture due")
    return {"crops": Crops(clip.camera_id, (state.ready.pop(0),))}


# --- the vision model block --------------------------------------------------------------


class AskImageParams(BaseModel):
    model: str = default_catalog.model_field(
        "ask_image", "qwen3-vl-2b", "Vision model that answers the question about each picture.")
    question: str = Field(
        default="Are there glasses lying on the desk? Answer with one word: yes or no.",
        min_length=1, max_length=500,
        description="Asked about every picture. For a yes/no check, ask for one word.")
    timeout_s: float = Field(default=60.0, gt=0, le=600, description=(
        "Give up on a picture after this many seconds (the first one also loads the model). "
        "Picture at event sends one picture per tick, so each gets this time."))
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


def _in_process(params: AskImageParams) -> VisionModel:
    return cached(("vlm", "qwen3-vl-2b", params.device),
                  lambda: TransformersQwen(device=params.device))


def _server(params: AskImageParams) -> VisionModel:
    return ServerVision(base_url=get_settings().vlm_url, model=OLLAMA_QWEN3_VL_2B)


def _any_server(params: AskImageParams) -> VisionModel:
    settings = get_settings()
    return ServerVision(base_url=settings.vlm_url, model=settings.vlm_model)


_ASK_MODELS: tuple[tuple[str, str, Callable[[AskImageParams], VisionModel], str, str,
                         str, tuple[str, ...], str], ...] = (
    ("qwen3-vl-2b", "Qwen3-VL 2B, in process (Alibaba Qwen)", _in_process, "Apache-2.0",
     "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct (pinned revision)", "ml",
     ("torch", "transformers"), "about 4.4 GB GPU memory while loaded"),
    ("qwen3-vl-2b-ollama", "Qwen3-VL 2B via Ollama (Alibaba Qwen)", _server,
     "Apache-2.0 (model), MIT (Ollama)",
     "https://ollama.com/library/qwen3-vl, tag qwen3-vl:2b, at VI_VLM_URL", "", (),
     "needs Ollama running with `ollama pull qwen3-vl:2b`; loads on demand"),
    ("server", "Vision model on a server (VI_VLM_MODEL)", _any_server,
     "that of the chosen model", "any OpenAI-compatible server at VI_VLM_URL (Ollama, vLLM, "
     "LM Studio), model VI_VLM_MODEL", "", (),
     "the operator picks the model, e.g. Qwen3-VL 8B on a bigger GPU; default qwen3-vl:2b"),
)
for _id, _title, _build, _licence, _source, _extra, _requires, _notes in _ASK_MODELS:
    default_catalog.register(ModelEntry(
        id=_id, function="ask_image", title=_title, build=_build, licence=_licence,
        source=_source, extra=_extra, requires=_requires, notes=_notes,
        settings=("question", "timeout_s", "device")))


def _failed(ctx: NodeContext, inputs: dict, params: AskImageParams, reason: str) -> dict:
    crops: Crops | None = inputs.get("crops")
    return {"answers": [Answer(c.trigger, c.frame_ts, params.question, "", params.model, None,
                               reason) for c in (crops.items if crops else ())]}


@node("inference.ask_image", stage=Stage.INFERENCE, title="Ask about picture", hidden=True,
      params=AskImageParams, inputs=(Port("crops", PortType.CROPS),),
      outputs=(Port("answers", PortType.ANSWERS,
                    description="The model's answer per picture, or why there is none."),),
      asynchronous=AsyncPolicy(max_pending=4, timeout_s=60.0, on_failure=_failed),
      warmup=lambda params: default_catalog.get("ask_image", params.model).build(params))
def ask_image(ctx: NodeContext, inputs: dict, params: AskImageParams) -> dict:
    """Asks the chosen vision model the question about each picture, in the background.

    Answers come out in order a few seconds later; a crash, a timeout or a full queue gives
    an answer with the reason instead. Every model gives the same output, so changing Model
    keeps wires and settings.
    """
    crops: Crops = inputs["crops"]
    model = default_catalog.get("ask_image", params.model).build(params)
    answers = []
    for crop in crops.items:
        try:  # one failing picture does not lose the answers of the others
            reply = (model.ask(crop.image, params.question, params.timeout_s, crop.more)
                     if crop.more else model.ask(crop.image, params.question, params.timeout_s))
        except Exception as exc:  # noqa: BLE001 - reported in the answer, never silent
            log.warning("%s: no answer for the picture at %.2f s: %s", ctx.node_id,
                        crop.frame_ts, exc)
            error = f"{type(exc).__name__}: {exc}"[:500]
            call_id = record_call(ctx, camera_id=crops.camera_id, frame_ts=crop.frame_ts,
                                  prompt=params.question, images=(crop.image, *crop.more),
                                  model_id=params.model, error=error)
            answers.append(Answer(crop.trigger, crop.frame_ts, params.question, "",
                                  params.model, None, error, call_id=call_id))
            continue
        call_id = record_call(ctx, camera_id=crops.camera_id, frame_ts=crop.frame_ts,
                              prompt=params.question, images=(crop.image, *crop.more),
                              answer=reply.text, model_id=reply.model_id,
                              latency_s=reply.latency_s,
                              truncated=bool(getattr(reply, "truncated", False)))
        answers.append(Answer(crop.trigger, crop.frame_ts, params.question, reply.text,
                              reply.model_id, reply.latency_s, call_id=call_id))
    return {"answers": answers}


# --- answers to events -------------------------------------------------------------------

YES, NO = frozenset({"yes", "true"}), frozenset({"no", "false"})
NUMBER_WORDS = {w: i for i, w in enumerate(
    ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
     "eleven", "twelve"))}
AnswerKind = Literal["yes_no", "number", "choice", "text"]


def yes_no(text: str) -> Literal["yes", "no", "unsure"]:
    """The answer's first word read as yes or no; anything else is unsure."""
    words = re.findall(r"[a-z]+", text.lower())
    if words and words[0] in YES:
        return "yes"
    if words and words[0] in NO:
        return "no"
    return "unsure"


NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+")


def number_in(text: str) -> float | None:
    """The first number in the answer, in digits ("3", "2.5", "1,000", ".5") or a word up to
    twelve. A number written another way ("1,5") or too large is None (unsure)."""
    for token in re.findall(r"[-+]?[\w.,/]*\d[\w.,/]*|[a-z]+", text.lower()):
        token = token.rstrip(".,")
        if token in NUMBER_WORDS:
            return float(NUMBER_WORDS[token])
        if any(ch.isdigit() for ch in token):  # "1e3", "1/2", "3x" are not read as 1 or 3
            if not NUMBER.fullmatch(token) or len(token) > 30:
                return None
            value = float(token.replace(",", ""))
            return value if math.isfinite(value) else None
    return None


def choice_in(text: str, choices: list[str]) -> str | None:
    """The one choice named in the answer (whole words, any case); None for none or several.
    A choice found only inside a longer one ("blue" in "light blue") does not count."""
    lowered = text.lower()
    spans = [(m.start(), m.end(), c) for c in choices
             for m in re.finditer(rf"(?<![a-z0-9]){re.escape(c.lower())}(?![a-z0-9])", lowered)]
    named = {c for a, b, c in spans
             if not any(a2 <= a and b <= b2 and (a2, b2) != (a, b) for a2, b2, _ in spans)}
    return named.pop() if len(named) == 1 else None


class AnswerEventsParams(BaseModel):
    kind: AnswerKind = Field(default="yes_no", description=(
        "How to read the answer: yes/no, a number (e.g. how many are in the picture), one of "
        "Choices, or free text kept as is."))
    expected: Literal["yes", "no"] = Field(default="yes", description="yes/no: the answer "
                                                                      "that means all is well.")
    choices: list[str] = Field(default_factory=list, max_length=16,
                               description="choice: the answers to look for, e.g. red, blue.")
    good_choices: list[str] = Field(default_factory=list, max_length=16, description=(
        "choice: answers that mean all is well. Empty: no check, the choice is recorded."))
    min_value: float | None = Field(default=None, allow_inf_nan=False,
                                    description="number: lowest good value.")
    max_value: float | None = Field(default=None, allow_inf_nan=False,
                                    description="number: highest good value.")
    name: SafeName = Field(default="check", description="Action name in its events.")

    @field_validator("choices", "good_choices")
    @classmethod
    def _clean(cls, value: list[str]) -> list[str]:
        cleaned = [" ".join(v.split()) for v in value]
        if any(not v or len(v) > 60 or not v.isprintable() for v in cleaned):
            raise ValueError("each choice is 1-60 printable characters")
        if len({v.lower() for v in cleaned}) != len(cleaned):
            raise ValueError("choices must be different")
        return cleaned

    @model_validator(mode="after")
    def _consistent(self) -> "AnswerEventsParams":
        if self.kind == "choice" and not self.choices:
            raise ValueError("kind choice needs at least one choice")
        lowered = {c.lower() for c in self.choices}
        if any(c.lower() not in lowered for c in self.good_choices):
            raise ValueError("good choices must be among the choices")
        if (self.min_value is not None and self.max_value is not None
                and self.min_value > self.max_value):
            raise ValueError("min_value is above max_value")
        return self


def read_answer(text: str, params: AnswerEventsParams
                ) -> tuple[str | float | None, VerificationStatus, dict[str, Any]]:
    """(what the answer was read as, verification, extra evidence)."""
    if params.kind == "yes_no":
        answer = yes_no(text)
        if answer == "unsure":
            return None, VerificationStatus.UNKNOWN, {"expected": params.expected}
        ok = answer == params.expected
        return answer, (VerificationStatus.VERIFIED if ok else VerificationStatus.DEVIATION), {
            "expected": params.expected}
    if params.kind == "number":
        number = number_in(text)
        bounds = {"min_value": params.min_value, "max_value": params.max_value}
        if number is None:
            return None, VerificationStatus.UNKNOWN, bounds
        if params.min_value is None and params.max_value is None:
            return number, VerificationStatus.NOT_APPLICABLE, {"number": number}
        ok = ((params.min_value is None or number >= params.min_value)
              and (params.max_value is None or number <= params.max_value))
        return number, (VerificationStatus.VERIFIED if ok else VerificationStatus.DEVIATION), {
            "number": number, **bounds}
    if params.kind == "choice":
        choice = choice_in(text, params.choices)
        if choice is None:
            return None, VerificationStatus.UNKNOWN, {}
        if not params.good_choices:
            return choice, VerificationStatus.NOT_APPLICABLE, {}
        ok = choice.lower() in {c.lower() for c in params.good_choices}
        return choice, (VerificationStatus.VERIFIED if ok else VerificationStatus.DEVIATION), {
            "good_choices": params.good_choices}
    return text[:500], VerificationStatus.NOT_APPLICABLE, {}


def answer_reason(read_as: str | float | None, verification: VerificationStatus,
                  params: AnswerEventsParams) -> str:
    """Why ``read_answer`` decided so, in a few words (Results → Model calls)."""
    if params.kind == "yes_no":
        if read_as is None:
            return "first word is not yes or no"
        return f"answered {read_as}, expected {params.expected}"
    if params.kind == "number":
        if read_as is None:
            return "no number in the answer"
        if verification is VerificationStatus.NOT_APPLICABLE:
            return "no good range set"
        low = "-∞" if params.min_value is None else f"{params.min_value:g}"
        high = "∞" if params.max_value is None else f"{params.max_value:g}"
        where = "inside" if verification is VerificationStatus.VERIFIED else "outside"
        return f"{read_as:g} is {where} {low} to {high}"
    if params.kind == "choice":
        if read_as is None:
            return f"names none or several of: {', '.join(params.choices)}"
        if verification is VerificationStatus.NOT_APPLICABLE:
            return "no good choices set"
        good = "a good" if verification is VerificationStatus.VERIFIED else "not a good"
        return f"{read_as} is {good} choice"
    return "free text, not checked"


@node("logic.answer_events", stage=Stage.LOGIC, title="Check answers", hidden=True,
      params=AnswerEventsParams, inputs=(Port("answers", PortType.ANSWERS),),
      outputs=(Port("events", PortType.EVENTS,
                    description="state_checked per answer; state_check_failed when none."),))
def answer_events(ctx: NodeContext, inputs: dict, params: AnswerEventsParams) -> dict:
    """Turns answers into events at the time of the event that took the picture.

    Reads each answer as yes/no, a number, one of a list or free text (Kind). With a check
    set (expected answer, good range, good choices) ``state_checked`` is verified or a
    deviation; an answer that cannot be read is unknown. A number is kept in the evidence
    as ``number``, so a metric can sum or average it. The question, answer, model and
    timing are in the event's evidence.
    """
    events = []
    for a in inputs.get("answers") or []:
        t = a.trigger
        evidence: dict[str, Any] = {"question": a.question, "model": a.model_id,
                                    "frame_ts": round(a.frame_ts, 3),
                                    "trigger_event_id": t.event_id,
                                    "trigger_category": t.category.value}
        if a.error is not None:
            category, verification = EventCategory.STATE_CHECK_FAILED, VerificationStatus.UNKNOWN
            evidence["error"] = a.error[:500]
            record_verdict(ctx, a.call_id, verdict="failed", value=None, reason=a.error)
        else:
            read_as, verification, extra = read_answer(a.text, params)
            record_verdict(ctx, a.call_id, verdict=verification.value, value=read_as,
                           reason=answer_reason(read_as, verification, params))
            category = EventCategory.STATE_CHECKED
            evidence.update({"answer": a.text[:500], "kind": params.kind, "read_as": read_as,
                             "latency_s": None if a.latency_s is None
                             else round(a.latency_s, 3), **extra})
        events.append(Event(category, t.ts, t.camera_id, verification=verification,
                            observed_action=params.name, model_version=a.model_id[:64],
                            evidence=evidence, subject=t.subject, track_id=t.track_id,
                            zone_id=t.zone_id, call_ids=(a.call_id,) if a.call_id else ()))
    return {"events": events}
