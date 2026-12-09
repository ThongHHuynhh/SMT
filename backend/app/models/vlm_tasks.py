"""Versioned vision-model tasks: one definition -> prompt, answer format and strict reading.

Four task kinds share one implementation (prompt building, model call, strict parsing):

- ``condition``: a condition definition -> true / false / unknown
- ``state``: allowed states with definitions -> one state / unknown
- ``action``: action definitions, completion criteria, exclusions, ambiguity rule -> zero or
  more action candidates, each with a phase and the picture numbers that show it
- ``measure``: a quantity with unit and bounds -> a number / unknown

The answer format is fixed per kind (the "standard output contract"); names, definitions
and examples are free. The model is never asked for times, ids, occurrence ids or
confidence: action answers cite picture numbers, which the application maps to frame ids
and capture times. ``task_version`` changes whenever anything that shapes the prompt or
the reading changes, so every observation can be traced to the exact task.
"""

import json
import re
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.core.names import check_safe_name
from app.logic.validate import NUMBER_WORDS, normalise, read
from app.platform.observations import NO_ACTION, PHASES, Validity, Value, ValueType, short_hash

TEMPLATE = 1  # bump when the wording below changes
MAX_ACTIONS = 8  # candidates read from one answer
MAX_EXAMPLES = 6

Text = Annotated[str, Field(max_length=400)]


def _name(value: str) -> str:
    check_safe_name(value)
    if value.lower() in (NO_ACTION, "unknown"):
        raise ValueError(f"{value!r} is reserved")
    return value


class _Task(BaseModel):
    name: str = Field(default="task", min_length=1, max_length=48, description=(
        "Short name; observations and states are kept per name (the predicate)."))
    examples: list[Text] = Field(default_factory=list, max_length=MAX_EXAMPLES, description=(
        "Short written examples that help the model (optional)."))

    @field_validator("name")
    @classmethod
    def _safe(cls, value: str) -> str:
        return _name(value)


class ConditionTask(_Task):
    kind: Literal["condition"] = "condition"
    condition: str = Field(default="The lid of the item is closed.", min_length=1,
                           max_length=300, description="The condition, as a statement.")
    definition: Text = Field(default="", description="What counts as true (optional).")
    evidence: Text = Field(default="", description=(
        "What must be visible to decide; otherwise the answer is unknown (optional)."))


class StateDef(BaseModel):
    name: str = Field(min_length=1, max_length=40, title="State",
                      description="Short name, e.g. closed. Letters, digits, - and _.")
    definition: Text = Field(default="", title="What it looks like",
                             description="How to recognise this state in the picture.")

    @field_validator("name")
    @classmethod
    def _safe(cls, value: str) -> str:
        return _name(value)


class StateTask(_Task):
    kind: Literal["state"] = "state"
    subject: Text = Field(default="", description=(
        "What the states describe, e.g. the lid (optional)."))
    states: list[StateDef] = Field(default_factory=lambda: [
        StateDef(name="open", definition="The lid is off or tilted."),
        StateDef(name="closed", definition="The lid sits flat on the item.")],
        min_length=2, max_length=12)

    @model_validator(mode="after")
    def _unique(self) -> "StateTask":
        if len({s.name.lower() for s in self.states}) != len(self.states):
            raise ValueError("state names must be different")
        return self


class ActionDef(BaseModel):
    name: str = Field(min_length=1, max_length=40, title="Action", description=(
        "Short name, e.g. release; it names the counted events. Letters, digits, - and _."))
    definition: Text = Field(default="", title="What it looks like", description=(
        "The action in plain words, as you would explain it to a new worker."))
    completion: Text = Field(default="", title="Counts as completed when", description=(
        "The moment the action is done, e.g. the item rests in the area and the hand let go."))
    exclusions: Text = Field(default="", title="Not this", description=(
        "Similar things that must not count, e.g. moving an item that stays in the area."))

    @field_validator("name")
    @classmethod
    def _safe(cls, value: str) -> str:
        return _name(value)


class ActionTask(_Task):
    kind: Literal["action"] = "action"
    actions: list[ActionDef] = Field(default_factory=lambda: [ActionDef(
        name="release", definition="A worker puts an item into the finished-output area.",
        completion="The item rests in the area and the hand has let go.",
        exclusions="Touching or moving an item that stays in the area; taking one out.")],
        min_length=1, max_length=8)
    ambiguity: Text = Field(default=(
        "If you are not sure an action happened, leave it out."), description=(
        "What to do when unsure."))
    min_frames: int = Field(default=3, ge=2, le=16, description=(
        "Fewest pictures an answer may be based on: one picture cannot show an action."))

    @model_validator(mode="after")
    def _unique(self) -> "ActionTask":
        if len({a.name.lower() for a in self.actions}) != len(self.actions):
            raise ValueError("action names must be different")
        return self


class MeasureTask(_Task):
    kind: Literal["measure"] = "measure"
    quantity: str = Field(default="Number of items in the tray", min_length=1, max_length=200)
    unit: str = Field(default="items", max_length=40)
    min_value: float | None = Field(default=0, allow_inf_nan=False)
    max_value: float | None = Field(default=None, allow_inf_nan=False)
    whole: bool = Field(default=False, description=(
        "Only whole numbers (a count); 2.5 is invalid."))

    @model_validator(mode="after")
    def _bounds(self) -> "MeasureTask":
        if self.min_value is not None and self.max_value is not None \
                and self.min_value > self.max_value:
            raise ValueError("min_value is above max_value")
        return self


TaskSpec = ConditionTask | StateTask | ActionTask | MeasureTask
TASK_TYPES: dict[str, type[_Task]] = {"condition": ConditionTask, "state": StateTask,
                                      "action": ActionTask, "measure": MeasureTask}
VALUE_TYPES = {"condition": ValueType.BOOL, "state": ValueType.CHOICE,
               "action": ValueType.ACTION, "measure": ValueType.NUMBER}
MAX_TOKENS = {"condition": 8, "state": 16, "measure": 16, "action": 256}
# Fields added after the first release, left out of the task version while at these defaults,
# so every task saved before them keeps its version.
_LATER = {"subject": "", "whole": False}


def task_from_dict(raw: dict[str, object]) -> TaskSpec:
    kind = raw.get("kind")
    if kind not in TASK_TYPES:
        raise ValueError(f"unknown task kind {kind!r}")
    return TASK_TYPES[str(kind)].model_validate(raw)  # type: ignore[return-value]


def task_version(task: TaskSpec) -> str:
    spec = {k: v for k, v in task.model_dump(mode="json").items()
            if not (k in _LATER and v == _LATER[k])}
    return f"{task.kind}:{task.name}@{short_hash([TEMPLATE, spec], 12)}"


def min_frames(task: TaskSpec) -> int:
    return task.min_frames if isinstance(task, ActionTask) else 1


def evidence_problem(task: TaskSpec, frames: int) -> str | None:
    """Why this evidence cannot support the task, or None. One picture can show a visible
    condition, state or quantity, never a movement or a completed action."""
    need = min_frames(task)
    if frames < need:
        return (f"{task.kind} '{task.name}' needs at least {need} pictures; the evidence has "
                f"{frames}")
    return None


def _examples(task: TaskSpec) -> str:
    return (" Examples: " + " | ".join(task.examples) + ".") if task.examples else ""


def prompt(task: TaskSpec, frames: int, context: int = 0) -> str:
    """The question for ``frames`` pictures (the first ``context`` of them come before the
    moment checked)."""
    if frames > 1:
        head = f"You see {frames} pictures of the same place in time order (picture 1 first)."
        if context:
            head += f" Pictures 1-{context} are only context from just before."
    else:
        head = "You see one picture."
    if isinstance(task, ConditionTask):
        parts = [f"Condition: {task.condition}", task.definition,
                 f"Needed to decide: {task.evidence}" if task.evidence else ""]
        body = " ".join(p for p in parts if p) + _examples(task)
        form = "Is the condition true? Answer with one word: yes or no. If you cannot see it, " \
               "answer: unknown."
    elif isinstance(task, StateTask):
        states = "; ".join(f"{s.name}: {s.definition}" if s.definition else s.name
                           for s in task.states)
        about = f"Which state is {task.subject} in? " if task.subject else ""
        body = f"{about}Possible states: {states}.{_examples(task)}"
        form = "Answer with exactly one state name. If you cannot see it, answer: unknown."
    elif isinstance(task, MeasureTask):
        bounds = " ".join(b for b in (
            f"at least {task.min_value:g}" if task.min_value is not None else "",
            f"at most {task.max_value:g}" if task.max_value is not None else "") if b)
        if task.whole:  # a count: its own wording, never changes an older measure prompt
            detail = ", ".join(d for d in (task.unit, bounds) if d)
            body = f"Count: {task.quantity}{f' ({detail})' if detail else ''}.{_examples(task)}"
            form = "Answer with one whole number only. If you cannot see it, answer: unknown."
        else:
            body = f"Measure: {task.quantity} ({task.unit}{', ' + bounds if bounds else ''})." \
                   f"{_examples(task)}"
            form = "Answer with one number only. If you cannot see it, answer: unknown."
    else:
        lines = []
        for a in task.actions:
            line = f"- {a.name}: {a.definition}".rstrip(": ")
            if a.completion:
                line += f" Completed when: {a.completion}"
            if a.exclusions:
                line += f" Not this: {a.exclusions}"
            lines.append(line)
        body = "Actions to look for:\n" + "\n".join(lines) + f"\n{task.ambiguity}{_examples(task)}"
        form = ('Answer only with JSON like {"actions": [{"action": "<name>", "phase": '
                '"started|ongoing|completed", "pictures": [<picture numbers>]}]}. One entry per '
                'separate action; use {"actions": []} when none happens. If you cannot see the '
                'place, answer: unknown. No times, ids or confidence.')
    return f"{head} {body} {form}"


@dataclass(frozen=True, slots=True)
class Reading:
    validity: Validity
    value: Value
    reason: str
    phase: str | None = None
    pictures: tuple[int, ...] = ()  # 1-based picture numbers the answer cites


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
MAX_WHOLE = 999_999_999  # nine digits: exact as a float, far above any count in a picture
_WHOLE = re.compile(r"\+?\d{1,9}(?:\.0+)?")  # 3, +3, 3.0; never 1e2, 2.5 or 1.00000000001


def parse(task: TaskSpec, text: str, frames: int) -> list[Reading]:
    """The answer read strictly. Actions give one reading per candidate (``NO_ACTION`` when
    the list is empty); anything off-format is one invalid reading, never a value."""
    if isinstance(task, ConditionTask):
        return [_one(read(text, ValueType.BOOL))]
    if isinstance(task, StateTask):
        return [_one(read(text, ValueType.CHOICE, choices=tuple(s.name for s in task.states)))]
    if isinstance(task, MeasureTask):
        r = read(text, ValueType.NUMBER)
        if r.validity is Validity.VALID and isinstance(r.value, float) and (
                (task.min_value is not None and r.value < task.min_value)
                or (task.max_value is not None and r.value > task.max_value)):
            return [Reading(Validity.INVALID, None, f"{r.value:g} is outside the bounds")]
        if r.validity is Validity.VALID and task.whole and not _WHOLE.fullmatch(normalise(text)) \
                and normalise(text) not in NUMBER_WORDS:
            return [Reading(Validity.INVALID, None, f"answer {text[:80]!r} is not a whole number "
                                                     f"up to {MAX_WHOLE}")]
        return [_one(r)]
    return _actions(task, text, frames)


def _one(r: object) -> Reading:
    return Reading(r.validity, r.value, r.reason)  # type: ignore[attr-defined]


def _actions(task: ActionTask, text: str, frames: int) -> list[Reading]:
    cleaned = _FENCE.sub("", text.strip()).strip()
    if cleaned.lower().rstrip(".") in ("unknown", "cannot see", "not visible"):
        return [Reading(Validity.UNOBSERVABLE, None, "model could not see the place")]
    try:
        data = json.loads(cleaned)
    except ValueError:
        return [Reading(Validity.INVALID, None, f"answer is not JSON: {text[:80]!r}")]
    items = data.get("actions") if isinstance(data, dict) else None
    if not isinstance(items, list) or set(data) - {"actions"}:
        return [Reading(Validity.INVALID, None, "answer needs exactly {\"actions\": [...]}")]
    if len(items) > MAX_ACTIONS:
        return [Reading(Validity.INVALID, None, f"more than {MAX_ACTIONS} actions")]
    names = {a.name.lower(): a.name for a in task.actions}
    out: list[Reading] = []
    for item in items:
        if not isinstance(item, dict) or set(item) - {"action", "phase", "pictures"}:
            return [Reading(Validity.INVALID, None, f"bad action entry {str(item)[:60]!r}")]
        name = names.get(str(item.get("action", "")).lower())
        phase = item.get("phase")
        pictures = item.get("pictures", [])
        if name is None:
            return [Reading(Validity.INVALID, None, f"unknown action {item.get('action')!r}")]
        if phase not in PHASES:
            return [Reading(Validity.INVALID, None, f"phase {phase!r} is not one of "
                                                     f"{', '.join(PHASES)}")]
        if not isinstance(pictures, list) or any(
                isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= frames
                for n in pictures):
            return [Reading(Validity.INVALID, None, f"pictures must be numbers 1-{frames}")]
        out.append(Reading(Validity.VALID, name, "", phase, tuple(sorted(set(pictures)))))
    return out or [Reading(Validity.VALID, NO_ACTION, "no action in this window")]
