"""Read a vision model's answer against its answer schema: a typed value, or why not.

Strict reading (the default) accepts only an answer that is exactly one allowed word or
number, ignoring case, surrounding spaces and final punctuation. Anything else, including
an answer cut off by the token limit or with extra words, is ``invalid``: never false.
Lenient reading uses the older rules of ``logic.answer_events`` (first word, first number,
the one choice named) for graphs that need them.

An answer naming one of the "cannot see" words is ``unobservable``: the model saw the
picture but could not tell. That is not a value either.
"""

import re
from dataclasses import dataclass

from app.nodes.ask import choice_in, number_in, yes_no
from app.platform.observations import Validity, Value, ValueType

YES_WORDS = frozenset({"yes", "true"})
NO_WORDS = frozenset({"no", "false"})
DEFAULT_UNOBSERVABLE = ("unknown", "unsure", "not visible", "cannot see", "can't see",
                        "cannot tell", "can't tell", "occluded", "unclear")
_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)")
_NUMBER_WORDS = {w: float(i) for i, w in enumerate(
    ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
     "eleven", "twelve"))}


@dataclass(frozen=True, slots=True)
class Reading:
    validity: Validity
    value: Value
    reason: str


def normalise(text: str) -> str:
    """Lower case, inner spaces collapsed, surrounding quotes and final punctuation gone."""
    cleaned = " ".join(text.lower().split())
    return cleaned.strip(" \"'`").rstrip(".!").strip()


def read(text: str, value_type: ValueType, *, choices: tuple[str, ...] = (),
         strict: bool = True, unobservable: tuple[str, ...] = DEFAULT_UNOBSERVABLE) -> Reading:
    """``text`` read as ``value_type``. Empty text is invalid (the model said nothing)."""
    answer = normalise(text)
    if not answer:
        return Reading(Validity.INVALID, None, "empty answer")
    words = {normalise(w) for w in unobservable if normalise(w)}
    if answer in words or (not strict and any(_contains(answer, w) for w in words)):
        return Reading(Validity.UNOBSERVABLE, None, f"model could not tell: {text[:80]!r}")
    value: Value
    if value_type is ValueType.BOOL:
        value = _bool(answer, strict)
    elif value_type is ValueType.NUMBER:
        value = _number(answer, strict)
    else:
        value = _choice(answer, choices, strict)
    if value is None:
        expected = {ValueType.BOOL: "yes or no", ValueType.NUMBER: "one number",
                    ValueType.CHOICE: "one of " + ", ".join(choices)}[value_type]
        return Reading(Validity.INVALID, None, f"answer {text[:80]!r} is not {expected}")
    return Reading(Validity.VALID, value, "")


def _contains(answer: str, phrase: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", answer) is not None


def _bool(answer: str, strict: bool) -> bool | None:
    if strict:
        return True if answer in YES_WORDS else False if answer in NO_WORDS else None
    lenient = yes_no(answer)
    return None if lenient == "unsure" else lenient == "yes"


def _number(answer: str, strict: bool) -> float | None:
    if not strict:
        return number_in(answer)
    if answer in _NUMBER_WORDS:
        return _NUMBER_WORDS[answer]
    if _NUMBER.fullmatch(answer) and len(answer) <= 30:
        return float(answer)
    return None


def _choice(answer: str, choices: tuple[str, ...], strict: bool) -> str | None:
    if strict:
        return next((c for c in choices if normalise(c) == answer), None)
    return choice_in(answer, list(choices))
