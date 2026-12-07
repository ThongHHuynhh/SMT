"""Event policy: which events matter, at what level, and when a repeat is the same alert.

A plain lookup, no timing logic: the first rule whose filter matches an event decides
its level (``info``, ``warn``, ``alert``) and message. Conditions over time ("while the
press runs") belong in rule and gate nodes upstream.

Cooldown: a ``warn`` or ``alert`` of the same rule, group (track, zone, subject, action or
none) and camera within ``cooldown_s`` of the times the group's latest alert covers (before
or after: events arrive late) merges into that alert. Only the latest alert of a group is
remembered, so a very late repeat that belongs to an older one opens a new alert.
"""

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from app.core.names import check_safe_name
from app.logic.rules import GroupBy, identity
from app.platform.filters import EventFilter
from app.platform.types import Event

Level = Literal["info", "warn", "alert"]
RECORDED_LEVELS: frozenset[str] = frozenset({"warn", "alert"})  # get an alert record
MAX_RULES = 64
MAX_OPEN = 10_000  # cooldown entries kept; the oldest are forgotten past this
# How late a repeat may arrive and still find its alert: covers slow async models
# (ask_image allows a 600 s timeout) and a few failed save rounds.
LATE_ALERT_S = 900.0
SEEN = 10_000  # (event id, rule) pairs remembered so an event emitted again counts once
_FIELD = re.compile(r"\{(\w+)\}")
_SEP = "\x1f"


class PolicyRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, AfterValidator(check_safe_name)] = Field(
        description="Rule name, stored on its alerts.")
    when: EventFilter = Field(default=EventFilter(), description="Events this rule takes.",
                              json_schema_extra={"x-widget": "event_filter"})
    level: Level = Field(default="alert", description="alert: act now; warn: look soon; "
                                                      "info: stored for metrics only.")
    message: str = Field(default="", max_length=200, description=(
        "Text of the alert. {subject}, {zone}, {track}, {action}, {expected}, {category}, "
        "{camera} and {score} are filled from the event. Empty: the rule name."))
    group_by: GroupBy = Field(default="track", description="Repeats of the same track (zone, "
                                                          "subject, action, or any) merge.")
    cooldown_s: float = Field(default=30.0, ge=0, le=86400, description=(
        "A repeat this soon after the last one adds to the open alert. 0: every event is a "
        "new alert."))


def first_match(rules: list[PolicyRule], event: Event) -> PolicyRule | None:
    return next((rule for rule in rules if rule.when.matches(event)), None)


def render(rule: PolicyRule, event: Event) -> str:
    """The rule's message with known ``{field}`` names filled; anything else stays as
    written (no format() attribute or index access)."""
    if not rule.message:
        return rule.name
    values = {
        "subject": event.subject, "zone": event.zone_id, "track": event.track_id,
        "action": event.observed_action, "expected": event.expected_action,
        "category": event.category.value, "camera": event.camera_id,
        "score": None if event.score is None else f"{event.score:.2f}",
    }

    def fill(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in values:
            return match.group(0)
        value = values[name]
        return "-" if value is None else str(value)

    return _FIELD.sub(fill, rule.message)


def group_key(rule: PolicyRule, event: Event) -> str:
    return _SEP.join((rule.name, event.camera_id, identity(event, rule.group_by) or ""))


@dataclass(frozen=True, slots=True)
class Open:
    """The latest alert of a group: its id, the event times it covers, its cooldown."""

    alert_id: str
    first_ts: float
    last_ts: float
    cooldown_s: float

    def takes(self, ts: float) -> bool:
        """A repeat at ``ts`` within the cooldown of the times this alert covers, before or
        after them (late events arrive out of order)."""
        return (self.cooldown_s > 0
                and self.first_ts - self.cooldown_s <= ts <= self.last_ts + self.cooldown_s)

    def add(self, ts: float) -> "Open":
        return Open(self.alert_id, min(self.first_ts, ts), max(self.last_ts, ts),
                    self.cooldown_s)


@dataclass(slots=True)
class Cooldowns:
    """The latest alert per group key, in memory only (a restart starts new alerts).

    A tick works on a ``Batch``; its changes reach this table only through ``commit``,
    after the alert records are saved, so a failed save leaves the table as it was.
    Groups are forgotten ``LATE_ALERT_S`` after their cooldown ends, so a late repeat still finds
    its alert; at most ``MAX_OPEN`` are kept (the oldest go first).
    """

    open: dict[str, Open] = field(default_factory=dict)

    def batch(self) -> "Batch":
        return Batch(self)

    def expire(self, now: float) -> None:
        """Forget groups that no repeat can reach any more (``now`` on the source clock)."""
        self.open = {k: v for k, v in self.open.items()
                     if now - v.last_ts <= v.cooldown_s + LATE_ALERT_S}


@dataclass(slots=True)
class Batch:
    table: Cooldowns
    staged: dict[str, Open] = field(default_factory=dict)

    def merge_target(self, key: str, ts: float, cooldown_s: float) -> str | None:
        """The alert a repeat at ``ts`` adds to, or None for a new alert."""
        current = self.staged.get(key) or self.table.open.get(key)
        return current.alert_id if current is not None and current.takes(ts) else None

    def remember(self, key: str, alert_id: str, ts: float, cooldown_s: float) -> None:
        current = self.staged.get(key) or self.table.open.get(key)
        if current is not None and current.alert_id == alert_id:
            self.staged[key] = current.add(ts)
        elif current is None or ts >= current.last_ts:
            self.staged[key] = Open(alert_id, ts, ts, cooldown_s)
        # else: a very late event opened an alert of its own; the group's latest stays

    def commit(self, moved: dict[str, str], spans: dict[str, tuple[float, float]]) -> None:
        """Publish the batch. ``moved`` maps alert ids the store replaced (a closed alert
        cannot take a repeat) to the new alert that took the repeats; ``spans`` gives each
        such new alert the times of only the events it took."""
        open_ = self.table.open
        for key, entry in self.staged.items():
            open_.pop(key, None)
            new = moved.get(entry.alert_id)
            if new is None:
                open_[key] = entry
            else:
                first, last = spans[new]
                open_[key] = Open(new, first, last, entry.cooldown_s)
        while len(open_) > MAX_OPEN:
            del open_[next(iter(open_))]


@dataclass(slots=True)
class Seen:
    """Recently raised (event id, rule) pairs, bounded; the oldest are forgotten first."""

    keys: set[tuple[str, str]] = field(default_factory=set)
    order: deque[tuple[str, str]] = field(default_factory=deque)

    def __contains__(self, key: tuple[str, str]) -> bool:
        return key in self.keys

    def add(self, key: tuple[str, str]) -> None:
        if key in self.keys:
            return
        self.keys.add(key)
        self.order.append(key)
        if len(self.order) > SEEN:
            self.keys.discard(self.order.popleft())
