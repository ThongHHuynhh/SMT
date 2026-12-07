"""Event filters: the one way logic nodes and metrics pick events.

A filter matches an event when every field that is set matches. Text fields are
case-sensitive patterns where ``*`` is any run of characters and ``?`` one
character; nothing else is special. ``matches`` (events in a graph) and
``app.storage.events`` (stored events) give the same answer for the same filter.
"""

from fnmatch import fnmatchcase
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from app.platform.types import (
    FILTER_TEXT_LIMITS,
    EventCategory,
    VerificationStatus,
    check_filter_text,
)

PATTERN_FIELDS = ("subject", "track_id", "zone_id", "action", "camera_id")
_ATTRIBUTE = {"action": "observed_action"}  # filter field -> event attribute
_FORBIDDEN = set("[]\\")  # keep patterns portable: fnmatch, SQLite GLOB and SQL LIKE agree


def check_pattern(value: str, limit: int) -> None:
    """Raise ValueError for a pattern that would not mean the same everywhere."""
    if _FORBIDDEN & set(value):
        raise ValueError("only * and ? are wildcards; [ ] and \\ are not allowed")
    check_filter_text("pattern", value, limit)


class EventLike(Protocol):
    @property
    def category(self) -> EventCategory: ...
    @property
    def subject(self) -> str | None: ...
    @property
    def track_id(self) -> str | None: ...
    @property
    def zone_id(self) -> str | None: ...
    @property
    def observed_action(self) -> str | None: ...
    @property
    def camera_id(self) -> str: ...
    @property
    def verification(self) -> VerificationStatus: ...


class EventFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    categories: list[EventCategory] = Field(
        default_factory=list, description="Any of these categories; empty matches all.")
    subject: str | None = Field(default=None, description="What, e.g. person, hand:*, object:cart.")
    track_id: str | None = Field(default=None, description="Which tracked one, e.g. 17.")
    zone_id: str | None = Field(default=None, description="Where, e.g. tray or entrance*.")
    action: str | None = Field(default=None, description="Step or action id.")
    camera_id: str | None = Field(default=None, description="Camera, e.g. cam0.")
    verification: list[VerificationStatus] = Field(
        default_factory=list, description="Any of these results, e.g. deviation for a check "
                                          "that failed; empty matches all.")

    @field_validator(*PATTERN_FIELDS)
    @classmethod
    def _portable_pattern(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is not None:
            if value == "":
                raise ValueError("leave empty to match all")
            attribute = _ATTRIBUTE.get(str(info.field_name), str(info.field_name))
            check_pattern(value, FILTER_TEXT_LIMITS[attribute])
        return value

    def patterns(self) -> dict[str, str]:
        """Set text fields by event attribute name (``action`` is ``observed_action``)."""
        return {_ATTRIBUTE.get(name, name): getattr(self, name)
                for name in PATTERN_FIELDS if getattr(self, name)}

    def matches(self, event: EventLike) -> bool:
        if self.categories and event.category not in self.categories:
            return False
        if self.verification and event.verification not in self.verification:
            return False
        for attribute, pattern in self.patterns().items():
            value = getattr(event, attribute)
            if value is None or not fnmatchcase(value, pattern):
                return False
        return True
