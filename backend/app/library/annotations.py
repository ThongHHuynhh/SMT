"""Procedures (named steps) and per-video step labels.

A procedure is the step list a recipe will grow from. Labels mark where each
step happens in one video; ``role`` says whether the video teaches (demo) or
only measures accuracy (test).
"""

import threading
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field, ValidationError, model_validator

from app.core.files import replace_atomic
from app.core.names import check_safe_name, is_safe_name

SafeName = Annotated[str, AfterValidator(check_safe_name)]


class Step(BaseModel):
    id: SafeName
    name: str = Field(min_length=1, max_length=120)
    description: str = ""


class Procedure(BaseModel):
    id: SafeName
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    steps: list[Step] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_steps(self) -> "Procedure":
        ids = [s.id for s in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("step ids must be unique")
        return self


class Role(StrEnum):
    DEMO = "demo"
    TEST = "test"


class Segment(BaseModel):
    step_id: str
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> "Segment":
        if self.end_s <= self.start_s:
            raise ValueError(f"segment {self.step_id}: end must be after start")
        return self


class LabelsIn(BaseModel):
    video_id: str
    procedure_id: str
    role: Role = Role.DEMO
    segments: list[Segment] = Field(default_factory=list)


class Labels(LabelsIn):
    updated_at: datetime


class NotFound(LookupError):
    pass


class LabelError(ValueError):
    pass


class _JsonStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, key: str) -> Path:
        if not is_safe_name(key):
            raise NotFound(f"{key!r} not found")
        return self.root / f"{key}.json"


class ProcedureStore(_JsonStore):
    def list(self) -> list[Procedure]:
        items = []
        for path in sorted(self.root.glob("*.json")):
            try:
                items.append(Procedure.model_validate_json(path.read_text(encoding="utf-8")))
            except (OSError, ValueError, ValidationError):
                continue
        return items

    def get(self, procedure_id: str) -> Procedure:
        path = self._path(procedure_id)
        if not path.is_file():
            raise NotFound(f"procedure {procedure_id!r} not found")
        return Procedure.model_validate_json(path.read_text(encoding="utf-8"))

    def put(self, procedure: Procedure) -> Procedure:
        with self._lock:
            replace_atomic(self._path(procedure.id), procedure.model_dump_json(indent=2))
        return procedure

    def delete(self, procedure_id: str) -> None:
        path = self._path(procedure_id)
        if not path.is_file():
            raise NotFound(f"procedure {procedure_id!r} not found")
        path.unlink()


class LabelStore(_JsonStore):
    def get(self, video_id: str) -> Labels:
        path = self._path(video_id)
        if not path.is_file():
            raise NotFound(f"no labels for video {video_id}")
        return Labels.model_validate_json(path.read_text(encoding="utf-8"))

    def list(self) -> list[Labels]:
        items = []
        for path in sorted(self.root.glob("*.json")):
            try:
                items.append(Labels.model_validate_json(path.read_text(encoding="utf-8")))
            except (OSError, ValueError, ValidationError):
                continue
        return items

    def put(self, labels: LabelsIn, *, procedure: Procedure, duration_s: float) -> Labels:
        check_segments(labels.segments, procedure, duration_s)
        stored = Labels(**labels.model_dump(), updated_at=datetime.now(UTC))
        stored.segments.sort(key=lambda s: s.start_s)
        with self._lock:
            replace_atomic(self._path(labels.video_id), stored.model_dump_json(indent=2))
        return stored

    def delete(self, video_id: str) -> None:
        self._path(video_id).unlink(missing_ok=True)


def check_segments(segments: list[Segment], procedure: Procedure, duration_s: float) -> None:
    """Raise ``LabelError`` listing every problem: unknown step, out of range, overlap."""
    problems: list[str] = []
    known = {s.id for s in procedure.steps}
    tolerance = 0.05  # container durations are approximate
    for seg in segments:
        if seg.step_id not in known:
            problems.append(f"unknown step {seg.step_id!r}")
        if duration_s > 0 and seg.end_s > duration_s + tolerance:
            problems.append(f"{seg.step_id} ends at {seg.end_s:.2f}s, after the video "
                            f"({duration_s:.2f}s)")
    ordered = sorted(segments, key=lambda s: s.start_s)
    for a, b in zip(ordered, ordered[1:], strict=False):
        if b.start_s < a.end_s:
            problems.append(f"{a.step_id} ({a.start_s:.2f}-{a.end_s:.2f}s) overlaps "
                            f"{b.step_id} ({b.start_s:.2f}-{b.end_s:.2f}s)")
    if problems:
        raise LabelError("; ".join(problems))
