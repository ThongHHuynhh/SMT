"""Payloads that travel between nodes, and the port types that name them.

A wire connects two ports only when their types match (``any`` matches all).
The port type names are part of the graph JSON contract: never rename one.
"""

import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np


class PortType(StrEnum):
    CLIP = "clip"
    SIGNAL = "signal"
    EVENTS = "events"
    EMBEDDING = "embedding"
    ACTION_SCORES = "action_scores"
    ANY = "any"


PORT_TYPE_DOCS: dict[PortType, str] = {
    PortType.CLIP: "A time window of frames from one camera, with a timestamp per frame.",
    PortType.SIGNAL: "A true/false value with a score, e.g. 'motion present'.",
    PortType.EVENTS: "A list of structured events (possibly empty).",
    PortType.EMBEDDING: "A unit-length feature vector for one clip, tagged with its encoder.",
    PortType.ACTION_SCORES: "Similarity of one clip to each taught step; best label or unknown.",
    PortType.ANY: "Connects to every port; the port's description says what it carries.",
}


def ports_compatible(source: PortType, target: PortType) -> bool:
    return source == target or PortType.ANY in (source, target)


@dataclass(frozen=True, slots=True)
class Frame:
    """One decoded camera frame.

    ``ts`` is seconds on the source clock: epoch seconds for a live camera,
    seconds from the start of the file for a recorded video.
    """

    camera_id: str
    seq: int
    ts: float
    image: np.ndarray  # H x W x 3, uint8, BGR


@dataclass(frozen=True, slots=True)
class Clip:
    """Frames from one camera over a time window, oldest first."""

    camera_id: str
    frames: np.ndarray  # N x H x W x 3, uint8, BGR
    timestamps: np.ndarray  # N, float64 seconds on the source clock

    def __post_init__(self) -> None:
        if self.frames.ndim != 4 or self.frames.shape[0] == 0:
            raise ValueError(f"clip needs N x H x W x C frames with N > 0, got {self.frames.shape}")
        if self.timestamps.shape != (self.frames.shape[0],):
            raise ValueError("clip needs exactly one timestamp per frame")

    @property
    def t_start(self) -> float:
        return float(self.timestamps[0])

    @property
    def t_end(self) -> float:
        return float(self.timestamps[-1])

    def __len__(self) -> int:
        return int(self.frames.shape[0])


@dataclass(frozen=True, slots=True)
class Signal:
    """A true/false observation at time ``ts`` from one camera."""

    value: bool
    score: float
    ts: float
    camera_id: str


@dataclass(frozen=True, slots=True)
class Embedding:
    """Feature vector of one clip. Vectors from different encoders are not comparable."""

    vector: np.ndarray  # D, float32, L2-normalised
    encoder_id: str
    t_start: float
    t_end: float
    camera_id: str


IDLE = "idle"  # label for time between steps
UNKNOWN = "unknown"  # label when no step is similar enough


@dataclass(frozen=True, slots=True)
class ActionScores:
    """Raw recognition result for one clip, before any process constraint."""

    ts: float
    camera_id: str
    label: str  # a step id, IDLE or UNKNOWN
    scores: dict[str, float]  # step id (and IDLE) -> similarity in [-1, 1]

    @property
    def unknown(self) -> bool:
        return self.label == UNKNOWN

    def top(self, k: int = 3) -> list[tuple[str, float]]:
        return sorted(self.scores.items(), key=lambda kv: kv[1], reverse=True)[:k]


class EventCategory(StrEnum):
    """Event kinds from spec section 14, plus the F1 motion event."""

    CYCLE_STARTED = "cycle_started"
    ACTION_STARTED = "action_started"
    ACTION_COMPLETED = "action_completed"
    ACTION_UNCERTAIN = "action_uncertain"
    UNEXPECTED_ACTION = "unexpected_action"
    POSSIBLE_MISSING_STEP = "possible_missing_step"
    PRODUCT_COMPLETED = "product_completed"
    PRODUCT_VERIFICATION_FAILED = "product_verification_failed"
    PRODUCT_VERIFICATION_UNKNOWN = "product_verification_unknown"
    REWORK_DETECTED = "rework_detected"
    PROCESS_INTERRUPTED = "process_interrupted"
    CAMERA_DISCONNECTED = "camera_disconnected"
    RULE_TRIGGERED = "rule_triggered"
    MOTION_STARTED = "motion_started"
    MOTION_STOPPED = "motion_stopped"


class VerificationStatus(StrEnum):
    NOT_APPLICABLE = "not_applicable"
    VERIFIED = "verified"
    DEVIATION = "deviation"
    UNKNOWN = "unknown"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True, slots=True)
class Event:
    """What a node observed. The event sink adds station, deployment and wall time."""

    category: EventCategory
    ts: float
    camera_id: str
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    verification: VerificationStatus = VerificationStatus.NOT_APPLICABLE
    score: float | None = None
    recipe_id: str | None = None
    recipe_version: int | None = None
    cycle_id: str | None = None
    product_id: str | None = None
    observed_action: str | None = None
    expected_action: str | None = None
    model_version: str | None = None
    clip_path: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
