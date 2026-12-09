"""Payloads that travel between nodes, and the port types that name them.

A wire connects two ports only when their types match (``any`` matches all).
The port type names are part of the graph JSON contract: never rename one.
"""

import unicodedata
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
    POSE = "pose"
    POINTS = "points"
    COUNT = "count"
    DETECTIONS = "detections"
    CROPS = "crops"
    ANSWERS = "answers"
    BOX_EMBEDDINGS = "box_embeddings"
    # Typed VLM observations (app.platform.observations): versioned batches.
    EVIDENCE = "evidence"
    PREDICTIONS = "predictions"
    OBSERVATIONS = "observations"
    STATES = "states"
    RAW_RESULTS = "raw_results"
    OCCURRENCES = "occurrences"
    ANY = "any"


PORT_TYPE_DOCS: dict[PortType, str] = {
    PortType.CLIP: "A time window of frames from one camera, with a timestamp per frame.",
    PortType.SIGNAL: "A true/false value with a score, e.g. 'motion present'.",
    PortType.EVENTS: "A list of structured events (possibly empty).",
    PortType.EMBEDDING: "A unit-length feature vector for one clip, tagged with its encoder.",
    PortType.ACTION_SCORES: "Similarity of one clip to each taught step; best label or unknown.",
    PortType.POSE: "Body and hand keypoints of each person, for sampled frames of one clip.",
    PortType.POINTS: "Named, tracked points (e.g. a person's left hand) for sampled frames.",
    PortType.COUNT: "A running count of matching events, optionally per zone, subject or track.",
    PortType.DETECTIONS: "Boxes of named objects (label, score, box) for sampled frames.",
    PortType.CROPS: "Pictures cut from the camera when an event happened, one per event.",
    PortType.ANSWERS: "Answers of a vision model to a question about pictures, one each.",
    PortType.BOX_EMBEDDINGS: "Detector boxes, each with a feature vector of its picture.",
    PortType.EVIDENCE: "Frames to ask about, with camera, session, frame times, regions and "
                       "the monitor and entity they belong to.",
    PortType.PREDICTIONS: "A vision model's raw answers, each tied to its evidence, model and "
                          "prompt version.",
    PortType.OBSERVATIONS: "Checked answers: a typed value (or why none) for one question about "
                           "one entity over a time interval, with lineage.",
    PortType.STATES: "Confirmed state per monitor, entity and question: value or unknown, "
                     "candidate and progress, transition.",
    PortType.RAW_RESULTS: "Answers to a user-written prompt: text, status (completed, "
                          "truncated, failed) and, with a JSON schema, the validated fields.",
    PortType.OCCURRENCES: "Actions followed across windows: one id per physical action, its "
                          "status, phases, distinct frames and windows.",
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
    session: str = ""  # source session: changes on each (re)connect; "" when not tracked


Region = tuple[float, float, float, float]  # x, y, width, height as shares of the camera frame
FULL_FRAME: Region = (0.0, 0.0, 1.0, 1.0)


@dataclass(frozen=True, slots=True)
class Clip:
    """Frames from one camera over a time window, oldest first.

    ``region`` is the part of the camera frame these frames show (after crops),
    so results can be mapped back onto the full camera image.
    """

    camera_id: str
    frames: np.ndarray  # N x H x W x 3, uint8, BGR
    timestamps: np.ndarray  # N, float64 seconds on the source clock
    region: Region = FULL_FRAME
    session: str = ""  # source session of the frames ("" when the source does not track it)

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


# Keypoint layouts shared by every pose model, so pose models are swappable.
# Body: COCO 17 points. Hands: the 21-point layout used by MediaPipe, OpenPose and
# COCO-WholeBody. Each point row is (x, y, confidence); x and y are shares of the
# full camera frame, confidence is 0..1 (each model's own scale, clipped).
BODY_POINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip",
    "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)
HAND_POINTS = (
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip", "index_mcp", "index_pip",
    "index_dip", "index_tip", "middle_mcp", "middle_pip", "middle_dip", "middle_tip", "ring_mcp",
    "ring_pip", "ring_dip", "ring_tip", "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)


@dataclass(frozen=True, slots=True)
class Person:
    """One person in one frame. Left and right are the person's own sides.

    Any part can be missing (None), e.g. hands seen without a body.
    """

    body: np.ndarray | None = None  # len(BODY_POINTS) x 3
    left_hand: np.ndarray | None = None  # len(HAND_POINTS) x 3
    right_hand: np.ndarray | None = None  # len(HAND_POINTS) x 3


@dataclass(frozen=True, slots=True)
class PoseFrame:
    ts: float
    people: tuple[Person, ...]


@dataclass(frozen=True, slots=True)
class Poses:
    """Keypoints for the frames a pose node sampled from one clip, oldest first.

    Empty ``frames`` means no new frame was due this tick.
    """

    camera_id: str
    model_id: str
    frames: tuple[PoseFrame, ...]


@dataclass(frozen=True, slots=True)
class TrackedPoint:
    """One point of interest: what it is, which one, where (shares of the camera frame)."""

    subject: str  # e.g. "hand:left", "person", "object:cart"
    track_id: str | None  # stable while tracked; None when the source does not track
    x: float
    y: float
    confidence: float
    # The object's box (x0, y0, x1, y1, shares of the camera frame) when the point comes from
    # one, so a picture can follow the object; None for hands and body points.
    box: "Box | None" = None


@dataclass(frozen=True, slots=True)
class PointFrame:
    ts: float
    points: tuple[TrackedPoint, ...]


@dataclass(frozen=True, slots=True)
class Points:
    """Points for the frames a node sampled, oldest first; zones and lines read these."""

    camera_id: str
    frames: tuple[PointFrame, ...]


Box = tuple[float, float, float, float]  # x0, y0, x1, y1 as shares of the camera frame


@dataclass(frozen=True, slots=True)
class Detection:
    """One object found in one frame. ``score`` is None for models that give none."""

    label: str  # the prompt it matched, e.g. "glasses"
    score: float | None
    box: Box


@dataclass(frozen=True, slots=True)
class DetectionFrame:
    ts: float
    boxes: tuple[Detection, ...]


@dataclass(frozen=True, slots=True)
class Detections:
    """Boxes for the frames a detector sampled from one clip, oldest first.

    Empty ``frames`` means no new frame was due this tick.
    """

    camera_id: str
    model_id: str
    frames: tuple[DetectionFrame, ...]


@dataclass(frozen=True, slots=True)
class BoxEmbedding:
    detection: Detection
    vector: np.ndarray | None  # D float32 of length 1; None when the box was too small


@dataclass(frozen=True, slots=True)
class BoxEmbeddingFrame:
    ts: float
    items: tuple[BoxEmbedding, ...]


@dataclass(frozen=True, slots=True)
class BoxEmbeddings:
    """Boxes of the frames a detector looked at, each with a feature vector. Vectors of
    different models do not compare."""

    camera_id: str
    model: str  # catalogue id, e.g. dinov2-small
    device: str  # as set on the node, so a matcher loads the same copy
    model_id: str  # model files and revision
    frames: tuple[BoxEmbeddingFrame, ...]


@dataclass(frozen=True, slots=True)
class Crop:
    """A picture of part of the camera frame taken because of ``trigger``.

    ``frame_ts`` is when the picture was taken (the trigger time plus a set delay, or the
    nearest frame still at hand); ``region`` is the part of the camera frame it shows.
    """

    trigger: "Event"
    frame_ts: float
    image: np.ndarray  # H x W x 3, uint8, BGR
    region: Region
    more: tuple[np.ndarray, ...] = ()  # later frames of the same moment, oldest first


@dataclass(frozen=True, slots=True)
class Crops:
    camera_id: str
    items: tuple[Crop, ...]


@dataclass(frozen=True, slots=True)
class Answer:
    """What a vision model said about one crop, or why it said nothing (``error``)."""

    trigger: "Event"
    frame_ts: float
    question: str
    text: str
    model_id: str
    latency_s: float | None
    error: str | None = None
    call_id: str = field(default="", compare=False)  # in Results → Model calls; "" if not kept


@dataclass(frozen=True, slots=True)
class Count:
    """How many matching events so far (or in the last ``window_s`` seconds) at ``ts``."""

    ts: float
    value: int
    groups: dict[str, int]  # per zone, subject or track; empty when not grouping
    window_s: float | None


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
    """Event kinds from spec section 14, plus motion, zone, idle and duration events."""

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
    CAMERA_RECONNECTED = "camera_reconnected"
    COUNTED = "counted"  # one item a counter counted; the counter's name is the action
    RULE_TRIGGERED = "rule_triggered"
    MOTION_STARTED = "motion_started"
    MOTION_STOPPED = "motion_stopped"
    ZONE_ENTERED = "zone_entered"
    ZONE_EXITED = "zone_exited"
    ZONE_DWELL = "zone_dwell"  # stayed in a zone longer than a set time
    IDLE_STARTED = "idle_started"
    IDLE_ENDED = "idle_ended"
    DURATION_MEASURED = "duration_measured"  # seconds between two events, in evidence
    STATE_CHECKED = "state_checked"  # a vision model answered a yes/no question
    STATE_CHECK_FAILED = "state_check_failed"  # the question got no answer (error, timeout)
    TOUCHED = "touched"  # a point (e.g. a hand) began touching an object box
    RELEASED = "released"  # ... and stopped touching it
    SCHEDULED = "scheduled"  # a schedule node fired (every N seconds)
    # Confirmed state (logic.state_events): the first state after a start is not an action.
    STATE_ESTABLISHED = "state_established"
    STATE_CHANGED = "state_changed"  # a supported change between two confirmed values
    STATE_UNKNOWN = "state_unknown"  # expired, cleared, or the source session changed
    FUSION_CONFLICT = "fusion_conflict"  # cameras disagree and the policy cannot choose
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"  # too few valid sources in time
    INSPECTION_STARTED = "inspection_started"  # a trigger opened an inspection
    INSPECTION_RESOLVED = "inspection_resolved"  # passed, failed, unknown or missed
    # Continuous observation (select.continuous_window, logic.finalize_occurrences)
    COVERAGE_GAP = "coverage_gap"  # footage not analysed (dropped, too few frames, overload)
    COVERAGE_REPORT = "coverage_report"  # analysed time, failures and delay over a period
    OCCURRENCE_CONFIRMED = "occurrence_confirmed"  # one counted action, e.g. one release
    OCCURRENCE_UNCERTAIN = "occurrence_uncertain"  # seen but not confirmed, or ambiguous


class VerificationStatus(StrEnum):
    NOT_APPLICABLE = "not_applicable"
    VERIFIED = "verified"
    DEVIATION = "deviation"
    UNKNOWN = "unknown"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNSUPPORTED = "unsupported"
    MISSED = "missed"  # a required check never got its evidence before its deadline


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
    # Domain-neutral "who/what and where", so the same logic and metrics work in a
    # factory, a shop or a public space. subject: kind of thing ("person", "hand:right",
    # "object:cart"); track_id: which one of them, stable while tracked; zone_id: where.
    subject: str | None = None
    track_id: str | None = None
    zone_id: str | None = None
    # The node that first emitted it; the engine fills it in (nodes passing events on keep it).
    node_id: str | None = None
    # In memory only (never stored, never compared): the model calls behind it.
    call_ids: tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        for name, limit in FILTER_TEXT_LIMITS.items():
            check_filter_text(name, getattr(self, name), limit)


# Event text fields that filters match, with their database column sizes.
FILTER_TEXT_LIMITS = {"subject": 128, "track_id": 64, "zone_id": 64, "observed_action": 256,
                      "camera_id": 64}


def check_filter_text(name: str, value: str | None, limit: int) -> None:
    """Refuse text the database cannot store or compare like Python does: too long for its
    column, or with control characters, surrogates or unassigned code points (SQLite GLOB
    stops at NUL and treats some code points as equal)."""
    if value is None:
        return
    if len(value) > limit:
        raise ValueError(f"{name} is longer than {limit} characters")
    if any(unicodedata.category(ch) in ("Cc", "Cs", "Cn") for ch in value):
        raise ValueError(f"{name} holds a control or unassigned character")
