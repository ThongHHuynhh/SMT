"""Typed records for VLM observations, fusion and confirmed state (plan: docs/vlm-fusion-plan.md).

The chain is evidence -> prediction -> observation -> (fused observation) -> state update.
Each port carries a versioned batch (``schema_version`` + ``items``). The application
fills identity (request, monitor, station, entity, cycle, inspection), time (frame times,
observation interval, completion time, clock, uncertainty) and provenance (graph, model,
prompt, answer schema, policy); a vision model only supplies the answer text.

Rules every consumer keeps:
- ``validity`` other than ``valid`` means "no value": unknown is never false.
- Time is the observation interval on its clock, never when the answer arrived.
- ``evidence_ids`` say which frames back a record; confirmation counts distinct ids.
- A fused record has camera ``@fused`` (not a camera) and keeps every source in ``sources``.
- ``synthetic`` marks test fixtures; their results never count as model accuracy.

Record and field names are part of the stored and replayed contract: add, never rename.
"""

import hashlib
import json
import math
import uuid
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from typing import Any, ClassVar, Final, Generic, TypeVar

import numpy as np
from pydantic import BaseModel

from app.platform.types import Event, PortType, Region

SCHEMA_VERSION: Final = 1
FUSED_CAMERA: Final = "@fused"  # camera id of fused records: several cameras, none claimed
MAX_TEXT: Final = 500  # raw answer text kept per prediction

Value = bool | float | str | None


class Validity(StrEnum):
    VALID = "valid"  # the answer was read as a value
    INVALID = "invalid"  # an answer came but did not fit the answer schema (truncated, extra)
    UNOBSERVABLE = "unobservable"  # the model said it cannot see it (occluded, out of view)
    FAILED = "failed"  # no answer: timeout, crash, refused job, model missing


class Clock(StrEnum):
    SOURCE = "source"  # the camera's own clock: file seconds for a recording
    STATION = "station"  # the station timeline: wall clock, or file time + explicit offset


class ValueType(StrEnum):
    BOOL = "bool"
    NUMBER = "number"
    CHOICE = "choice"


class Transition(StrEnum):
    NONE = "none"  # no change this update
    ESTABLISHED = "established"  # first confirmed state after start, reconnect or redeploy
    CHANGED = "changed"  # a supported change from one confirmed value to another
    EXPIRED = "expired"  # no supporting evidence for too long: back to unknown
    CLEARED = "cleared"  # the clearing rule fired: back to unknown
    RESET = "reset"  # source session changed or the engine restarted: back to unknown


class SourceRole(StrEnum):
    SUPPORTING = "supporting"  # valid and agrees with the outcome
    CONTRADICTING = "contradicting"  # valid and disagrees
    UNUSABLE = "unusable"  # answered, but invalid or unobservable
    STALE = "stale"  # arrived after its group was decided, or too old
    MISSING = "missing"  # a required camera gave nothing in time


class FusionOutcome(StrEnum):
    AGREE = "agree"  # the policy's sources agree
    RESOLVED = "resolved"  # a value chosen by policy (preferred source) despite contradiction
    CONFLICT = "conflict"  # valid sources disagree and the policy cannot choose
    INSUFFICIENT = "insufficient"  # not enough valid sources for the policy


# --- identity and provenance --------------------------------------------------------------


def new_id() -> str:
    return uuid.uuid4().hex


def short_hash(payload: Any, length: int = 16) -> str:
    """Stable hash of JSON-able ``payload`` (keys sorted)."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:length]


def inspection_id_for(trigger_event_id: str) -> str:
    """The inspection a trigger event opens: the same id wherever it is computed (Evidence
    window, Correlate events), so asynchronous answers find their inspection."""
    return f"insp-{short_hash(trigger_event_id, 24)}"


def policy_version(params: BaseModel) -> str:
    """Version of a node's settings: changes whenever any setting changes."""
    return short_hash(params.model_dump(mode="json"))


@dataclass(frozen=True, slots=True)
class Provenance:
    """Where a record came from. Fields a stage does not know stay None."""

    node_id: str = ""
    graph_hash: str | None = None
    deployment_revision: int | None = None
    pack: str | None = None  # pack id@version that inserted the node
    model_id: str | None = None  # model and revision as the model reported it
    prompt_version: str | None = None
    answer_schema: str | None = None  # e.g. "bool@1", "choice:open|closed@1"
    policy_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "Provenance":
        raw = raw or {}
        return cls(**{f.name: raw[f.name] for f in fields(cls) if f.name in raw})


@dataclass(frozen=True, slots=True)
class FrameRef:
    """One frame behind a record: camera, source session, its time and the region cut."""

    camera_id: str
    source_session: str
    ts: float
    region: Region  # actually shown, after clipping to the frame
    seq: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"camera_id": self.camera_id, "source_session": self.source_session,
                "ts": self.ts, "region": list(self.region), "seq": self.seq}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "FrameRef":
        region = tuple(float(v) for v in raw["region"])
        if len(region) != 4:
            raise ValueError("frame region needs 4 numbers")
        return cls(str(raw["camera_id"]), str(raw["source_session"]), _finite(raw["ts"], "ts"),
                   (region[0], region[1], region[2], region[3]), raw.get("seq"))


def evidence_id(frames: Sequence[FrameRef]) -> str:
    """Same frames (camera, session, time, region) -> same id, whoever analyses them."""
    return short_hash([[f.camera_id, f.source_session, round(f.ts, 6),
                        [round(v, 6) for v in f.region]] for f in frames], 32)


# --- records ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    """Frames to ask about, with everything needed to trace the answer back to them."""

    evidence_id: str
    request_id: str
    monitor_id: str
    station_id: str
    entity_id: str
    camera_id: str
    source_session: str
    frames: tuple[FrameRef, ...]
    t_start: float
    t_end: float
    clock: Clock = Clock.SOURCE
    uncertainty_s: float = 0.0  # how far the true moment may lie outside [t_start, t_end]
    cycle_id: str | None = None
    inspection_id: str | None = None
    trigger_event_id: str | None = None
    provenance: Provenance = Provenance()
    # In memory only: never stored, never compared.
    images: tuple[np.ndarray, ...] = field(default=(), compare=False, repr=False)
    trigger: Event | None = field(default=None, compare=False, repr=False)

    def without_images(self) -> "EvidenceItem":
        return replace(self, images=())

    def to_dict(self) -> dict[str, Any]:
        return {"evidence_id": self.evidence_id, "request_id": self.request_id,
                "monitor_id": self.monitor_id, "station_id": self.station_id,
                "entity_id": self.entity_id, "camera_id": self.camera_id,
                "source_session": self.source_session,
                "frames": [f.to_dict() for f in self.frames], "t_start": self.t_start,
                "t_end": self.t_end, "clock": self.clock.value,
                "uncertainty_s": self.uncertainty_s, "cycle_id": self.cycle_id,
                "inspection_id": self.inspection_id, "trigger_event_id": self.trigger_event_id,
                "provenance": self.provenance.to_dict()}


@dataclass(frozen=True, slots=True)
class Prediction:
    """What the model answered about one evidence item, or why it did not (``error``)."""

    request_id: str
    evidence: EvidenceItem  # without images
    predicate: str
    value_type: ValueType
    raw_text: str
    model_id: str
    prompt_version: str
    answer_schema: str
    latency_s: float | None
    completed_ts: float  # when the answer was ready (wall clock); never the observation time
    attempt: int = 1
    error: str | None = None
    choices: tuple[str, ...] = ()  # the allowed answers of a choice question


@dataclass(frozen=True, slots=True)
class SourceRef:
    """One camera's part in a fused record."""

    camera_id: str
    role: SourceRole
    observation_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    value: Value = None

    def to_dict(self) -> dict[str, Any]:
        return {"camera_id": self.camera_id, "role": self.role.value,
                "observation_ids": list(self.observation_ids),
                "evidence_ids": list(self.evidence_ids), "value": self.value}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SourceRef":
        return cls(str(raw["camera_id"]), SourceRole(raw["role"]),
                   tuple(raw.get("observation_ids") or ()), tuple(raw.get("evidence_ids") or ()),
                   _value(raw.get("value")))


@dataclass(frozen=True, slots=True)
class Observation:
    """A checked answer: a typed value for one predicate of one entity over a time interval,
    or why there is none (``validity`` + ``reason``)."""

    observation_id: str
    request_id: str
    monitor_id: str
    station_id: str
    entity_id: str
    camera_id: str  # FUSED_CAMERA for fused records
    source_session: str
    predicate: str
    value: Value  # None unless validity is valid
    value_type: ValueType
    validity: Validity
    t_start: float  # observation interval on ``clock``
    t_end: float
    completed_ts: float  # when the answer was ready (wall clock)
    clock: Clock = Clock.SOURCE
    uncertainty_s: float = 0.0
    reason: str = ""
    cycle_id: str | None = None
    inspection_id: str | None = None
    trigger_event_id: str | None = None
    evidence_ids: tuple[str, ...] = ()
    frames: tuple[FrameRef, ...] = ()
    sources: tuple[SourceRef, ...] = ()  # fused records only
    outcome: FusionOutcome | None = None  # fused records only
    provenance: Provenance = Provenance()
    synthetic: bool = False  # a test fixture, never a model result
    local_entity_id: str | None = None  # the camera's own name for it, before association

    def __post_init__(self) -> None:
        if self.validity is not Validity.VALID and self.value is not None:
            raise ValueError("only a valid observation has a value")
        if self.validity is Validity.VALID and self.value is None:
            raise ValueError("a valid observation needs a value")
        if not (math.isfinite(self.t_start) and math.isfinite(self.t_end)):
            raise ValueError("observation interval must be finite")
        if self.t_end < self.t_start:
            raise ValueError("observation interval ends before it starts")

    @property
    def valid(self) -> bool:
        return self.validity is Validity.VALID

    @property
    def fused(self) -> bool:
        return self.camera_id == FUSED_CAMERA

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "observation_id": self.observation_id,
                "request_id": self.request_id, "monitor_id": self.monitor_id,
                "station_id": self.station_id, "entity_id": self.entity_id,
                "camera_id": self.camera_id, "source_session": self.source_session,
                "predicate": self.predicate, "value": self.value,
                "value_type": self.value_type.value, "validity": self.validity.value,
                "t_start": self.t_start, "t_end": self.t_end, "completed_ts": self.completed_ts,
                "clock": self.clock.value, "uncertainty_s": self.uncertainty_s,
                "reason": self.reason, "cycle_id": self.cycle_id,
                "inspection_id": self.inspection_id, "trigger_event_id": self.trigger_event_id,
                "evidence_ids": list(self.evidence_ids),
                "frames": [f.to_dict() for f in self.frames],
                "sources": [s.to_dict() for s in self.sources],
                "outcome": self.outcome.value if self.outcome else None,
                "provenance": self.provenance.to_dict(), "synthetic": self.synthetic,
                "local_entity_id": self.local_entity_id}

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, synthetic: bool = False) -> "Observation":
        version = raw.get("schema_version", SCHEMA_VERSION)
        if version != SCHEMA_VERSION:
            raise ValueError(f"unsupported observation schema_version {version!r}")
        value_type = ValueType(raw["value_type"])
        validity = Validity(raw.get("validity", Validity.VALID))
        value = _typed(raw.get("value"), value_type) if validity is Validity.VALID else None
        outcome = raw.get("outcome")
        return cls(
            observation_id=str(raw.get("observation_id") or new_id()),
            request_id=str(raw.get("request_id") or ""),
            monitor_id=str(raw["monitor_id"]), station_id=str(raw.get("station_id") or ""),
            entity_id=str(raw["entity_id"]), camera_id=str(raw["camera_id"]),
            source_session=str(raw.get("source_session") or ""),
            predicate=str(raw["predicate"]), value=value, value_type=value_type,
            validity=validity, t_start=_finite(raw["t_start"], "t_start"),
            t_end=_finite(raw["t_end"], "t_end"),
            completed_ts=_finite(raw.get("completed_ts", raw["t_end"]), "completed_ts"),
            clock=Clock(raw.get("clock", Clock.SOURCE)),
            uncertainty_s=_finite(raw.get("uncertainty_s", 0.0), "uncertainty_s"),
            reason=str(raw.get("reason") or "")[:MAX_TEXT], cycle_id=raw.get("cycle_id"),
            inspection_id=raw.get("inspection_id"),
            trigger_event_id=raw.get("trigger_event_id"),
            evidence_ids=tuple(str(e) for e in raw.get("evidence_ids") or ()),
            frames=tuple(FrameRef.from_dict(f) for f in raw.get("frames") or ()),
            sources=tuple(SourceRef.from_dict(s) for s in raw.get("sources") or ()),
            outcome=FusionOutcome(outcome) if outcome else None,
            provenance=Provenance.from_dict(raw.get("provenance")),
            synthetic=bool(raw.get("synthetic", False)) or synthetic,
            local_entity_id=raw.get("local_entity_id"))


@dataclass(frozen=True, slots=True)
class StateUpdate:
    """The confirmed state of one predicate of one entity, after this tick.

    ``state`` is None while unknown. ``candidate`` is a value gathering support toward
    confirmation (``progress`` of ``needed`` distinct pieces of evidence, held since
    ``candidate_since``)."""

    monitor_id: str
    station_id: str
    entity_id: str
    predicate: str
    ts: float  # tick time of this update
    state: Value
    transition: Transition
    previous: Value = None
    effective_ts: float | None = None  # when the current state began (first supporting evidence)
    confirmed_ts: float | None = None  # when it was confirmed
    last_supported_ts: float | None = None  # end of the newest supporting observation
    expires_ts: float | None = None  # unknown after this without new support
    candidate: Value = None
    progress: int = 0
    needed: int = 0
    candidate_since: float | None = None
    supporting: tuple[str, ...] = ()  # observation ids behind the state (newest last)
    contradicting: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    cycle_id: str | None = None
    reason: str = ""
    provenance: Provenance = Provenance()
    synthetic: bool = False
    cameras: tuple[str, ...] = ()  # cameras behind the supporting observations
    gap_s: float | None = None  # transition from unknown: how long the state was unknown

    @property
    def known(self) -> bool:
        return self.state is not None

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "monitor_id": self.monitor_id,
                "station_id": self.station_id, "entity_id": self.entity_id,
                "predicate": self.predicate, "ts": self.ts, "state": self.state,
                "transition": self.transition.value, "previous": self.previous,
                "effective_ts": self.effective_ts, "confirmed_ts": self.confirmed_ts,
                "last_supported_ts": self.last_supported_ts, "expires_ts": self.expires_ts,
                "candidate": self.candidate, "progress": self.progress, "needed": self.needed,
                "candidate_since": self.candidate_since, "supporting": list(self.supporting),
                "contradicting": list(self.contradicting),
                "evidence_ids": list(self.evidence_ids), "cycle_id": self.cycle_id,
                "reason": self.reason, "provenance": self.provenance.to_dict(),
                "synthetic": self.synthetic, "cameras": list(self.cameras), "gap_s": self.gap_s}


# --- batches ------------------------------------------------------------------------------

T = TypeVar("T")
B = TypeVar("B", bound="Batch[Any]")


@dataclass(frozen=True, slots=True)
class Batch(Generic[T]):
    """A port payload: records in order plus the schema version they follow."""

    items: tuple[T, ...] = ()
    schema_version: int = SCHEMA_VERSION
    port_type: ClassVar[PortType]

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported {self.port_type.value} schema_version "
                             f"{self.schema_version!r}")

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[T]:
        return iter(self.items)

    @classmethod
    def merge(cls: type[B], batches: Iterable[B]) -> B:
        """One batch holding every item, in order (async results of several jobs)."""
        items: list[Any] = []
        for batch in batches:
            if not isinstance(batch, cls):
                raise TypeError(f"cannot merge {type(batch).__name__} into {cls.__name__}")
            items.extend(batch.items)
        return cls(tuple(items))


@dataclass(frozen=True, slots=True)
class EvidenceBatch(Batch[EvidenceItem]):
    port_type: ClassVar[PortType] = PortType.EVIDENCE


@dataclass(frozen=True, slots=True)
class PredictionBatch(Batch[Prediction]):
    port_type: ClassVar[PortType] = PortType.PREDICTIONS


@dataclass(frozen=True, slots=True)
class ObservationBatch(Batch[Observation]):
    port_type: ClassVar[PortType] = PortType.OBSERVATIONS


@dataclass(frozen=True, slots=True)
class StateBatch(Batch[StateUpdate]):
    port_type: ClassVar[PortType] = PortType.STATES


BATCH_TYPES: dict[PortType, type[Batch[Any]]] = {
    b.port_type: b for b in (EvidenceBatch, PredictionBatch, ObservationBatch, StateBatch)}


# --- helpers ------------------------------------------------------------------------------


def value_text(value: Value) -> str:
    """A value as text for comparing and filtering: true / false, 3, or the choice."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    return "" if value is None else str(value)


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _value(raw: Any) -> Value:
    if raw is None or isinstance(raw, bool | str):
        return raw
    return _finite(raw, "value")


def _typed(raw: Any, value_type: ValueType) -> Value:
    """A stored value as its declared type; anything else is refused."""
    if value_type is ValueType.BOOL:
        if not isinstance(raw, bool):
            raise ValueError("a bool observation needs true or false")
        return raw
    if value_type is ValueType.NUMBER:
        return _finite(raw, "value")
    if not isinstance(raw, str) or not raw:
        raise ValueError("a choice observation needs a text value")
    return raw
