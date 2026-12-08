"""Replay recorded observations through a graph, deterministically (no camera, no model).

An observation file is JSON lines: a header first, then one observation per line::

    {"kind": "observation-replay", "schema_version": 1, "synthetic": true, "description": "..."}
    {"kind": "observation", "monitor_id": "lid", "entity_id": "item-1", "camera_id": "cam0", ...}

``synthetic: true`` marks hand-written test fixtures: every observation, state and event
derived from them says so, and none of it counts as a model result. Files exported from
real runs say ``synthetic: false``.

The graph reads the file through ``input.observations`` nodes. An observation becomes
available at its ``completed_ts`` (when its answer was ready), so late and out-of-order
answers replay as they happened. Ticks run every ``stride_s`` from the first available
observation until ``tail_s`` after the last, so timeouts and expiry still fire.
"""

import dataclasses
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from app.platform.context import ExecutionMode, Services
from app.platform.engine import Engine, TickResult
from app.platform.graph import CompiledGraph
from app.platform.observations import SCHEMA_VERSION, Observation

FILE_KIND: Final = "observation-replay"
MAX_OBSERVATIONS: Final = 100_000  # per file
MAX_TICKS: Final = 1_000_000  # per replay


class ReplayError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ObservationFile:
    synthetic: bool
    description: str
    observations: tuple[Observation, ...]


def load_observations(path: Path) -> ObservationFile:
    """Read and check an observation file; raises ``ReplayError`` with the line number."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError) as exc:
        raise ReplayError(f"cannot read {path}: {exc}") from exc
    return parse_observations(lines, str(path))


def parse_observations(lines: Iterable[str], name: str = "observations") -> ObservationFile:
    header: dict[str, Any] | None = None
    observations: list[Observation] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("each line must be a JSON object")
            if header is None:
                if record.get("kind") != FILE_KIND:
                    raise ValueError(f"the first line must be the header with kind {FILE_KIND!r}")
                if record.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
                    raise ValueError(f"unsupported schema_version {record['schema_version']!r}")
                if not isinstance(record.get("synthetic"), bool):
                    raise ValueError("the header must say synthetic: true or false")
                header = record
                continue
            if record.get("kind") != "observation":
                raise ValueError(f"unknown record kind {record.get('kind')!r}")
            if len(observations) >= MAX_OBSERVATIONS:
                raise ValueError(f"more than {MAX_OBSERVATIONS} observations")
            observations.append(Observation.from_dict(record, synthetic=header["synthetic"]))
        except (ValueError, KeyError, TypeError) as exc:
            raise ReplayError(f"{name} line {number}: {exc}") from exc
    if header is None:
        raise ReplayError(f"{name}: empty file (no header)")
    return ObservationFile(header["synthetic"], str(header.get("description") or ""),
                           tuple(observations))


def dump_observations(observations: Iterable[Observation], *, synthetic: bool,
                      description: str = "") -> str:
    """The file text for ``observations`` (e.g. exported from a real run)."""
    lines = [json.dumps({"kind": FILE_KIND, "schema_version": SCHEMA_VERSION,
                         "synthetic": synthetic, "description": description})]
    lines += [json.dumps({"kind": "observation", **o.to_dict()}) for o in observations]
    return "\n".join(lines) + "\n"


class ObservationReplay:
    """Hands out observations by availability time, once per reader (node)."""

    def __init__(self, observations: Iterable[Observation]) -> None:
        self._items = sorted(observations, key=lambda o: o.completed_ts)  # stable
        self._next: dict[str, int] = {}

    def due(self, reader_id: str, until_ts: float) -> list[Observation]:
        start = index = self._next.get(reader_id, 0)
        while index < len(self._items) and self._items[index].completed_ts <= until_ts:
            index += 1
        self._next[reader_id] = index
        return self._items[start:index]

    @property
    def first_ts(self) -> float | None:
        return self._items[0].completed_ts if self._items else None

    @property
    def last_ts(self) -> float | None:
        return self._items[-1].completed_ts if self._items else None


def replay(compiled: CompiledGraph, observations: Iterable[Observation], *,
           services: Services | None = None, stride_s: float = 0.5, tail_s: float = 5.0,
           mode: ExecutionMode = ExecutionMode.PREVIEW,
           on_tick: Callable[[TickResult], None] | None = None) -> int:
    """Tick ``compiled`` over the observations; returns the number of ticks. Preview by
    default, so nothing is stored or sent."""
    if stride_s <= 0 or tail_s < 0:
        raise ReplayError("stride must be above 0 and tail at least 0")
    reader = ObservationReplay(observations)
    if reader.first_ts is None or reader.last_ts is None:
        return 0
    base = services or Services()
    engine = Engine(compiled, dataclasses.replace(base, observations=reader), mode)
    first, end = reader.first_ts, reader.last_ts + tail_s
    count = int((end - first) / stride_s) + 1
    if count > MAX_TICKS:
        raise ReplayError(f"{count} ticks: more than {MAX_TICKS}; use a larger stride")
    try:
        for k in range(count):
            result = engine.tick(first + k * stride_s)
            if on_tick:
                on_tick(result)
    finally:
        engine.close()
    return count

