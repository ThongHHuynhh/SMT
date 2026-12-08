"""Continuous observation windows (plan: docs/vlm-fusion-plan.md, Part 2).

``select.continuous_window`` cuts the camera into windows of ``window_s`` every
``stride_s`` (they overlap by ``window_s - stride_s``), samples ``frames`` pictures from each,
and hands them to a perception block with stable window and frame ids and the capture time
of every frame. Each window "owns" the stride after its start for coverage: a window that is
dropped, has too few frames or was no longer in the buffer becomes a ``coverage_gap`` event
for that span, so nobody can claim unseen footage was analysed.

Policies:
- ``live``: the newest window wins; an older one still waiting is dropped and reported.
- ``complete``: windows wait in order (at most ``max_queue``) and go out only while the
  model queue has room; a window that does not fit is reported, never silently lost. Full
  coverage of a recording is a file run (``vi run`` / ``vi run-station``).
"""

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

from app.nodes.ask import cut
from app.nodes.logic import SafeName
from app.platform.context import NodeContext, NodeSkip
from app.platform.observations import (
    EvidenceBatch,
    EvidenceItem,
    FrameRef,
    Provenance,
    evidence_id,
    frame_id_for,
    policy_version,
    short_hash,
)
from app.platform.registry import Port, Stage, node
from app.platform.types import Clip, Event, EventCategory, PortType, Region

log = logging.getLogger(__name__)

MAX_WINDOWS_PER_TICK = 64  # catching up after a pause: the rest is reported skipped
MODEL_ROOM = 2  # complete policy: send only while fewer jobs than this wait for the model


class ContinuousParams(BaseModel):
    monitor_id: SafeName = Field(default="monitor", description="Monitor name.")
    entity_id: SafeName = Field(default="station", description=(
        "What the windows are about (a place or item); occurrences are kept per entity."))
    window_s: float = Field(default=4.0, ge=0.5, le=30, description="Seconds per window.")
    stride_s: float = Field(default=2.0, ge=0.2, le=30, description=(
        "Seconds between window starts; overlap = window - stride."))
    frames: int = Field(default=6, ge=1, le=16, description=(
        "Pictures per window, at least; the sampling period also divides the stride, so "
        "overlapping windows share frames (a window may hold a few more)."))
    min_frames: int = Field(default=3, ge=1, le=16, description=(
        "Fewer captured frames than this: the window is reported, not analysed."))
    context_frames: int = Field(default=0, ge=0, le=4, description=(
        "Extra pictures from just before the window, marked as context."))
    context_s: float = Field(default=2.0, ge=0, le=10,
                             description="Seconds before the window the context comes from.")
    policy: Literal["live", "complete"] = Field(default="live", description=(
        "live: newest window first, older waiting ones dropped and reported. complete: "
        "windows in order while the model keeps up; what does not fit is reported."))
    max_queue: int = Field(default=8, ge=1, le=64,
                           description="complete: windows waiting at most (they hold pictures).")
    max_gap_s: float = Field(default=1.0, gt=0, le=30, description=(
        "A hole between frames longer than this is a gap inside the window."))
    x: float = Field(default=0.0, ge=0, lt=1, description="Left edge, share of width.")
    y: float = Field(default=0.0, ge=0, lt=1, description="Top edge, share of height.")
    width: float = Field(default=1.0, gt=0, le=1, description="Share of width.")
    height: float = Field(default=1.0, gt=0, le=1, description="Share of height.")
    max_side: int = Field(default=512, ge=64, le=1536,
                          description="Longest side of each picture in pixels.")

    @model_validator(mode="after")
    def _consistent(self) -> "ContinuousParams":
        if self.x + self.width > 1 + 1e-9 or self.y + self.height > 1 + 1e-9:
            raise ValueError("region must lie inside the frame")
        if self.min_frames > self.frames:
            raise ValueError("min_frames is above frames")
        if self.stride_s > self.window_s:
            raise ValueError("stride_s above window_s would leave footage between windows "
                             "unanalysed")
        return self


@dataclass(slots=True)
class ContinuousState:
    next_start: float | None = None
    session: str | None = None
    last_end: float | None = None
    queue: deque[EvidenceItem] = field(default_factory=deque)
    made: int = 0
    sent: int = 0
    dropped: int = 0  # windows (or spans) reported as not analysed
    skipped_s: float = 0.0


def _grid(t: float, stride: float) -> float:
    return float(np.floor(t / stride) * stride)


def _gap_event(ctx: NodeContext, params: ContinuousParams, camera: str, session: str,
               start: float, end: float, reason: str, window_id: str | None = None) -> Event:
    return Event(EventCategory.COVERAGE_GAP, start, camera,
                 event_id=short_hash([ctx.node_id, camera, session, round(start, 6), reason], 32),
                 observed_action=params.monitor_id, track_id=params.entity_id[:64],
                 subject="coverage",
                 evidence={"monitor_id": params.monitor_id, "start": start, "end": end,
                           "seconds": round(max(0.0, end - start), 3), "reason": reason,
                           "window_id": window_id, "source_session": session})


def sample_period(params: "ContinuousParams") -> float:
    """Seconds between sampled frames: at most window / (frames - 1), and dividing the
    stride, so every window starts on the grid and overlapping windows pick the very same
    frames. A window then holds window / period + 1 pictures (at least ``frames``)."""
    if params.frames <= 1:
        return params.window_s
    most = params.window_s / (params.frames - 1)
    return params.stride_s / float(np.ceil(params.stride_s / most - 1e-9))


def _pick_grid(times: np.ndarray, lo: float, hi: float, period: float) -> list[int]:
    """The frame nearest each multiple of ``period`` in [lo, hi] (distinct, in order)."""
    inside = np.nonzero((times >= lo - 1e-9) & (times <= hi + 1e-9))[0]
    if len(inside) == 0:
        return []
    first = np.ceil((lo - 1e-9) / period) * period
    picked: list[int] = []
    for t in first + period * np.arange(int((hi - first) / period + 1e-9) + 1):
        best = int(inside[int(np.argmin(np.abs(times[inside] - t)))])
        if abs(float(times[best]) - t) <= period / 2 + 1e-9 and best not in picked:
            picked.append(best)
    return sorted(picked)


def _pick(times: np.ndarray, lo: float, hi: float, count: int) -> list[int]:
    """Up to ``count`` distinct frame indices with lo <= t <= hi, spread evenly (context)."""
    inside = np.nonzero((times >= lo - 1e-9) & (times <= hi + 1e-9))[0]
    if len(inside) == 0 or count <= 0:
        return []
    if len(inside) <= count:
        return [int(i) for i in inside]
    picked: list[int] = []
    for t in np.linspace(lo, hi, count):
        best = int(inside[int(np.argmin(np.abs(times[inside] - t)))])
        if best not in picked:
            picked.append(best)
    return sorted(picked)


def _window(ctx: NodeContext, params: ContinuousParams, clip: Clip, start: float
            ) -> tuple[EvidenceItem | None, str]:
    end = start + params.window_s
    times = clip.timestamps
    main = _pick_grid(times, start, end, sample_period(params))
    if len(main) < params.min_frames:
        return None, f"too few frames ({len(main)} of {params.min_frames})"
    context = _pick(times, start - params.context_s, start - 1e-6, params.context_frames) \
        if params.context_frames else []
    region: Region = (params.x, params.y, params.width, params.height)
    images, refs = [], []
    for index in [*context, *main]:
        image, shown = cut(clip, index, region, params.max_side)
        ts = float(times[index])
        images.append(image)
        refs.append(FrameRef(clip.camera_id, clip.session, ts, shown,
                             frame_id=frame_id_for(clip.camera_id, clip.session, ts)))
    in_window = times[(times >= start - 1e-9) & (times <= end + 1e-9)]
    holes = np.diff(in_window) if len(in_window) > 1 else np.array([])
    gaps = tuple((float(in_window[k]), float(in_window[k + 1]))
                 for k in np.nonzero(holes > params.max_gap_s)[0])
    steps = np.diff(times)
    period = float(np.median(steps)) if len(steps) else params.window_s
    expected = max(1.0, params.window_s / period) if period > 0 else 1.0
    window_id = short_hash([params.monitor_id, clip.camera_id, clip.session, round(start, 6),
                            params.window_s], 24)
    services = ctx.services
    item = EvidenceItem(
        evidence_id=evidence_id(refs), request_id=short_hash([ctx.node_id, window_id], 32),
        monitor_id=params.monitor_id, station_id=services.station_id,
        entity_id=params.entity_id, camera_id=clip.camera_id, source_session=clip.session,
        frames=tuple(refs), t_start=float(times[main[0]]), t_end=float(times[main[-1]]),
        uncertainty_s=round(period / 2, 4),
        provenance=Provenance(node_id=ctx.node_id, graph_hash=services.graph_hash,
                              deployment_revision=services.deployment_revision,
                              pack=services.node_packs.get(ctx.node_id),
                              policy_version=policy_version(params)),
        window_id=window_id, gaps=gaps, available=round(min(1.0, len(in_window) / expected), 3),
        context_frames=len(context), images=tuple(images))
    return item, ""


def _view(state: ContinuousState, params: BaseModel) -> Any:
    return {"kind": "windows", "made": state.made, "sent": state.sent, "waiting": len(state.queue),
            "dropped": state.dropped, "skipped_s": round(state.skipped_s, 3)}


@node("select.continuous_window", stage=Stage.PREPROCESS, title="Continuous windows",
      params=ContinuousParams, state=lambda params: ContinuousState(), view=_view,
      inputs=(Port("clip", PortType.CLIP, description=(
          "Camera window at least window + context seconds long, not thinned (Camera "
          "window: Sample fps empty), so overlapping windows pick the same frames.")),),
      outputs=(Port("evidence", PortType.EVIDENCE, description=(
          "One window per tick at most, with window and frame ids and capture times.")),
               Port("events", PortType.EVENTS, description=(
                   "coverage_gap for every span not analysed, with the reason."))))
def continuous_window(ctx: NodeContext, inputs: dict, params: ContinuousParams) -> dict:
    """Windows of the camera every stride for continuous observation, without a trigger.

    The same task is asked of every window. Overlapping windows share frame ids, so the
    same frames seen twice are recognised later. Footage that is not analysed (dropped in
    live mode, too few frames, gone from the buffer, model too slow) is reported as a
    coverage gap for its span.
    """
    state: ContinuousState = ctx.state
    clip: Clip = inputs["clip"]
    need = params.window_s + (params.context_s if params.context_frames else 0.0)
    if clip.t_end - clip.t_start + 1e-6 < need * 0.5 and state.next_start is None:
        raise NodeSkip("camera window shorter than the observation window")
    events: list[Event] = []
    if (state.session is not None and clip.session != state.session) or \
            (state.last_end is not None and clip.t_end < state.last_end):
        for item in state.queue:  # pictures from before a reconnect are never used
            events.append(_gap_event(ctx, params, item.camera_id, item.source_session,
                                     item.t_start, item.t_start + params.stride_s,
                                     "source restarted", item.window_id))
        state.dropped += len(state.queue)
        state.queue.clear()
        state.next_start = None
    state.session, state.last_end = clip.session, clip.t_end
    if state.next_start is None:  # live: from the newest window; complete: from the oldest
        if params.policy == "complete":
            first = clip.t_start
        else:
            first = max(clip.t_start, clip.t_end - params.window_s)
        start = _grid(first, params.stride_s)
        if start < clip.t_start - 1e-9:  # the grid point before the first frame: the next
            start += params.stride_s
        state.next_start = start
    made = 0
    while state.next_start + params.window_s <= clip.t_end + 1e-9:
        start = state.next_start
        state.next_start = start + params.stride_s
        if made >= MAX_WINDOWS_PER_TICK:
            behind = _grid(clip.t_end - params.window_s, params.stride_s)
            events.append(_gap_event(ctx, params, clip.camera_id, clip.session, start, behind,
                                     "too far behind: windows skipped"))
            state.skipped_s += max(0.0, behind - start)
            state.next_start = max(behind, start + params.stride_s)
            break  # the newest windows are made on the next tick
        made += 1
        reason = ""
        window: EvidenceItem | None = None
        if start < clip.t_start - 1e-6:
            reason = "frames no longer in the buffer"
        else:
            window, reason = _window(ctx, params, clip, start)
        if window is None:
            events.append(_gap_event(ctx, params, clip.camera_id, clip.session, start,
                                     start + params.stride_s, reason))
            state.dropped += 1
            state.skipped_s += params.stride_s
            continue
        state.made += 1
        if params.policy == "live":
            for old in state.queue:
                events.append(_gap_event(ctx, params, old.camera_id, old.source_session,
                                         old.t_start, old.t_start + params.stride_s,
                                         "live: replaced by a newer window", old.window_id))
            state.dropped += len(state.queue)
            state.skipped_s += params.stride_s * len(state.queue)
            state.queue.clear()
            state.queue.append(window)
        elif len(state.queue) >= params.max_queue:
            events.append(_gap_event(ctx, params, window.camera_id, window.source_session,
                                     start, start + params.stride_s,
                                     "complete: queue full (model too slow)", window.window_id))
            state.dropped += 1
            state.skipped_s += params.stride_s
        else:
            state.queue.append(window)
    out: dict[str, Any] = {}
    if events:
        out["events"] = sorted(events, key=lambda e: e.ts)
    load = ctx.services.async_load
    room = params.policy == "live" or load is None or load() < MODEL_ROOM
    if state.queue and room:
        sent = state.queue.pop() if params.policy == "live" else state.queue.popleft()
        state.sent += 1
        out["evidence"] = EvidenceBatch((sent,))
    if not out:
        raise NodeSkip("no window due")
    return out
