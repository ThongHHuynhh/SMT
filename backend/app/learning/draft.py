"""Draft step labels for a video with a vision model (F4), for a person to correct.

A frame is taken every ``every_s`` seconds and the model is asked which of the
procedure's steps it shows (numbered list, answer with the number). Answers are
smoothed with a majority vote over ``smooth`` neighbouring frames, merged into
segments, and segments shorter than ``min_s`` are dropped. The draft is never saved
by itself: the Label page loads it as unsaved segments.

One picture cannot show motion, so steps that look alike in a still frame (rotate
vs flip) are where a draft needs the most correction. Step descriptions on the
procedure help the model.
"""

import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.library.annotations import Procedure
from app.models.vlm import VisionModel
from app.runtime.sources import VideoFileSource

from .service import Cancelled

NONE = ""  # no step
ANSWER_TIMEOUT_S = 120.0
_NUMBER = re.compile(r"\d+")


def question(procedure: Procedure) -> str:
    lines = [f"{i}. {s.name}" + (f": {s.description}" if s.description else "")
             for i, s in enumerate(procedure.steps, start=1)]
    return ("This picture is from a video of a worker doing a procedure. Which step is the "
            "worker doing in this picture?\n" + "\n".join(lines)
            + "\n0. None of these\nAnswer with the number only.")


def read_choice(text: str, steps: int) -> int | None:
    """The step number (1-based) the reply names, 0 for none, None when unreadable."""
    match = _NUMBER.search(text)
    if match is None:
        return None
    number = int(match.group())
    return number if 0 <= number <= steps else None


def smooth_labels(labels: list[str], window: int) -> list[str]:
    """Majority vote over ``window`` neighbours (odd); ties keep the frame's own label."""
    if window <= 1:
        return list(labels)
    half = window // 2
    out = []
    for i, own in enumerate(labels):
        votes = Counter(labels[max(0, i - half): i + half + 1])
        best, count = votes.most_common(1)[0]
        out.append(own if votes[own] == count else best)
    return out


def to_segments(times: list[float], labels: list[str], *, every_s: float, duration_s: float,
                min_s: float) -> list[dict[str, Any]]:
    """Runs of one label into segments. A sample covers the time up to halfway to its
    neighbours (frames are not always exactly every_s apart); the first and last reach the
    start and end of the video."""
    segments: list[dict[str, Any]] = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i < len(labels) and labels[i] == labels[start]:
            continue
        label = labels[start]
        begin = 0.0 if start == 0 else (times[start - 1] + times[start]) / 2
        if i < len(labels):
            end = (times[i - 1] + times[i]) / 2
        else:
            end = max(duration_s, times[-1]) if duration_s > 0 else times[-1] + every_s / 2
        if label != NONE and end - begin >= min_s:
            segments.append({"step_id": label, "start_s": round(begin, 3),
                             "end_s": round(end, 3)})
        start = i
    return segments


def draft_labels(video: Path, duration_s: float, procedure: Procedure, model: VisionModel, *,
                 every_s: float = 1.0, smooth: int = 3, min_s: float = 1.0,
                 max_side: int | None = 640, progress: Callable[[float], None] | None = None,
                 cancel: threading.Event | None = None) -> dict[str, Any]:
    if not procedure.steps:
        raise ValueError(f"procedure {procedure.id!r} has no steps")
    ask = question(procedure)
    source = VideoFileSource(video, max_side=max_side)
    source.open()
    times: list[float] = []
    labels: list[str] = []
    unreadable = 0
    started = time.monotonic()
    next_ts = 0.0
    try:
        while (frame := source.read()) is not None:
            if cancel is not None and cancel.is_set():
                raise Cancelled("cancelled")
            if frame.ts + 1e-9 < next_ts:
                continue
            next_ts = frame.ts + every_s
            reply = model.ask(frame.image, ask, ANSWER_TIMEOUT_S)
            if cancel is not None and cancel.is_set():  # stopped while the model answered
                raise Cancelled("cancelled")
            choice = read_choice(reply.text, len(procedure.steps))
            if choice is None:
                unreadable += 1
            times.append(frame.ts)
            labels.append(procedure.steps[choice - 1].id if choice else NONE)
            if progress is not None and duration_s > 0:
                progress(min(1.0, frame.ts / duration_s))
    finally:
        source.close()
    if not times:
        raise ValueError("no frames could be read from the video")
    smoothed = smooth_labels(labels, smooth)
    return {"segments": to_segments(times, smoothed, every_s=every_s, duration_s=duration_s,
                                    min_s=min_s),
            "samples": len(times), "unreadable": unreadable, "model": model.model_id,
            "every_s": every_s, "seconds": round(time.monotonic() - started, 1),
            "raw": [{"ts": round(t, 3), "step_id": label} for t, label in zip(times, labels,
                                                                             strict=True)]}
