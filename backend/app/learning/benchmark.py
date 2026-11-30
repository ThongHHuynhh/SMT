"""Recognition metrics against labelled test videos.

The video is cut into a grid of ``stride_s`` cells covering its whole length.
Each cell is scored against the prediction whose window centre falls in it
(retrospective, centre-aligned). A cell with no prediction, for example before
the first window fills, counts as ``missing`` and is wrong; so is ``unknown``.

A second, live view scores each tick against the true step at the tick time
(the window's end), which is what an operator watching live would see.

Segment metrics follow MS-TCN (github.com/yabufarha/ms-tcn eval.py): edit
score per video, F1@{10,25,50} with true/false positives pooled over videos.
Idle (background) and missing cells are not segments in the segment metrics.
"""

from dataclasses import dataclass

import numpy as np

from app.library.annotations import Segment
from app.platform.types import IDLE

IOU_THRESHOLDS = (0.1, 0.25, 0.5)
MISSING = "missing"
NOT_A_SEGMENT = {IDLE, MISSING}  # missing cells are wrong per cell but are not a predicted step


@dataclass(frozen=True, slots=True)
class Span:
    label: str
    start: float
    end: float


def truth_at(segments: list[Segment], t: float) -> str:
    for seg in segments:
        if seg.start_s <= t < seg.end_s:
            return seg.step_id
    return IDLE


def to_spans(times: list[float], labels: list[str], cell: float) -> list[Span]:
    spans: list[Span] = []
    for t, label in zip(times, labels, strict=True):
        start, end = t - cell / 2, t + cell / 2
        if spans and spans[-1].label == label:
            spans[-1] = Span(label, spans[-1].start, end)
        else:
            spans.append(Span(label, start, end))
    return spans


def edit_score(pred: list[Span], truth: list[Span]) -> float:
    p = [s.label for s in pred if s.label not in NOT_A_SEGMENT]
    t = [s.label for s in truth if s.label not in NOT_A_SEGMENT]
    if not p and not t:
        return 100.0
    d = np.zeros((len(p) + 1, len(t) + 1))
    d[:, 0] = np.arange(len(p) + 1)
    d[0, :] = np.arange(len(t) + 1)
    for i in range(1, len(p) + 1):
        for j in range(1, len(t) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (p[i - 1] != t[j - 1]))
    return float((1 - d[-1, -1] / max(len(p), len(t))) * 100)


def segment_counts(pred: list[Span], truth: list[Span], threshold: float) -> tuple[int, int, int]:
    """(tp, fp, fn) as in MS-TCN: each predicted segment takes its best-overlapping true
    segment of the same label; a true segment can be matched only once."""
    p = [s for s in pred if s.label not in NOT_A_SEGMENT]
    t = [s for s in truth if s.label not in NOT_A_SEGMENT]
    hits = [False] * len(t)
    tp = fp = 0
    for seg in p:
        ious = []
        for ref in t:
            inter = max(0.0, min(seg.end, ref.end) - max(seg.start, ref.start))
            union = max(seg.end, ref.end) - min(seg.start, ref.start)
            ious.append(inter / union if union > 0 and ref.label == seg.label else 0.0)
        best = int(np.argmax(ious)) if ious else -1
        if best >= 0 and ious[best] >= threshold and not hits[best]:
            tp += 1
            hits[best] = True
        else:
            fp += 1
    return tp, fp, len(t) - sum(hits)


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    if tp + fp + fn == 0:
        return 100.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 0.0 if precision + recall == 0 else 200 * precision * recall / (precision + recall)


def segmental_f1(pred: list[Span], truth: list[Span], threshold: float) -> float:
    return f1_from_counts(*segment_counts(pred, truth, threshold))


def macro_f1(truth: list[str], pred: list[str]) -> tuple[float, dict[str, float]]:
    per_class = {}
    for label in sorted(set(truth)):
        tp = sum(1 for t, p in zip(truth, pred, strict=True) if t == label and p == label)
        fp = sum(1 for t, p in zip(truth, pred, strict=True) if t != label and p == label)
        fn = sum(1 for t, p in zip(truth, pred, strict=True) if t == label and p != label)
        denom = 2 * tp + fp + fn
        per_class[label] = 100 * 2 * tp / denom if denom else 0.0
    return (float(np.mean(list(per_class.values()))) if per_class else 0.0), per_class


def _accuracy(truth: list[str], pred: list[str]) -> float:
    return 100 * float(np.mean([t == p for t, p in zip(truth, pred, strict=True)])) if pred else 0.0


def evaluate_video(predictions: list[tuple[float, str]], segments: list[Segment], *,
                   window_s: float, stride_s: float, duration_s: float) -> dict:
    """``predictions``: (tick time = window end, label) in time order."""
    centres = np.array([ts - window_s / 2 for ts, _ in predictions])
    grid = list(np.arange(stride_s / 2, max(duration_s, stride_s / 2), stride_s))
    pred = []
    for g in grid:
        if len(centres) == 0:
            pred.append(MISSING)
            continue
        nearest = int(np.argmin(np.abs(centres - g)))
        close = abs(centres[nearest] - g) <= stride_s / 2 + 1e-6
        pred.append(predictions[nearest][1] if close else MISSING)
    truth = [truth_at(segments, g) for g in grid]
    pred_spans, truth_spans = to_spans(grid, pred, stride_s), to_spans(grid, truth, stride_s)
    f1, per_class = macro_f1(truth, pred)
    live_truth = [truth_at(segments, ts) for ts, _ in predictions]
    live_pred = [label for _, label in predictions]
    return {
        "cells": len(grid),
        "accuracy": _accuracy(truth, pred),
        "macro_f1": f1,
        "per_class_f1": per_class,
        "edit": edit_score(pred_spans, truth_spans),
        "segment_counts": {f"f1@{int(k * 100)}": segment_counts(pred_spans, truth_spans, k)
                           for k in IOU_THRESHOLDS},
        **{f"f1@{int(k * 100)}": segmental_f1(pred_spans, truth_spans, k)
           for k in IOU_THRESHOLDS},
        "unknown_rate": 100 * pred.count("unknown") / len(pred) if pred else 0.0,
        "missing_rate": 100 * pred.count(MISSING) / len(pred) if pred else 0.0,
        "live_accuracy": _accuracy(live_truth, live_pred),
        "live_macro_f1": macro_f1(live_truth, live_pred)[0],
        "truth": truth,
        "pred": pred,
    }


def summarise(per_video: dict[str, dict]) -> dict:
    """Cell metrics pooled over videos; F1@k from pooled counts; edit averaged per video."""
    truth = [t for v in per_video.values() for t in v["truth"]]
    pred = [p for v in per_video.values() for p in v["pred"]]
    f1, per_class = macro_f1(truth, pred)
    pooled = {}
    for k in IOU_THRESHOLDS:
        key = f"f1@{int(k * 100)}"
        tp, fp, fn = (sum(v["segment_counts"][key][i] for v in per_video.values())
                      for i in range(3))
        pooled[key] = f1_from_counts(tp, fp, fn)
    n = len(pred)
    return {
        "videos": len(per_video),
        "cells": n,
        "accuracy": _accuracy(truth, pred),
        "macro_f1": f1,
        "per_class_f1": per_class,
        "edit": float(np.mean([v["edit"] for v in per_video.values()])) if per_video else 0.0,
        **pooled,
        "unknown_rate": 100 * pred.count("unknown") / n if n else 0.0,
        "missing_rate": 100 * pred.count(MISSING) / n if n else 0.0,
        "live_macro_f1": float(np.mean([v["live_macro_f1"] for v in per_video.values()]))
        if per_video else 0.0,
    }
