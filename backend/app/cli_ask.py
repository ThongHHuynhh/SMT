"""``vi bench-ask``: how often a vision model answers a check right, on pictures you labelled.

1. ``vi bench-ask template --video V --question "Is the lid closed?" --out labels.csv``
   writes one row per moment (``video,ts,question,expected``, expected empty) and saves the
   pictures next to the CSV, so you can look and fill in the right answer.
2. ``vi bench-ask run --labels labels.csv --kind yes_no`` asks every model each question and
   reports, per model, right / wrong / unsure, accuracy, seconds per answer (median and
   95th percentile) and peak GPU memory. ``--frames 3 --span 1`` sends three pictures over
   one second instead of one, to compare. Rows left empty are skipped.

Answers are read exactly as the Check answers node reads them.
"""

import argparse
import csv
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.cli_detect import _frame, _video_path
from app.core.settings import Settings
from app.models.catalog import default_catalog
from app.nodes.ask import AnswerKind, AskImageParams, choice_in, number_in, yes_no

FIELDS = ("video", "ts", "question", "expected")


@dataclass(frozen=True, slots=True)
class AskLabel:
    video: str
    ts: float
    question: str
    expected: str


def read_ask_labels(path: Path) -> list[AskLabel]:
    labels: list[AskLabel] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = set(FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for line, row in enumerate(reader, start=2):
            expected = (row["expected"] or "").strip()
            if not expected:
                continue
            question = (row["question"] or "").strip()
            if not question:
                raise ValueError(f"{path}:{line}: question is empty")
            labels.append(AskLabel(row["video"].strip(), float(row["ts"]), question, expected))
    return labels


def judge(kind: AnswerKind, text: str, expected: str, choices: list[str]) -> str:
    """right, wrong or unsure, reading the answer as the Check answers node does."""
    if kind == "yes_no":
        read = yes_no(text)
        if read == "unsure":
            return "unsure"
        if expected.lower() not in ("yes", "no"):
            raise ValueError(f"expected must be yes or no, got {expected!r}")
        return "right" if read == expected.lower() else "wrong"
    if kind == "number":
        number = number_in(text)
        if number is None:
            return "unsure"
        return "right" if number == float(expected) else "wrong"
    if kind == "choice":
        choice = choice_in(text, choices)
        if choice is None:
            return "unsure"
        return "right" if choice.lower() == expected.lower() else "wrong"
    return "right" if " ".join(text.lower().split()) == " ".join(expected.lower().split()) \
        else "wrong"


def summarize(verdicts: list[str], seconds: list[float]) -> dict[str, Any]:
    right, wrong = verdicts.count("right"), verdicts.count("wrong")
    unsure = verdicts.count("unsure")
    ordered = sorted(seconds)
    return {"asked": len(verdicts), "right": right, "wrong": wrong, "unsure": unsure,
            "accuracy": round(right / len(verdicts), 3) if verdicts else None,
            "s_per_answer_median": round(statistics.median(ordered), 2) if ordered else None,
            "s_per_answer_p95": (round(ordered[min(len(ordered) - 1,
                                                   int(0.95 * len(ordered)))], 2)
                                 if ordered else None)}


def _pictures(cap: cv2.VideoCapture, ts: float, frames: int, span: float,
              max_side: int) -> list[np.ndarray]:
    times = [ts + span * k / (frames - 1) for k in range(frames)] if frames > 1 else [ts]
    return [_frame(cap, t, max_side) for t in times]


def cmd_template(args: argparse.Namespace, settings: Settings) -> int:
    path = _video_path(args.video, settings)
    cap = cv2.VideoCapture(str(path))
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1e-6)
    pictures_dir = args.out.with_suffix("")
    pictures_dir.mkdir(parents=True, exist_ok=True)
    times = list(np.arange(0.0, duration - args.span - 0.05, args.every))[: args.limit]
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(FIELDS)
        for ts in times:
            for k, image in enumerate(_pictures(cap, float(ts), args.frames, args.span,
                                                args.max_side)):
                cv2.imwrite(str(pictures_dir / f"{ts:08.2f}-{k}.jpg"), image)
            writer.writerow((args.video, f"{ts:.2f}", args.question, ""))
    cap.release()
    print(f"wrote {len(times)} moments to {args.out}; pictures in {pictures_dir}. Fill "
          f"'expected', then run `vi bench-ask run --labels {args.out} --kind <kind>`")
    return 0


def cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    import torch

    labels = read_ask_labels(args.labels)
    if not labels:
        print("no labelled rows (fill 'expected')")
        return 1
    pictures: dict[tuple[str, float], list[np.ndarray]] = {}
    for video in sorted({r.video for r in labels}):
        cap = cv2.VideoCapture(str(_video_path(video, settings)))
        for ts in sorted({r.ts for r in labels if r.video == video}):
            pictures[(video, ts)] = _pictures(cap, ts, args.frames, args.span, args.max_side)
        cap.release()
    report: dict[str, Any] = {"labels": str(args.labels), "kind": args.kind,
                              "frames": args.frames, "span_s": args.span, "models": {}}
    for model_id in args.models or default_catalog.ids("ask_image"):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        params = AskImageParams(model=model_id, device=args.device)
        started = time.perf_counter()
        model = default_catalog.get("ask_image", model_id).build(params)
        load_s = time.perf_counter() - started
        verdicts: list[str] = []
        seconds: list[float] = []
        rows: list[dict[str, Any]] = []
        for label in labels:
            first, *more = pictures[(label.video, label.ts)]
            t0 = time.perf_counter()
            try:
                reply = model.ask(first, label.question, args.timeout, tuple(more))
                text, error = reply.text, None
            except Exception as exc:  # noqa: BLE001 - counted as unsure and shown
                text, error = "", f"{type(exc).__name__}: {exc}"
            seconds.append(time.perf_counter() - t0)
            verdict = "unsure" if error else judge(args.kind, text, label.expected,
                                                   args.choices or [])
            verdicts.append(verdict)
            rows.append({"video": label.video, "ts": label.ts, "expected": label.expected,
                         "answer": text, "verdict": verdict, "error": error})
        result = summarize(verdicts, seconds)
        result.update({"model": getattr(model, "model_id", model_id), "load_s": round(load_s, 1),
                       "peak_gpu_mb": (round(torch.cuda.max_memory_allocated() / 1e6)
                                       if torch.cuda.is_available() else None),
                       "rows": rows})
        report["models"][model_id] = result
        print(f"{model_id:20} accuracy {result['accuracy']}  right {result['right']}  wrong "
              f"{result['wrong']}  unsure {result['unsure']}  {result['s_per_answer_median']} s "
              f"median, {result['s_per_answer_p95']} s p95  GPU {result['peak_gpu_mb']} MB")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"report: {args.out}")
    return 0


def add_ask_commands(sub: Any) -> None:
    bench = sub.add_parser("bench-ask", help="score vision-model checks on labelled pictures")
    actions = bench.add_subparsers(dest="action", required=True)
    template = actions.add_parser("template", help="write a label CSV and its pictures")
    template.add_argument("--video", required=True, help="video file or library video id")
    template.add_argument("--question", required=True)
    template.add_argument("--every", type=float, default=2.0, help="seconds between moments")
    template.add_argument("--limit", type=int, default=30, help="most moments")
    template.add_argument("--frames", type=int, default=1, choices=range(1, 9))
    template.add_argument("--span", type=float, default=1.0, help="seconds the pictures cover")
    template.add_argument("--max-side", type=int, default=768)
    template.add_argument("--out", type=Path, required=True, help="CSV to write")
    template.set_defaults(func=cmd_template)
    run = actions.add_parser("run", help="ask every model each labelled question")
    run.add_argument("--labels", type=Path, required=True)
    run.add_argument("--kind", default="yes_no", choices=["yes_no", "number", "choice", "text"])
    run.add_argument("--choices", nargs="*", help="for --kind choice")
    run.add_argument("--models", nargs="*", choices=default_catalog.ids("ask_image"))
    run.add_argument("--frames", type=int, default=1, choices=range(1, 9))
    run.add_argument("--span", type=float, default=1.0)
    run.add_argument("--timeout", type=float, default=60.0)
    run.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    run.add_argument("--max-side", type=int, default=768)
    run.add_argument("--out", type=Path, default=None, help="write the JSON report here")
    run.set_defaults(func=cmd_run)
