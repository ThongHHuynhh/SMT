"""``vi bench-detect``: compare object detectors on frames you labelled yes/no.

1. ``vi bench-detect template --video V --prompts glasses "glasses case" --out labels.csv``
   writes one row per frame and prompt (``video,ts,prompt,present``, present empty) and
   saves each frame as a JPEG next to the CSV, so you can look and fill in 1 or 0.
2. ``vi bench-detect run --labels labels.csv`` runs every detector model on those frames
   and reports, per model and prompt, precision and recall of "the object is in the
   frame", plus time per frame and peak GPU memory. Rows left empty are skipped.

No boxes are drawn by hand: a frame counts as found when the model returns at least one
box for that prompt at its threshold.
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

from app.core.settings import Settings
from app.models.catalog import default_catalog
from app.nodes.detect import DEFAULT_THRESHOLD, load_detector

FIELDS = ("video", "ts", "prompt", "present")


@dataclass(frozen=True, slots=True)
class Label:
    video: str
    ts: float
    prompt: str
    present: bool


def read_labels(path: Path) -> list[Label]:
    """Labelled rows; empty ``present`` cells are skipped, anything but 0/1 is an error."""
    labels: list[Label] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = set(FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for line, row in enumerate(reader, start=2):
            value = (row["present"] or "").strip()
            if not value:
                continue
            if value not in ("0", "1"):
                raise ValueError(f"{path}:{line}: present must be 1, 0 or empty, got {value!r}")
            labels.append(Label(row["video"].strip(), float(row["ts"]), row["prompt"].strip(),
                                value == "1"))
    return labels


def score(labels: list[Label], found: dict[tuple[str, float, str], bool]) -> dict[str, Any]:
    """Precision and recall per prompt and overall; ``found`` keyed like the labels."""
    def tally(rows: list[Label]) -> dict[str, Any]:
        tp = sum(1 for r in rows if r.present and found[(r.video, r.ts, r.prompt)])
        fp = sum(1 for r in rows if not r.present and found[(r.video, r.ts, r.prompt)])
        fn = sum(1 for r in rows if r.present and not found[(r.video, r.ts, r.prompt)])
        return {"frames": len(rows), "tp": tp, "fp": fp, "fn": fn,
                "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                "recall": round(tp / (tp + fn), 3) if tp + fn else None}
    prompts = sorted({r.prompt for r in labels})
    return {"all": tally(labels),
            "prompts": {p: tally([r for r in labels if r.prompt == p]) for p in prompts}}


def _video_path(video: str, settings: Settings) -> Path:
    path = Path(video)
    if path.exists():
        return path
    library = settings.data_dir / "videos" / f"{video}.mp4"
    if library.exists():
        return library
    raise FileNotFoundError(f"video {video!r} is neither a file nor a library video id")


def _frame(cap: cv2.VideoCapture, ts: float, max_side: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
    ok, image = cap.read()
    if not ok or image is None:
        raise ValueError(f"no frame at {ts:.2f} s")
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, (round(w * scale), round(h * scale)))
    return image


def cmd_template(args: argparse.Namespace, settings: Settings) -> int:
    path = _video_path(args.video, settings)
    cap = cv2.VideoCapture(str(path))
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1e-6)
    frames_dir = args.out.with_suffix("")
    frames_dir.mkdir(parents=True, exist_ok=True)
    times = list(np.arange(0.0, duration - 0.05, args.every))[: args.limit]
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(FIELDS)
        for ts in times:
            image = _frame(cap, float(ts), args.max_side)
            cv2.imwrite(str(frames_dir / f"{ts:08.2f}.jpg"), image)
            for prompt in args.prompts:
                writer.writerow((args.video, f"{ts:.2f}", prompt, ""))
    cap.release()
    print(f"wrote {len(times)} frames x {len(args.prompts)} prompts to {args.out}; "
          f"frames in {frames_dir}. Fill 'present' with 1 or 0, then run "
          f"`vi bench-detect run --labels {args.out}`")
    return 0


def cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    import torch

    labels = read_labels(args.labels)
    if not labels:
        print("no labelled rows (fill 'present' with 1 or 0)")
        return 1
    frames: dict[tuple[str, float], np.ndarray] = {}
    for video in sorted({r.video for r in labels}):
        cap = cv2.VideoCapture(str(_video_path(video, settings)))
        for ts in sorted({r.ts for r in labels if r.video == video}):
            frames[(video, ts)] = _frame(cap, ts, args.max_side)
        cap.release()
    prompts = sorted({r.prompt for r in labels})
    report: dict[str, Any] = {"labels": str(args.labels), "frames": len(frames),
                              "prompts": prompts, "models": {}}
    chosen = args.models
    if not chosen:  # every installed model; a missing extra is named, not a crash
        chosen = [i for i in default_catalog.ids("detect")
                  if default_catalog.get("detect", i).installed()]
        for skipped in sorted(set(default_catalog.ids("detect")) - set(chosen)):
            extra = default_catalog.get("detect", skipped).extra
            print(f"{skipped}: skipped, needs `uv sync --extra {extra}`")
    for model_id in chosen:
        entry = default_catalog.get("detect", model_id)
        threshold = args.threshold if args.threshold is not None else DEFAULT_THRESHOLD[model_id]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        detector = load_detector(model_id, args.device)  # not cached: freed after its turn
        load_s = time.perf_counter() - started
        found: dict[tuple[str, float, str], bool] = {}
        times: list[float] = []
        for (video, ts), image in frames.items():
            t0 = time.perf_counter()
            boxes = detector.detect(image, prompts, threshold)
            times.append(time.perf_counter() - t0)
            labels_found = {b.label for b in boxes}
            for prompt in prompts:
                found[(video, ts, prompt)] = prompt in labels_found
        result = score(labels, found)
        result.update({
            "model": detector.model_id, "licence": entry.licence, "threshold": threshold,
            "load_s": round(load_s, 1),
            "ms_per_frame_median": round(statistics.median(times) * 1000, 1),
            "peak_gpu_mb": (round(torch.cuda.max_memory_allocated() / 1e6)
                            if torch.cuda.is_available() else None)})
        report["models"][model_id] = result
        overall = result["all"]
        print(f"{model_id:20} precision {overall['precision']}  recall {overall['recall']}  "
              f"{result['ms_per_frame_median']} ms/frame  GPU {result['peak_gpu_mb']} MB")
        del detector
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"report: {args.out}")
    return 0


def add_detect_commands(sub: Any) -> None:
    bench = sub.add_parser("bench-detect", help="compare object detectors on yes/no labels")
    actions = bench.add_subparsers(dest="action", required=True)
    template = actions.add_parser("template", help="write a label CSV and its frames")
    template.add_argument("--video", required=True, help="video file or library video id")
    template.add_argument("--prompts", nargs="+", required=True)
    template.add_argument("--every", type=float, default=1.0, help="seconds between frames")
    template.add_argument("--limit", type=int, default=50, help="most frames")
    template.add_argument("--max-side", type=int, default=960)
    template.add_argument("--out", type=Path, required=True, help="CSV to write")
    template.set_defaults(func=cmd_template)
    run = actions.add_parser("run", help="score every detector on a filled-in CSV")
    run.add_argument("--labels", type=Path, required=True)
    run.add_argument("--models", nargs="*", choices=default_catalog.ids("detect"))
    run.add_argument("--threshold", type=float, default=None,
                     help="one threshold for all models (default: each model's own)")
    run.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    run.add_argument("--max-side", type=int, default=960)
    run.add_argument("--out", type=Path, default=None, help="write the JSON report here")
    run.set_defaults(func=cmd_run)
