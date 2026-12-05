"""CLI commands for teaching and measuring: ``vi teach``, ``vi benchmark``, ``vi model-bench``.

They read videos and labels from the library under ``VI_DATA_DIR`` (filled
through the web UI or the API).
"""

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.core.settings import Settings
from app.learning import service
from app.learning.prototypes import PrototypeError
from app.library.graphs import GraphLibrary, GraphNotFound
from app.platform.graph import GraphSpec, parse_graph
from app.platform.registry import default_registry
from app.runtime.sources import VideoFileSource


def _graph(ref: str, settings: Settings) -> GraphSpec:
    path = Path(ref)
    if path.suffix == ".json" and path.is_file():
        return parse_graph(json.loads(path.read_text(encoding="utf-8")))
    try:
        return GraphLibrary(settings.data_dir / "graphs").get(ref)
    except GraphNotFound as exc:
        raise PrototypeError(f"graph {ref!r} is neither a .json file nor a saved graph") from exc


def cmd_teach(args: argparse.Namespace, settings: Settings) -> int:
    graph = _graph(args.graph, settings)
    started = time.perf_counter()
    result = service.teach(args.name, graph, default_registry,
                           service.Library.at(settings.data_dir), procedure=args.procedure,
                           video_ids=args.videos, stride_s=args.stride, max_side=args.max_side)
    print(json.dumps({"saved": result["saved"], "encoder": result["encoder"],
                      "references": result["references"], "sources": result["sources"],
                      "seconds": round(time.perf_counter() - started, 1)}, indent=2))
    return 0


def cmd_benchmark(args: argparse.Namespace, settings: Settings) -> int:
    graph = _graph(args.graph, settings)
    report = service.benchmark(graph, default_registry, service.Library.at(settings.data_dir),
                               procedure=args.procedure, video_ids=args.videos,
                               stride_s=args.stride, max_side=args.max_side)
    result = {"graph": args.graph, **report}
    text = json.dumps(result, indent=2, default=float)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_model_bench(args: argparse.Namespace, settings: Settings) -> int:
    """Load time, GPU memory and per-clip latency of a video model on real frames."""
    from app.models.video_encoder.baseline import ColorMotionEncoder

    source = VideoFileSource(args.video, max_side=args.max_side)
    source.open()
    frames: list[np.ndarray] = []
    try:
        step = max(1, round(source.nominal_fps / args.sample_fps))
        while (frame := source.read()) is not None and len(frames) < args.frames * step:
            if frame.seq % step == 0:
                frames.append(frame.image)
    finally:
        source.close()
    clip = np.stack(frames[: args.frames])
    started = time.perf_counter()
    if args.model == "vjepa2":
        import torch

        from app.models.video_encoder.vjepa2 import VJepa2Encoder
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        encoder: Any = VJepa2Encoder(args.checkpoint, device=args.device,
                                     precision=args.precision, frames=args.model_frames)
    else:
        encoder = ColorMotionEncoder()
    load_s = time.perf_counter() - started
    encoder.encode([clip])  # warm-up, not timed
    timings = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        vector = encoder.encode([clip])
        if args.model == "vjepa2" and encoder.device == "cuda":
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - t0) * 1000)
    memory = encoder.memory_mb() if hasattr(encoder, "memory_mb") else None
    print(json.dumps({
        "model": encoder.encoder_id, "device": getattr(encoder, "device", "cpu"),
        "precision": getattr(encoder, "precision", "fp32"), "clip_frames": len(clip),
        "clip_size": list(clip.shape[1:3]), "load_s": round(load_s, 2),
        "runs": args.runs, "ms_median": round(statistics.median(timings), 1),
        "ms_min": round(min(timings), 1), "ms_max": round(max(timings), 1),
        "gpu_peak_mb": round(memory, 1) if memory else None, "dim": int(vector.shape[1]),
    }, indent=2))
    return 0


def add_learning_commands(sub: Any) -> None:
    teach = sub.add_parser("teach", help="build a prototype set from labelled demo videos")
    teach.add_argument("name", help="prototype set name (use it in 'Match taught steps')")
    teach.add_argument("--graph", required=True, help="graph .json file or saved graph name")
    teach.add_argument("--procedure", required=True)
    teach.add_argument("--videos", nargs="*", help="video ids (default: all demo videos)")
    teach.add_argument("--stride", type=float, default=0.5)
    teach.add_argument("--max-side", type=int, default=640)
    teach.set_defaults(func=cmd_teach)

    bench = sub.add_parser("benchmark", help="score recognition on labelled test videos")
    bench.add_argument("--graph", required=True, help="graph .json file or saved graph name")
    bench.add_argument("--procedure", required=True)
    bench.add_argument("--videos", nargs="*", help="video ids (default: all test videos)")
    bench.add_argument("--stride", type=float, default=0.5)
    bench.add_argument("--max-side", type=int, default=640)
    bench.add_argument("--out", type=Path, default=None, help="write the report here")
    bench.set_defaults(func=cmd_benchmark)

    model = sub.add_parser("model-bench", help="measure a video model on a real clip")
    model.add_argument("--video", type=Path, required=True)
    model.add_argument("--model", choices=["vjepa2", "baseline"], default="vjepa2")
    model.add_argument("--checkpoint", default="vitl")
    model.add_argument("--device", default="auto")
    model.add_argument("--precision", default="fp16")
    model.add_argument("--model-frames", type=int, default=16)
    model.add_argument("--frames", type=int, default=16, help="frames in the test clip")
    model.add_argument("--sample-fps", type=float, default=8.0)
    model.add_argument("--max-side", type=int, default=640)
    model.add_argument("--runs", type=int, default=5)
    model.set_defaults(func=cmd_model_bench)

