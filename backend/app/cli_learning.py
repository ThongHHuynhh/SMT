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
from app.learning.benchmark import evaluate_video, summarise
from app.learning.prototypes import (
    PrototypeError,
    PrototypeSet,
    build_prototypes,
    check_prototypes,
)
from app.library.annotations import Labels, LabelStore, NotFound, Role
from app.library.graphs import GraphLibrary, GraphNotFound
from app.library.videos import VideoLibrary
from app.platform.context import ExecutionMode, Services
from app.platform.engine import Engine, TickResult
from app.platform.graph import GraphSpec, compile_graph, parse_graph
from app.platform.registry import default_registry
from app.platform.types import ActionScores, PortType
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.graph_inputs import window_camera, window_seconds
from app.runtime.runner import OfflineRunner
from app.runtime.sources import VideoFileSource


def _graph(ref: str, settings: Settings) -> GraphSpec:
    path = Path(ref)
    if path.suffix == ".json" and path.is_file():
        return parse_graph(json.loads(path.read_text(encoding="utf-8")))
    try:
        return GraphLibrary(settings.data_dir / "graphs").get(ref)
    except GraphNotFound as exc:
        raise PrototypeError(f"graph {ref!r} is neither a .json file nor a saved graph") from exc


def _labelled(settings: Settings, procedure: str, role: Role,
              video_ids: list[str] | None) -> list[tuple[Path, Labels]]:
    videos = VideoLibrary(settings.data_dir / "videos")
    store = LabelStore(settings.data_dir / "labels")
    if video_ids:
        chosen = []
        for vid in video_ids:
            try:
                lab = store.get(vid)
            except NotFound as exc:
                raise PrototypeError(f"video {vid} has no labels") from exc
            if lab.procedure_id != procedure or lab.role is not role:
                raise PrototypeError(f"video {vid} is labelled {lab.role.value} for "
                                     f"{lab.procedure_id!r}, not {role.value} for {procedure!r}")
            chosen.append(lab)
    else:
        chosen = [lab for lab in store.list()
                  if lab.procedure_id == procedure and lab.role is role]
    if not chosen:
        raise PrototypeError(f"no {role.value} videos labelled for procedure {procedure!r}")
    return [(videos.path(lab.video_id), lab) for lab in chosen]


def cmd_teach(args: argparse.Namespace, settings: Settings) -> int:
    graph = _graph(args.graph, settings)
    demos = _labelled(settings, args.procedure, Role.DEMO, args.videos)
    started = time.perf_counter()
    prototypes = build_prototypes(args.name, graph, default_registry, demos,
                                  stride_s=args.stride, max_side=args.max_side)
    folder = prototypes.save(settings.data_dir / "prototypes")
    counts = {c: prototypes.labels.count(c) for c in prototypes.classes}
    print(json.dumps({"saved": str(folder), "encoder": prototypes.encoder_id,
                      "references": counts, "sources": prototypes.sources,
                      "seconds": round(time.perf_counter() - started, 1)}, indent=2))
    return 0


def cmd_benchmark(args: argparse.Namespace, settings: Settings) -> int:
    graph = _graph(args.graph, settings)
    compiled = compile_graph(graph, default_registry)
    match_nodes = [n.id for n in compiled.nodes
                   if any(p.type is PortType.ACTION_SCORES for p in n.spec.outputs)]
    if len(match_nodes) != 1:
        raise PrototypeError(f"the graph needs exactly one step-matching node; found "
                             f"{match_nodes or 'none'}")
    prototypes_dir = settings.data_dir / "prototypes"
    check_prototypes(graph, default_registry, prototypes_dir)
    taught_on = {src["video_id"] for name in _prototype_names(graph)
                 for src in PrototypeSet.load(prototypes_dir, name).sources}
    tests = _labelled(settings, args.procedure, Role.TEST, args.videos)
    leaked = taught_on & {labels.video_id for _, labels in tests}
    if leaked:
        raise PrototypeError(f"test videos {sorted(leaked)} were used to teach; "
                             "a benchmark must use videos the model has not seen")
    window_s, camera = window_seconds(compiled), window_camera(compiled)
    videos = VideoLibrary(settings.data_dir / "videos")
    per_video: dict[str, dict[str, Any]] = {}
    for path, labels in tests:
        predictions: list[tuple[float, str]] = []
        latencies: list[float] = []
        buffer = FrameBuffer(camera, max_seconds=window_s + 1.0, max_frames=10_000)
        engine = Engine(compiled, Services(frames={camera: buffer},
                                           prototypes_dir=prototypes_dir),
                        ExecutionMode.PREVIEW)

        def on_tick(result: TickResult, out=predictions, lat=latencies) -> None:
            if result.failed:
                node = result.failed[0]
                raise PrototypeError(f"node {node} failed: {result.runs[node].message}")
            scores = result.outputs.get(match_nodes[0], {}).get("scores")
            if isinstance(scores, ActionScores):
                out.append((result.tick_ts, scores.label))
                lat.append(result.duration_ms)

        OfflineRunner(VideoFileSource(path, camera_id=camera, max_side=args.max_side), buffer,
                      engine, stride_s=args.stride, on_tick=on_tick).run()
        report = evaluate_video(predictions, labels.segments, window_s=window_s,
                                stride_s=args.stride,
                                duration_s=videos.get(labels.video_id).duration_s)
        report["tick_ms_p50"] = statistics.median(latencies) if latencies else None
        per_video[labels.video_id] = report
    result = {"graph": args.graph, "procedure": args.procedure, "window_s": window_s,
              "stride_s": args.stride, "overall": summarise(per_video),
              "videos": {vid: {k: v for k, v in r.items()
                               if k not in ("truth", "pred", "segment_counts")}
                         for vid, r in per_video.items()}}
    text = json.dumps(result, indent=2, default=float)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


def _prototype_names(graph: GraphSpec) -> list[str]:
    return [str(n.params["prototypes"]) for n in graph.nodes if n.params.get("prototypes")]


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

