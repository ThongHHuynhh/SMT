"""Teach and benchmark over the video library: shared by the ``vi`` CLI and the web UI.

``progress(fraction)`` is called on every tick with the share of the work done
(0 to 1), counted per video by the time reached in it.
``cancel``: when set, the work stops after the current frame and raises
:class:`Cancelled`; nothing is saved.
"""

import statistics
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.learning.benchmark import evaluate_video, summarise
from app.learning.prototypes import (
    PrototypeError,
    PrototypeSet,
    build_prototypes,
    check_prototypes,
)
from app.library.annotations import Labels, LabelStore, NotFound, ProcedureStore, Role
from app.library.videos import VideoLibrary
from app.platform.context import ExecutionMode, Services
from app.platform.engine import Engine, TickResult
from app.platform.graph import GraphSpec, compile_graph
from app.platform.registry import Registry
from app.platform.types import ActionScores, PortType
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.graph_inputs import window_camera, window_seconds
from app.runtime.runner import OfflineRunner
from app.runtime.sources import VideoFileSource

Progress = Callable[[float], None]


class Cancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class Library:
    videos: VideoLibrary
    labels: LabelStore
    prototypes_dir: Path
    procedures: ProcedureStore | None = None  # for drafting labels

    @classmethod
    def at(cls, data_dir: Path) -> "Library":
        return cls(VideoLibrary(data_dir / "videos"), LabelStore(data_dir / "labels"),
                   data_dir / "prototypes", ProcedureStore(data_dir / "procedures"))


def labelled_videos(library: Library, procedure: str, role: Role,
                    video_ids: list[str] | None) -> list[tuple[Path, Labels]]:
    """Videos labelled with ``role`` for ``procedure``: the given ids, or all of them."""
    if video_ids:
        chosen = []
        for vid in video_ids:
            try:
                lab = library.labels.get(vid)
            except NotFound as exc:
                raise PrototypeError(f"video {vid} has no labels") from exc
            if lab.procedure_id != procedure or lab.role is not role:
                raise PrototypeError(f"video {vid} is labelled {lab.role.value} for "
                                     f"{lab.procedure_id!r}, not {role.value} for {procedure!r}")
            chosen.append(lab)
    else:
        chosen = [lab for lab in library.labels.list()
                  if lab.procedure_id == procedure and lab.role is role]
    if not chosen:
        raise PrototypeError(f"no {role.value} videos labelled for procedure {procedure!r}")
    return [(library.videos.path(lab.video_id), lab) for lab in chosen]


def _fraction(library: Library, videos: list[tuple[Path, Labels]],
              progress: Progress | None) -> Callable[[int, int, float], None] | None:
    """(done, total, video_ts) -> progress(share of all videos)."""
    if progress is None:
        return None
    durations = [library.videos.get(labels.video_id).duration_s for _, labels in videos]

    def report(done: int, total: int, ts: float) -> None:
        within = min(1.0, ts / durations[done]) if durations[done] > 0 else 0.0
        progress(min(1.0, (done + within) / max(total, 1)))
    return report


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled("cancelled")


def teach(name: str, graph: GraphSpec, registry: Registry, library: Library, *,
          procedure: str, video_ids: list[str] | None = None, stride_s: float = 0.5,
          max_side: int | None = 640, progress: Progress | None = None,
          cancel: threading.Event | None = None) -> dict[str, Any]:
    """Build prototype set ``name`` from the procedure's demo videos and save it."""
    demos = labelled_videos(library, procedure, Role.DEMO, video_ids)
    try:
        prototypes = build_prototypes(name, graph, registry, demos, stride_s=stride_s,
                                      max_side=max_side,
                                      progress=_fraction(library, demos, progress),
                                      cancel=cancel)
    except PrototypeError:
        _check_cancel(cancel)  # a cut-short set may look empty: report the cancel instead
        raise
    _check_cancel(cancel)
    folder = prototypes.save(library.prototypes_dir)
    return {"saved": str(folder), "name": prototypes.name, "encoder": prototypes.encoder_id,
            "references": {c: prototypes.labels.count(c) for c in prototypes.classes},
            "sources": prototypes.sources}


def prototype_names(graph: GraphSpec) -> list[str]:
    return [str(n.params["prototypes"]) for n in graph.nodes if n.params.get("prototypes")]


def benchmark(graph: GraphSpec, registry: Registry, library: Library, *, procedure: str,
              video_ids: list[str] | None = None, stride_s: float = 0.5,
              max_side: int | None = 640, progress: Progress | None = None,
              cancel: threading.Event | None = None) -> dict[str, Any]:
    """Score the graph's step matching on the procedure's test videos."""
    compiled = compile_graph(graph, registry)
    match_nodes = [n.id for n in compiled.nodes
                   if any(p.type is PortType.ACTION_SCORES for p in n.spec.outputs)]
    if len(match_nodes) != 1:
        raise PrototypeError(f"the graph needs exactly one step-matching node; found "
                             f"{match_nodes or 'none'}")
    prototypes_dir = library.prototypes_dir
    check_prototypes(graph, registry, prototypes_dir)
    taught_on = {src["video_id"] for name in prototype_names(graph)
                 for src in PrototypeSet.load(prototypes_dir, name).sources}
    tests = labelled_videos(library, procedure, Role.TEST, video_ids)
    leaked = taught_on & {labels.video_id for _, labels in tests}
    if leaked:
        raise PrototypeError(f"test videos {sorted(leaked)} were used to teach; "
                             "a benchmark must use videos the model has not seen")
    window_s, camera = window_seconds(compiled), window_camera(compiled)
    report_progress = _fraction(library, tests, progress)
    per_video: dict[str, dict[str, Any]] = {}
    for done, (path, labels) in enumerate(tests):
        predictions: list[tuple[float, str]] = []
        latencies: list[float] = []
        buffer = FrameBuffer(camera, max_seconds=window_s + 1.0, max_frames=10_000)
        engine = Engine(compiled, Services(frames={camera: buffer},
                                           prototypes_dir=prototypes_dir),
                        ExecutionMode.PREVIEW)

        def on_tick(result: TickResult, out=predictions, lat=latencies, done=done) -> None:
            if result.failed:
                node = result.failed[0]
                raise PrototypeError(f"node {node} failed: {result.runs[node].message}")
            scores = result.outputs.get(match_nodes[0], {}).get("scores")
            if isinstance(scores, ActionScores):
                out.append((result.tick_ts, scores.label))
                lat.append(result.duration_ms)
            if report_progress is not None:
                report_progress(done, len(tests), result.tick_ts)

        OfflineRunner(VideoFileSource(path, camera_id=camera, max_side=max_side), buffer,
                      engine, stride_s=stride_s, on_tick=on_tick, cancel=cancel).run()
        _check_cancel(cancel)
        report = evaluate_video(predictions, labels.segments, window_s=window_s,
                                stride_s=stride_s,
                                duration_s=library.videos.get(labels.video_id).duration_s)
        report["tick_ms_p50"] = statistics.median(latencies) if latencies else None
        per_video[labels.video_id] = report
    return {"procedure": procedure, "window_s": window_s, "stride_s": stride_s,
            "overall": summarise(per_video),
            "videos": {vid: {k: v for k, v in r.items()
                             if k not in ("truth", "pred", "segment_counts")}
                       for vid, r in per_video.items()}}
