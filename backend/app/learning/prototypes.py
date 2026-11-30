"""Prototype sets: reference embeddings per step, taught from labelled demo videos.

Teaching runs the monitoring graph itself (only the part upstream of the model
node) over each demo video, so teach-time and run-time windows, crops and model
settings are identical. Every window embedding is kept (not just one mean per
step), so several valid ways of doing a step stay separate.

Stored as ``<dir>/<name>/vectors.npy`` (M x D float32) and ``index.json``.
"""

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from app.core.files import replace_atomic
from app.core.names import is_safe_name
from app.library.annotations import Labels, Segment
from app.platform.context import ExecutionMode, Services
from app.platform.engine import Engine, TickResult
from app.platform.graph import GraphSpec, compile_graph
from app.platform.registry import Registry
from app.platform.types import IDLE, Embedding, PortType
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.graph_inputs import window_camera, window_seconds
from app.runtime.runner import OfflineRunner
from app.runtime.sources import VideoFileSource

MIN_STEP_COVER = 0.6  # a window is labelled with a step if it covers at least this share of it
MAX_IDLE_COVER = 0.2  # ... and labelled idle if no step covers more than this share


class PrototypeError(ValueError):
    pass


@dataclass
class PrototypeSet:
    name: str
    encoder_id: str
    procedure_id: str
    labels: list[str]  # one per row of vectors: a step id or IDLE
    vectors: np.ndarray  # M x D float32, L2-normalised
    pipeline_hash: str = ""  # hash of the graph part that made the vectors (window, crop, model)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    sources: list[dict[str, Any]] = field(default_factory=list)

    @property
    def classes(self) -> list[str]:
        return sorted(set(self.labels))

    def save(self, root: Path) -> Path:
        if not is_safe_name(self.name):
            raise PrototypeError(f"invalid prototype set name {self.name!r}")
        folder = root / self.name
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / "vectors.npy.tmp"
        with tmp.open("wb") as handle:
            np.save(handle, self.vectors.astype(np.float32), allow_pickle=False)
        tmp.replace(folder / "vectors.npy")
        index = {"name": self.name, "encoder_id": self.encoder_id,
                 "pipeline_hash": self.pipeline_hash,
                 "procedure_id": self.procedure_id, "labels": self.labels,
                 "created_at": self.created_at.isoformat(), "sources": self.sources}
        replace_atomic(folder / "index.json", json.dumps(index, indent=2))
        return folder

    @classmethod
    def load(cls, root: Path, name: str) -> "PrototypeSet":
        folder = root / name
        if not is_safe_name(name) or not (folder / "index.json").is_file():
            raise PrototypeError(f"prototype set {name!r} not found in {root}")
        index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        vectors = np.load(folder / "vectors.npy", allow_pickle=False)
        if len(vectors) != len(index["labels"]):
            raise PrototypeError(f"prototype set {name!r} is damaged: label count mismatch")
        return cls(name=index["name"], encoder_id=index["encoder_id"],
                   procedure_id=index["procedure_id"], labels=list(index["labels"]),
                   vectors=vectors.astype(np.float32),
                   pipeline_hash=str(index.get("pipeline_hash", "")),
                   created_at=datetime.fromisoformat(index["created_at"]),
                   sources=list(index.get("sources", [])))


def upstream_graph(graph: GraphSpec, node_id: str) -> GraphSpec:
    """The part of ``graph`` that ``node_id`` depends on, including itself."""
    if node_id not in {n.id for n in graph.nodes}:
        raise PrototypeError(f"node {node_id!r} is not in the graph")
    keep, frontier = {node_id}, [node_id]
    while frontier:
        target = frontier.pop()
        for edge in graph.edges:
            if edge.target == target and edge.source not in keep:
                keep.add(edge.source)
                frontier.append(edge.source)
    return graph.model_copy(update={
        "nodes": [n for n in graph.nodes if n.id in keep],
        "edges": [e for e in graph.edges if e.source in keep and e.target in keep],
    })


def embedding_node(graph: GraphSpec, registry: Registry) -> str:
    """The one node that outputs an embedding; teaching stops there."""
    found = []
    for node in graph.nodes:
        spec = registry.get(node.type)
        if spec and any(port.type is PortType.EMBEDDING for port in spec.outputs):
            found.append(node.id)
    if len(found) != 1:
        raise PrototypeError(f"the graph needs exactly one model node that outputs an "
                             f"embedding; found {found or 'none'}")
    return found[0]


def window_label(segments: list[Segment], start: float, end: float) -> str | None:
    """Step id, IDLE, or None when the window is ambiguous (straddles a boundary)."""
    length = max(end - start, 1e-9)
    cover: dict[str, float] = {}
    for seg in segments:
        overlap = min(end, seg.end_s) - max(start, seg.start_s)
        if overlap > 0:
            cover[seg.step_id] = cover.get(seg.step_id, 0.0) + overlap / length
    if not cover or max(cover.values()) <= MAX_IDLE_COVER:
        return IDLE
    best, share = max(cover.items(), key=lambda kv: kv[1])
    return best if share >= MIN_STEP_COVER else None


def embed_video(graph: GraphSpec, registry: Registry, video: Path, *, stride_s: float,
                max_side: int | None) -> list[Embedding]:
    """Run ``graph`` over a video and collect the model node's embedding at every tick."""
    node_id = embedding_node(graph, registry)
    compiled = compile_graph(upstream_graph(graph, node_id), registry)
    camera = window_camera(compiled)
    buffer = FrameBuffer(camera, max_seconds=window_seconds(compiled) + 1.0, max_frames=10_000)
    engine = Engine(compiled, Services(frames={camera: buffer}), ExecutionMode.PREVIEW)
    embeddings: list[Embedding] = []

    def on_tick(result: TickResult) -> None:
        if result.failed:
            node = result.failed[0]
            raise PrototypeError(f"node {node} failed: {result.runs[node].message}")
        emb = result.outputs.get(node_id, {}).get("embedding")
        if isinstance(emb, Embedding):
            embeddings.append(emb)

    OfflineRunner(VideoFileSource(video, camera_id=camera, max_side=max_side), buffer, engine,
                  stride_s=stride_s, on_tick=on_tick).run()
    return embeddings


def build_prototypes(name: str, graph: GraphSpec, registry: Registry,
                     demos: list[tuple[Path, Labels]], *, stride_s: float = 0.5,
                     max_side: int | None = 640) -> PrototypeSet:
    if not demos:
        raise PrototypeError("no demo videos: label at least one video with role 'demo'")
    procedures = {labels.procedure_id for _, labels in demos}
    if len(procedures) != 1:
        raise PrototypeError(f"demo videos belong to different procedures: {sorted(procedures)}")
    vectors, labels, sources, encoder_ids = [], [], [], set()
    for path, video_labels in demos:
        kept = 0
        for emb in embed_video(graph, registry, path, stride_s=stride_s, max_side=max_side):
            label = window_label(video_labels.segments, emb.t_start, emb.t_end)
            encoder_ids.add(emb.encoder_id)
            if label is None:
                continue
            vectors.append(emb.vector)
            labels.append(label)
            kept += 1
        sources.append({"video_id": video_labels.video_id, "windows": kept})
    if len(encoder_ids) != 1:
        raise PrototypeError(f"expected one encoder, got {sorted(encoder_ids) or 'none'}")
    taught = set(labels) - {IDLE}
    if not taught:
        raise PrototypeError("no window fell inside a labelled step; check the labels")
    fingerprint = pipeline_hash(graph, registry, embedding_node(graph, registry))
    return PrototypeSet(name=name, encoder_id=encoder_ids.pop(), procedure_id=procedures.pop(),
                        labels=labels, vectors=np.stack(vectors).astype(np.float32),
                        pipeline_hash=fingerprint, sources=sources)


def pipeline_hash(graph: GraphSpec, registry: Registry, embedding_node_id: str) -> str:
    return compile_graph(upstream_graph(graph, embedding_node_id), registry).hash


def check_prototypes(graph: GraphSpec, registry: Registry, prototypes_dir: Path) -> None:
    """Fail before a run if a matching node uses prototypes taught with a different pipeline
    (other window, crop or model settings), whose vectors would not be comparable."""
    for node in graph.nodes:
        name = node.params.get("prototypes")
        spec = registry.get(node.type)
        if not name or spec is None or not any(
                p.type is PortType.ACTION_SCORES for p in spec.outputs):
            continue
        feeds = [e.source for e in graph.edges if e.target == node.id]
        if len(feeds) != 1:
            continue  # compile_graph reports the wiring problem
        prototypes = PrototypeSet.load(prototypes_dir, str(name))
        current = pipeline_hash(graph, registry, feeds[0])
        if prototypes.pipeline_hash != current:
            raise PrototypeError(
                f"prototype set {name!r} was taught with different window, crop or model "
                f"settings than node {node.id!r} now uses; teach it again with this graph")
