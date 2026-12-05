"""Prototype sets: reference embeddings per step, taught from labelled demo videos.

Teaching runs the monitoring graph itself (only the part upstream of the model
node) over each demo video, so teach-time and run-time windows, crops and model
settings are identical. Every window embedding is kept (not just one mean per
step), so several valid ways of doing a step stay separate.

Stored as ``<dir>/<name>/index.json`` plus the vectors file it names
(``vectors-<id>.npy``, M x D float32). Writing a new vectors file and then
replacing ``index.json`` makes a save atomic: a reader sees the old set or the
new one, never old labels with new vectors. ``vectors.npy`` is also written,
after the index, for releases before 2026-12-05 that read only that file.
"""

import base64
import hashlib
import io
import json
import re
import threading
import time
import uuid
from collections.abc import Callable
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

_VECTORS_FILE = re.compile(r"vectors(-[0-9a-f]{1,32})?\.npy")
# Superseded vectors files are deleted only when this old: a reader holding the old index,
# or another process saving the same set right now, still finds its file.
KEEP_OLD_VECTORS_S = 600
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
        buffer = io.BytesIO()
        np.save(buffer, self.vectors.astype(np.float32), allow_pickle=False)
        data = buffer.getvalue()
        vectors_file = f"vectors-{uuid.uuid4().hex[:16]}.npy"
        replace_atomic(folder / vectors_file, data)
        index = {"name": self.name, "encoder_id": self.encoder_id,
                 "pipeline_hash": self.pipeline_hash,
                 "procedure_id": self.procedure_id, "labels": self.labels,
                 "created_at": self.created_at.isoformat(), "sources": self.sources,
                 "vectors": vectors_file}
        replace_atomic(folder / "index.json", json.dumps(index, indent=2))  # the commit point
        replace_atomic(folder / "vectors.npy", data)  # for older releases
        current = _vectors_name(folder)  # re-read: another process may have saved meanwhile
        now = time.time()
        for old in folder.glob("vectors-*.npy"):
            try:
                stale = now - old.stat().st_mtime > KEEP_OLD_VECTORS_S
            except OSError:
                continue
            if old.name not in (vectors_file, current) and stale:
                old.unlink(missing_ok=True)
        return folder

    @classmethod
    def load(cls, root: Path, name: str) -> "PrototypeSet":
        folder = root / name
        if not is_safe_name(name) or not (folder / "index.json").is_file():
            raise PrototypeError(f"prototype set {name!r} not found in {root}")
        for _ in range(3):  # an index replaced while reading: read the new pair
            text = (folder / "index.json").read_text(encoding="utf-8")
            index = json.loads(text)
            vectors_file = str(index.get("vectors", "vectors.npy"))
            if not _VECTORS_FILE.fullmatch(vectors_file):
                raise PrototypeError(f"prototype set {name!r} is damaged: bad vectors file name")
            vectors = np.load(folder / vectors_file, allow_pickle=False)
            if (folder / "index.json").read_text(encoding="utf-8") == text:
                break
        if len(vectors) != len(index["labels"]):
            raise PrototypeError(f"prototype set {name!r} is damaged: label count mismatch")
        return cls(name=index["name"], encoder_id=index["encoder_id"],
                   procedure_id=index["procedure_id"], labels=list(index["labels"]),
                   vectors=vectors.astype(np.float32),
                   pipeline_hash=str(index.get("pipeline_hash", "")),
                   created_at=datetime.fromisoformat(index["created_at"]),
                   sources=list(index.get("sources", [])))


def _npy(vectors: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, vectors.astype(np.float32), allow_pickle=False)
    return buffer.getvalue()


def set_version(prototypes: PrototypeSet) -> str:
    """Same on the cloud and on an edge for the same taught set: its vectors, labels,
    pipeline and teaching time."""
    digest = hashlib.sha256(_npy(prototypes.vectors))
    digest.update(json.dumps([prototypes.labels, prototypes.pipeline_hash,
                              prototypes.encoder_id, prototypes.created_at.isoformat()],
                             sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def to_bundle(prototypes: PrototypeSet) -> dict[str, Any]:
    """A taught set as one JSON object, to send to an edge."""
    return {"name": prototypes.name, "encoder_id": prototypes.encoder_id,
            "procedure_id": prototypes.procedure_id, "labels": prototypes.labels,
            "pipeline_hash": prototypes.pipeline_hash,
            "created_at": prototypes.created_at.isoformat(), "sources": prototypes.sources,
            "vectors_npy": base64.b64encode(_npy(prototypes.vectors)).decode("ascii"),
            "version": set_version(prototypes)}


def from_bundle(bundle: dict[str, Any]) -> PrototypeSet:
    """The set a bundle holds; PrototypeError when it is damaged or its version is wrong."""
    try:
        vectors = np.load(io.BytesIO(base64.b64decode(bundle["vectors_npy"], validate=True)),
                          allow_pickle=False)
        prototypes = PrototypeSet(
            name=str(bundle["name"]), encoder_id=str(bundle["encoder_id"]),
            procedure_id=str(bundle["procedure_id"]), labels=[str(x) for x in bundle["labels"]],
            vectors=vectors.astype(np.float32), pipeline_hash=str(bundle["pipeline_hash"]),
            created_at=datetime.fromisoformat(str(bundle["created_at"])),
            sources=list(bundle.get("sources") or []))
    except (KeyError, TypeError, ValueError) as exc:
        raise PrototypeError(f"damaged prototype set bundle: {exc}") from exc
    if (vectors.ndim != 2 or len(vectors) != len(prototypes.labels)
            or not is_safe_name(prototypes.name)):
        raise PrototypeError("damaged prototype set bundle: bad name or shape")
    if set_version(prototypes) != bundle.get("version"):
        raise PrototypeError("prototype set bundle does not match its version")
    return prototypes


def _vectors_name(folder: Path) -> str | None:
    """The vectors file the current index names, if any."""
    try:
        name = json.loads((folder / "index.json").read_text(encoding="utf-8")).get("vectors")
    except (OSError, ValueError, AttributeError):
        return None
    return name if isinstance(name, str) and _VECTORS_FILE.fullmatch(name) else None


def list_prototype_sets(root: Path) -> list[dict[str, Any]]:
    """Name, procedure, model, references per class and sources of each saved set (index
    files only, no vectors). Unreadable sets are listed with an error."""
    rows: list[dict[str, Any]] = []
    if not root.is_dir():
        return rows
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and is_safe_name(p.name)):
        index_path = folder / "index.json"
        if not index_path.is_file():
            continue
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            labels = [str(label) for label in index["labels"]]
            rows.append({"name": folder.name, "procedure_id": str(index["procedure_id"]),
                         "encoder_id": str(index["encoder_id"]),
                         "created_at": str(index["created_at"]),
                         "references": {c: labels.count(c) for c in sorted(set(labels))},
                         "sources": list(index.get("sources", []))})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rows.append({"name": folder.name, "error": f"unreadable: {exc}"})
    return rows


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
                max_side: int | None, on_time: Callable[[float], None] | None = None,
                cancel: threading.Event | None = None) -> list[Embedding]:
    """Run ``graph`` over a video and collect the model node's embedding at every tick.

    ``on_time`` gets each tick's time; ``cancel`` stops the replay after the current frame."""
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
        if on_time is not None:
            on_time(result.tick_ts)

    OfflineRunner(VideoFileSource(video, camera_id=camera, max_side=max_side), buffer, engine,
                  stride_s=stride_s, on_tick=on_tick, cancel=cancel).run()
    return embeddings


def build_prototypes(name: str, graph: GraphSpec, registry: Registry,
                     demos: list[tuple[Path, Labels]], *, stride_s: float = 0.5,
                     max_side: int | None = 640,
                     progress: Callable[[int, int, float], None] | None = None,
                     cancel: threading.Event | None = None) -> PrototypeSet:
    """``progress(done, total, video_ts)`` per tick; a set ``cancel`` stops early (the caller
    must not save the partial set)."""
    if not demos:
        raise PrototypeError("no demo videos: label at least one video with role 'demo'")
    procedures = {labels.procedure_id for _, labels in demos}
    if len(procedures) != 1:
        raise PrototypeError(f"demo videos belong to different procedures: {sorted(procedures)}")
    vectors, labels, sources, encoder_ids = [], [], [], set()
    for done, (path, video_labels) in enumerate(demos):
        kept = 0

        def on_time(ts: float, done: int = done) -> None:
            if progress is not None:
                progress(done, len(demos), ts)

        for emb in embed_video(graph, registry, path, stride_s=stride_s, max_side=max_side,
                               on_time=on_time, cancel=cancel):
            label = window_label(video_labels.segments, emb.t_start, emb.t_end)
            encoder_ids.add(emb.encoder_id)
            if label is None:
                continue
            vectors.append(emb.vector)
            labels.append(label)
            kept += 1
        sources.append({"video_id": video_labels.video_id, "windows": kept})
        if cancel is not None and cancel.is_set():
            break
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
