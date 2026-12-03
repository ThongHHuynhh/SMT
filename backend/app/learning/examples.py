"""Example sets: a few pictures per item, so "this exact item" can be told from similar ones.

Layout under the examples folder (default ``data/examples``)::

    <set>/<label>/<hash>.png      one cropped picture of the item
    <set>/.vectors/<model>.npz    vectors of every picture for one embedder, rebuilt when
                                  a picture is added or removed

Set and label names are safe file names (letters, digits, - and _). Pictures are stored as
PNG under the hash of their pixels, so adding the same crop twice keeps one file.
"""

import contextlib
import hashlib
import json
import threading
import time
import uuid
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.core.names import check_safe_name

PICTURE = "*.png"


class _Lock:
    """A lock that a weak dictionary can hold (``threading.Lock`` takes no weak reference)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()


_CACHE_LOCKS: weakref.WeakValueDictionary[str, _Lock] = weakref.WeakValueDictionary()
_CACHE_LOCKS_GUARD = threading.Lock()


@dataclass(frozen=True, slots=True)
class ExampleVectors:
    labels: tuple[str, ...]  # one per row
    matrix: np.ndarray  # N x D float32, rows of length 1
    signature: str


def add_picture(root: Path, set_name: str, label: str, image: np.ndarray) -> Path:
    """Store one cropped picture (H x W x 3 uint8 BGR) as an example of ``label``."""
    check_safe_name(set_name)
    check_safe_name(label)
    if label.lower() == "unknown":
        raise ValueError("'unknown' names boxes like no example; pick another label")
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 8:
        raise ValueError("an example picture must be a colour image of at least 8 x 8 pixels")
    folder = root / set_name / label
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(np.ascontiguousarray(image).tobytes()
                            + repr(image.shape).encode()).hexdigest()[:16]
    path = folder / f"{digest}.png"
    if not path.exists():
        ok, data = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("could not encode the picture")
        _publish(path, lambda tmp: tmp.write_bytes(data.tobytes()))
    return path


def _publish(path: Path, write: Callable[[Path], object]) -> None:
    """Write through a temporary file of this writer only, then move it into place. The file
    names content (a picture's hash, a cache's signature), so when another writer got there
    first, or Windows refuses to replace a file someone has open, what is there will do. The
    temporary file never stays behind; ones left by a crash are removed after an hour."""
    _remove_stale(path.parent)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write(tmp)
        try:
            tmp.replace(path)
        except PermissionError:
            if not path.exists():
                raise
    finally:
        tmp.unlink(missing_ok=True)


def _remove_stale(folder: Path, max_age_s: float = 3600.0) -> None:
    cutoff = time.time() - max_age_s
    for leftover in folder.glob(".*.tmp"):
        with contextlib.suppress(OSError):
            if leftover.stat().st_mtime < cutoff:
                leftover.unlink()


def pictures(root: Path, set_name: str) -> list[tuple[str, Path]]:
    """(label, path) of every picture in the set, in a fixed order."""
    check_safe_name(set_name)
    folder = root / set_name
    if not folder.is_dir():
        return []
    labels = [d for d in sorted(folder.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    return [(label.name, path) for label in labels for path in sorted(label.glob(PICTURE))]


def list_sets(root: Path) -> dict[str, dict[str, int]]:
    """Set name -> label -> number of pictures."""
    if not root.is_dir():
        return {}
    out: dict[str, dict[str, int]] = {}
    for folder in sorted(root.iterdir()):
        if folder.is_dir() and not folder.name.startswith("."):
            counts: dict[str, int] = {}
            for label, _ in pictures(root, folder.name):
                counts[label] = counts.get(label, 0) + 1
            out[folder.name] = counts
    return out


def signature(items: list[tuple[str, Path]]) -> str:
    """Changes when a picture is added, removed, renamed or rewritten (by content, so also a
    rewrite that keeps size and time). Pictures are small crops, so reading them is cheap."""
    digest = hashlib.sha256()
    for label, path in items:
        digest.update(json.dumps([label, path.name]).encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def load_vectors(root: Path, set_name: str, model_key: str,
                 embed: Callable[[list[np.ndarray]], np.ndarray]) -> ExampleVectors:
    """Vectors of every picture of the set for one embedder, from the cache file when it
    matches the pictures, else computed with ``embed`` and cached. One caller per cache file
    at a time in this process (a run and the live monitor may ask together)."""
    check_safe_name(model_key.replace(".", "-"))
    cache = root / set_name / ".vectors" / f"{model_key}.npz"
    with _CACHE_LOCKS_GUARD:
        lock = _CACHE_LOCKS.get(str(cache.resolve()))
        if lock is None:
            lock = _CACHE_LOCKS[str(cache.resolve())] = _Lock()
    with lock.lock:  # ``lock`` held here keeps its entry alive; unused ones are dropped
        return _load_vectors(root, set_name, cache, embed)


def _load_vectors(root: Path, set_name: str, cache: Path,
                  embed: Callable[[list[np.ndarray]], np.ndarray]) -> ExampleVectors:
    items = pictures(root, set_name)
    if not items:
        raise ValueError(f"example set {set_name!r} has no pictures in {root / set_name}; "
                         "add some with `vi examples add`")
    sig = signature(items)
    labels = tuple(label for label, _ in items)
    if cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as data:
                if str(data["signature"]) == sig and len(data["matrix"]) == len(items):
                    return ExampleVectors(labels, data["matrix"].astype(np.float32), sig)
        except (OSError, KeyError, ValueError):
            pass  # rebuilt below
    images = []
    for _, path in items:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot read example picture {path}")
        images.append(image)
    matrix = np.asarray(embed(images), np.float32)
    def write(tmp: Path) -> None:
        tmp.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("wb") as fh:  # a file object: np.savez adds no .npz suffix to it
            np.savez(fh, signature=np.array(sig), matrix=matrix)

    with contextlib.suppress(OSError):  # a cache (e.g. a read-only set): computed again next time
        cache.parent.mkdir(parents=True, exist_ok=True)
        _publish(cache, write)
    return ExampleVectors(labels, matrix, sig)
