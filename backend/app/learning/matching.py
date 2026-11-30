"""Few-shot matching of one embedding against a prototype set. Pure numpy."""

from enum import StrEnum

import numpy as np

from app.learning.prototypes import PrototypeSet
from app.platform.types import UNKNOWN


class Method(StrEnum):
    KNN = "knn"  # mean of the k most similar references of each class
    PROTOTYPE = "prototype"  # similarity to each class's mean reference


class Matcher:
    def __init__(self, prototypes: PrototypeSet, *, method: Method = Method.KNN, k: int = 3,
                 unknown_threshold: float = 0.5) -> None:
        self.prototypes = prototypes
        self.method, self.k, self.unknown_threshold = method, k, unknown_threshold
        labels = np.array(prototypes.labels)
        self._classes = prototypes.classes
        self._members = {c: prototypes.vectors[labels == c] for c in self._classes}
        means = np.stack([self._members[c].mean(axis=0) for c in self._classes])
        self._means = means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)

    def scores(self, vector: np.ndarray) -> dict[str, float]:
        if self.method is Method.PROTOTYPE:
            sims = self._means @ vector
            return {c: float(s) for c, s in zip(self._classes, sims, strict=True)}
        result = {}
        for c, members in self._members.items():
            sims = np.sort(members @ vector)[::-1][: self.k]
            result[c] = float(sims.mean())
        return result

    def label(self, scores: dict[str, float]) -> str:
        best, score = max(scores.items(), key=lambda kv: kv[1])
        return best if score >= self.unknown_threshold else UNKNOWN
