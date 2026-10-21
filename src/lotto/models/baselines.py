"""Simple baselines: pure chance, "hot" numbers and "cold" numbers."""
from __future__ import annotations

import numpy as np

from lotto.models.base import N_CLASSES, Model


class UniformModel(Model):
    name = "uniform"

    def predict_proba(self) -> np.ndarray:
        return np.full(N_CLASSES, 1.0 / N_CLASSES)


class HotModel(Model):
    """Numbers that came up most often so far (Laplace +1)."""
    name = "hot"

    def predict_proba(self) -> np.ndarray:
        counts = np.bincount(np.asarray(self._history, dtype=int), minlength=N_CLASSES) + 1.0
        return counts / counts.sum()


class ColdModel(Model):
    """Numbers that have not come up for the longest time."""
    name = "cold"

    def predict_proba(self) -> np.ndarray:
        n = len(self._history)
        score = np.full(N_CLASSES, n + 1.0)  # never seen
        for i, v in enumerate(self._history):
            score[v] = n - i  # draws since last seen
        return score / score.sum()
