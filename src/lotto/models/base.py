"""Common interface for every model: predict a probability for each of the 100 last-2 numbers."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

N_CLASSES = 100


def blend(p: np.ndarray) -> np.ndarray:
    """Mix with uniform so no number gets probability 0 (keeps log-loss finite)."""
    q = 0.95 * np.asarray(p, dtype=float) + 0.05 / N_CLASSES
    return q / q.sum()


class Model(ABC):
    name: str = "model"

    def __init__(self) -> None:
        self._history: list[int] = []

    def set_history(self, history: list[int]) -> None:
        """Condition on these past draws without retraining."""
        self._history = list(history)

    def fit(self, history: list[int]) -> None:
        self.set_history(history)

    @abstractmethod
    def predict_proba(self) -> np.ndarray:
        """Probabilities (shape (100,), sum 1) for the draw right after the stored history."""

    def top_k(self, k: int) -> list[int]:
        p = self.predict_proba()
        order = np.lexsort((np.arange(N_CLASSES), -p))  # high prob first, ties → lower number
        return [int(i) for i in order[:k]]
