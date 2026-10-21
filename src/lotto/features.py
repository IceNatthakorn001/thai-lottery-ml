"""Turn the last L draws into model input: one-hot tens digit + one-hot units digit per draw."""
from __future__ import annotations

import numpy as np


def encode(window: list[int]) -> np.ndarray:
    v = np.zeros(20 * len(window))
    for i, x in enumerate(window):
        v[20 * i + x // 10] = 1
        v[20 * i + 10 + x % 10] = 1
    return v


def make_xy(history: list[int], lags: int) -> tuple[np.ndarray, np.ndarray]:
    rows = range(lags, len(history))
    X = np.array([encode(history[t - lags:t]) for t in rows]).reshape(len(rows), 20 * lags)
    y = np.array([history[t] for t in rows], dtype=int)
    return X, y
