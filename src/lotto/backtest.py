"""Walk-forward evaluation with a strict time split.

Validation (before SPLIT_DATE) is used only to pick how many past draws (L) each ML model looks at.
Test (from SPLIT_DATE) is scored once with those choices. A model never sees the draw it predicts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import stats

from lotto.io import Draw, last2_ints
from lotto.models import ML_NAMES, MODEL_NAMES, make_model
from lotto.models.base import N_CLASSES, Model

SPLIT_DATE = "2010-01-01"
LAG_CHOICES = (5, 10, 20)
MIN_TRAIN = 120
ML_REFIT_EVERY = 6
MIN_VALIDATION = 150


@dataclass
class BacktestResult:
    model: str
    n: int
    top1_rate: float
    top10_rate: float
    log_loss: float
    p_value_top10: float
    cumulative_top10: list[int] = field(default_factory=list)


def backtest(model_factory: Callable[[], Model], history: list[int], start: int = MIN_TRAIN,
             refit_every: int = 1) -> BacktestResult:
    model = model_factory()
    top1 = top10 = 0
    loss = 0.0
    cumulative: list[int] = []
    for t in range(start, len(history)):
        past = history[:t]
        if (t - start) % refit_every == 0:
            model.fit(past)
        else:
            model.set_history(past)
        p = model.predict_proba()
        order = np.lexsort((np.arange(N_CLASSES), -p))
        actual = history[t]
        top1 += int(order[0] == actual)
        top10 += int(actual in order[:10])
        loss += -math.log(max(float(p[actual]), 1e-12))
        cumulative.append(top10)
    n = len(cumulative)
    if n == 0:
        return BacktestResult(model.name, 0, 0.0, 0.0, 0.0, 1.0, [])
    p_val = stats.binomtest(top10, n, 0.10, alternative="greater").pvalue
    return BacktestResult(model.name, n, top1 / n, top10 / n, loss / n, float(p_val), cumulative)


def split_index(draws: list[Draw]) -> int:
    for i, d in enumerate(draws):
        if d.draw_date >= SPLIT_DATE:
            return i
    return len(draws)


def select_lags(draws: list[Draw]) -> dict:
    """Pick L for each ML model using ONLY validation draws (before SPLIT_DATE)."""
    validation = last2_ints(draws[:split_index(draws)])
    chosen = {name: LAG_CHOICES[0] for name in ML_NAMES}
    scores: list[dict] = []
    if len(validation) < MIN_VALIDATION:
        return {"split_date": SPLIT_DATE, "chosen": chosen, "scores": scores}
    for name in ML_NAMES:
        best = math.inf
        for lags in LAG_CHOICES:
            r = backtest(lambda n=name, L=lags: make_model(n, L), validation,
                         start=MIN_TRAIN, refit_every=ML_REFIT_EVERY)
            scores.append({"model": name, "lags": lags, "log_loss": r.log_loss, "top10_rate": r.top10_rate})
            if r.log_loss < best:  # strict: ties keep the smaller L
                best, chosen[name] = r.log_loss, lags
    return {"split_date": SPLIT_DATE, "chosen": chosen, "scores": scores}


def run_backtests(draws: list[Draw], chosen: dict[str, int]) -> list[BacktestResult]:
    """Score every model on the test period; training data is everything before each draw."""
    history = last2_ints(draws)
    start = max(MIN_TRAIN, split_index(draws))
    results = []
    for name in MODEL_NAMES:
        if name in ML_NAMES:
            results.append(backtest(lambda n=name: make_model(n, chosen[n]), history, start, ML_REFIT_EVERY))
        else:
            results.append(backtest(lambda n=name: make_model(n), history, start, 1))
    return results
