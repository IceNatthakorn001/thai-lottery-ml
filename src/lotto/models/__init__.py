"""Model registry."""
from __future__ import annotations

from lotto.models.base import Model
from lotto.models.baselines import ColdModel, HotModel, UniformModel

MODEL_NAMES = ("uniform", "hot", "cold", "logistic", "gbm", "mlp")
ML_NAMES = ("logistic", "gbm", "mlp")

_BASELINES = {"uniform": UniformModel, "hot": HotModel, "cold": ColdModel}


def make_model(name: str, lags: int = 5) -> Model:
    """Build a fresh model by name. Baselines ignore `lags`."""
    if name in _BASELINES:
        return _BASELINES[name]()
    raise KeyError(name)
