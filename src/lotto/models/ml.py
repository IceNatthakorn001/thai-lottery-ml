"""Machine-learning models (scikit-learn) on lag features."""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from lotto.features import encode, make_xy
from lotto.models.base import N_CLASSES, Model, blend


class SklearnModel(Model):
    def __init__(self, name: str, factory: Callable[[], ClassifierMixin], lags: int) -> None:
        super().__init__()
        self.name = name
        self.factory = factory
        self.lags = lags
        self.estimator: ClassifierMixin | None = None

    def fit(self, history: list[int]) -> None:
        self.set_history(history)
        self.estimator = None
        if len(history) < self.lags + 1:
            return
        X, y = make_xy(list(history), self.lags)
        if len(set(y.tolist())) < 2:
            return
        est = self.factory()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            # 100 classes from a few hundred draws is expected here
            warnings.filterwarnings("ignore", message="The number of unique classes")
            est.fit(X, y)
        self.estimator = est

    def predict_proba(self) -> np.ndarray:
        if self.estimator is None or len(self._history) < self.lags:
            return np.full(N_CLASSES, 1.0 / N_CLASSES)
        x = encode(self._history[-self.lags:]).reshape(1, -1)
        p_known = self.estimator.predict_proba(x)[0]
        p = np.zeros(N_CLASSES)
        p[self.estimator.classes_.astype(int)] = p_known
        return blend(p)


FACTORIES: dict[str, Callable[[], ClassifierMixin]] = {
    "logistic": lambda: LogisticRegression(max_iter=1000, C=0.1),
    "gbm": lambda: HistGradientBoostingClassifier(max_iter=50, max_depth=3, random_state=0),
    "mlp": lambda: MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=500, random_state=0),
}
