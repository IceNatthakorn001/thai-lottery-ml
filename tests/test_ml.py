import numpy as np
import pytest

from lotto.features import encode, make_xy
from lotto.models import make_model


def test_encode_shape_and_bits():
    v = encode([12, 34, 56, 78, 90])
    assert v.shape == (100,) and v.sum() == 10


def test_make_xy_alignment():
    X, y = make_xy(list(range(10)), lags=5)
    assert X.shape == (5, 100) and list(y) == [5, 6, 7, 8, 9]


@pytest.mark.parametrize("lags", [5, 10, 20])
def test_model_respects_lags(lags):
    m = make_model("logistic", lags=lags)
    m.fit(list(range(100)) * 2)
    assert m.estimator.n_features_in_ == 20 * lags


@pytest.mark.parametrize("name", ["logistic", "gbm", "mlp"])
def test_unseen_classes_still_get_finite_probs(name):
    hist = [3, 7, 11, 3, 7, 11] * 10  # only 3 classes ever seen
    m = make_model(name)
    m.fit(hist)
    p = m.predict_proba()
    assert p.shape == (100,) and np.isclose(p.sum(), 1) and (p > 0).all()


@pytest.mark.parametrize("name", ["logistic", "gbm", "mlp"])
def test_learns_obvious_pattern(name):
    hist = [i % 7 * 10 for i in range(300)]  # deterministic cycle
    m = make_model(name)
    m.fit(hist)
    assert m.top_k(1) == [300 % 7 * 10]


@pytest.mark.parametrize("name", ["logistic", "gbm", "mlp"])
def test_too_little_history_falls_back_to_uniform(name):
    m = make_model(name, lags=5)
    m.fit([1, 2, 3])
    assert np.allclose(m.predict_proba(), 0.01)
