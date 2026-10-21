import numpy as np
import pytest

from lotto.models import MODEL_NAMES, make_model
from lotto.models.baselines import ColdModel, HotModel, UniformModel


@pytest.mark.parametrize("name", ["uniform", "hot", "cold"])
def test_proba_valid(name):
    m = make_model(name)
    m.fit([1, 2, 3, 3])
    p = m.predict_proba()
    assert p.shape == (100,) and np.isclose(p.sum(), 1) and np.isfinite(p).all()


def test_hot_ranks_most_frequent_first():
    m = HotModel()
    m.fit([5, 5, 5, 9, 9, 1])
    assert m.top_k(3) == [5, 9, 1]


def test_cold_ranks_never_seen_first_then_oldest():
    m = ColdModel()
    m.fit(list(range(100)) + [0])  # 1 is now the oldest
    assert m.top_k(1) == [1]


def test_uniform_topk_tiebreak():
    m = UniformModel()
    m.fit([])
    assert m.top_k(3) == [0, 1, 2]


def test_set_history_changes_prediction_without_refit():
    m = HotModel()
    m.fit([5, 5])
    m.set_history([5, 5, 7, 7, 7])
    assert m.top_k(1) == [7]


def test_names_and_unknown():
    assert MODEL_NAMES == ("uniform", "hot", "cold", "logistic", "gbm", "mlp")
    assert make_model("hot").name == "hot"
    with pytest.raises(KeyError):
        make_model("lstm")
