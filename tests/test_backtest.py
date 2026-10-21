import math

import numpy as np
from helpers import synth

import lotto.backtest as backtest_mod
from lotto.backtest import backtest, run_backtests, select_lags, split_index
from lotto.models import MODEL_NAMES, make_model
from lotto.models.base import Model


class Spy(Model):
    name = "spy"

    def __init__(self):
        super().__init__()
        self.seen = []
        self.fit_last = []

    def fit(self, history):
        super().fit(history)
        self.fit_last.append(history[-1])

    def predict_proba(self):
        self.seen.append((len(self._history), self._history[-1]))
        return np.full(100, 0.01)


def test_no_leakage_model_never_sees_target():
    spy = Spy()
    backtest(lambda: spy, [i % 100 for i in range(200)], start=120, refit_every=6)  # value = index % 100
    assert spy.seen == [(t, (t - 1) % 100) for t in range(120, 200)]
    assert spy.fit_last == [(t - 1) % 100 for t in range(120, 200, 6)]


def test_uniform_matches_chance():
    r = backtest(lambda: make_model("uniform"), list(np.random.default_rng(1).integers(0, 100, 2000)))
    assert abs(r.top10_rate - 0.10) < 0.03 and abs(r.log_loss - math.log(100)) < 1e-6


def test_cumulative_length():
    r = backtest(lambda: make_model("hot"), [1] * 130)
    assert r.n == 10 and r.cumulative_top10[-1] == 10


def test_split_index():
    assert split_index(synth(30, 5)) == 30
    assert split_index(synth(30, 0)) == 30


def test_select_lags_never_reads_test_period(monkeypatch):
    monkeypatch.setattr(backtest_mod, "ML_REFIT_EVERY", 40)  # speed only
    seen = []
    real = backtest_mod.backtest
    monkeypatch.setattr(backtest_mod, "backtest", lambda f, h, **k: seen.append(len(h)) or real(f, h, **k))
    sel = select_lags(synth(200, 50))
    assert set(seen) == {200} and set(sel["chosen"]) == {"logistic", "gbm", "mlp"} and len(sel["scores"]) == 9
    assert all(v in (5, 10, 20) for v in sel["chosen"].values())
    assert sel["split_date"] == "2010-01-01"


def test_select_lags_small_validation_defaults_to_5():
    sel = select_lags(synth(100, 50))
    assert sel["chosen"] == {"logistic": 5, "gbm": 5, "mlp": 5} and sel["scores"] == []


def test_run_backtests_scores_test_period_only(monkeypatch):
    monkeypatch.setattr(backtest_mod, "ML_REFIT_EVERY", 40)  # speed only
    res = run_backtests(synth(200, 50), {"logistic": 5, "gbm": 5, "mlp": 5})
    assert [r.model for r in res] == list(MODEL_NAMES) and all(r.n == 50 for r in res)
