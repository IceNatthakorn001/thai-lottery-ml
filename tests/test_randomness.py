import numpy as np

from lotto.io import Draw
from lotto.randomness import chi2_uniform, ljung_box, pair_independence, run_all, runs_test

rng = np.random.default_rng(0)


def test_uniform_data_passes_chi2():
    assert chi2_uniform(list(rng.integers(0, 100, 5000)), 100, "x").passed


def test_skewed_data_fails_chi2():
    assert not chi2_uniform([7] * 300 + list(range(100)), 100, "x").passed


def test_runs_detects_alternation():
    assert not runs_test([10, 90] * 100, "x").passed


def test_runs_passes_random():
    assert runs_test(list(np.random.default_rng(5).integers(0, 100, 800)), "x").passed


def test_ljung_box_detects_trend():
    assert not ljung_box([i % 100 for i in range(400)], "x").passed


def test_pair_independence_detects_copy():
    a = list(rng.integers(0, 10, 2000))
    assert not pair_independence(a, a, "x").passed


def test_run_all_shape():
    draws = [Draw(f"2010-01-{i % 28 + 1:02d}", f"{rng.integers(0, 10**6):06d}", f"{rng.integers(0, 100):02d}")
             for i in range(400)]
    res = run_all(draws + [Draw("1994-12-30", "6284069", "90")])  # 7-digit row must not crash
    assert len(res) == 14 and res[0].target == "last2" and res[6].target == "first_prize_d6"
    assert [r.name for r in res[7:9]] == ["runs", "ljung_box"]
    assert res[9].target == "first_prize_d1_d2" and res[13].target == "first_prize_d5_d6"
