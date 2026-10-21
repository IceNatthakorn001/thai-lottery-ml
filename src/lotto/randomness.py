"""Statistical tests: is the lottery consistent with fair, independent draws?"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from lotto.io import Draw, last2_ints

ALPHA = 0.05


@dataclass
class TestResult:
    __test__ = False  # not a pytest test class

    name: str
    target: str
    statistic: float
    p_value: float
    passed: bool  # True = consistent with random at ALPHA


def _result(name: str, target: str, statistic: float, p: float) -> TestResult:
    return TestResult(name, target, float(statistic), float(p), bool(p >= ALPHA))


def chi2_uniform(values: list[int], bins: int, target: str) -> TestResult:
    counts = np.bincount(np.asarray(values, dtype=int), minlength=bins)[:bins]
    stat, p = stats.chisquare(counts)
    return _result("chi2_uniform", target, stat, p)


def runs_test(values: list[int], target: str) -> TestResult:
    """Wald-Wolfowitz runs test above/below the median (values equal to the median dropped)."""
    x = np.asarray(values, dtype=float)
    med = np.median(x)
    signs = x[x != med] > med
    n1, n2 = int(signs.sum()), int((~signs).sum())
    n = n1 + n2
    if n1 == 0 or n2 == 0:
        return _result("runs", target, 0.0, 0.0)
    runs = 1 + int(np.count_nonzero(signs[1:] != signs[:-1]))
    mean = 2 * n1 * n2 / n + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n * n * (n - 1))
    z = (runs - mean) / math.sqrt(var)
    return _result("runs", target, z, 2 * stats.norm.sf(abs(z)))


def ljung_box(values: list[int], target: str, lags: int = 10) -> TestResult:
    df = acorr_ljungbox(np.asarray(values, dtype=float), lags=[lags])
    return _result("ljung_box", target, df["lb_stat"].iloc[0], df["lb_pvalue"].iloc[0])


def pair_independence(a: list[int], b: list[int], target: str) -> TestResult:
    table = np.zeros((10, 10), dtype=int)
    np.add.at(table, (np.asarray(a, dtype=int), np.asarray(b, dtype=int)), 1)
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]  # drop empty rows/cols
    stat, p, _, _ = stats.chi2_contingency(table)
    return _result("pair_independence", target, stat, p)


def run_all(draws: list[Draw]) -> list[TestResult]:
    last2 = last2_ints(draws)
    six = [d.first_prize for d in draws if len(d.first_prize) == 6]
    digits = [[int(f[i]) for f in six] for i in range(6)]
    res = [chi2_uniform(last2, 100, "last2")]
    res += [chi2_uniform(digits[i], 10, f"first_prize_d{i + 1}") for i in range(6)]
    res.append(runs_test(last2, "last2"))
    res.append(ljung_box(last2, "last2"))
    res += [pair_independence(digits[i], digits[i + 1], f"first_prize_d{i + 1}_d{i + 2}") for i in range(5)]
    return res
