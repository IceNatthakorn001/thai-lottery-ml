import json

from lotto.backtest import BacktestResult
from lotto.export import export_all
from lotto.io import Draw
from lotto.live import write_forecast
from lotto.randomness import TestResult


def test_export_preserves_leading_zeros(tmp_path):
    draws = [Draw("2026-10-16", "011781", "07")]
    export_all(draws, [], {"chosen": {}, "scores": []}, [], tmp_path / "scores.csv", tmp_path / "pred", tmp_path)
    d = json.loads((tmp_path / "draws.json").read_text())
    assert d["draws"][0] == {"date": "2026-10-16", "first_prize": "011781", "last2": "07"}
    assert d["updated"] == "2026-10-16" and d["count"] == 1


def test_export_contents(tmp_path):
    draws = [Draw("2026-10-01", "111111", "11"), Draw("2026-10-16", "011781", "48")]
    pred = tmp_path / "pred"
    write_forecast(draws[:1], pred, "2026-10-01T10:00:00+00:00", {"logistic": 5, "gbm": 5, "mlp": 5})
    write_forecast(draws, pred, "2026-10-16T10:00:00+00:00", {"logistic": 5, "gbm": 5, "mlp": 5})
    from lotto.live import score_forecasts
    score_forecasts(draws, pred, tmp_path / "scores.csv")
    tests = [TestResult("chi2_uniform", "last2", 1.0, 0.5, True)]
    bt = [BacktestResult("uniform", 10, 0.0, 0.1, 4.6, 0.5, [1] * 10)]
    sel = {"split_date": "2010-01-01", "chosen": {"logistic": 5}, "scores": []}
    out = tmp_path / "out"
    export_all(draws, tests, sel, bt, tmp_path / "scores.csv", pred, out)
    r = json.loads((out / "randomness.json").read_text())
    assert r["alpha"] == 0.05 and abs(r["bonferroni_alpha"] - 0.05 / 14) < 1e-12 and r["tests"][0]["p_value"] == 0.5
    b = json.loads((out / "backtest.json").read_text())
    assert b["split_date"] == "2010-01-01" and b["selection"]["chosen"] == {"logistic": 5}
    assert b["results"][0]["model"] == "uniform" and abs(b["chance"]["log_loss"] - 4.60517) < 1e-4
    live = json.loads((out / "live.json").read_text())
    assert live["next_forecast"]["after"] == "2026-10-16"
    assert len(live["leaderboard"]) == 6 and len(live["history"]) == 6
    hot = next(x for x in live["leaderboard"] if x["model"] == "hot")
    assert hot["n"] == 1 and hot["top10_hits"] in (0, 1)
    assert all(isinstance(h["top10_hit"], int) and isinstance(h["top1_hit"], int) for h in live["history"])
