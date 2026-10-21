"""Write the JSON files the static site reads."""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

from lotto.backtest import SPLIT_DATE, BacktestResult
from lotto.io import Draw
from lotto.live import read_scores
from lotto.models import MODEL_NAMES
from lotto.randomness import ALPHA, TestResult

N_TESTS = 14


def _write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def _latest_forecast(pred_dir: Path) -> dict | None:
    files = sorted(pred_dir.glob("after-*.json")) if pred_dir.exists() else []
    return json.loads(files[-1].read_text(encoding="utf-8")) if files else None


def _leaderboard(rows: list[dict]) -> list[dict]:
    board = []
    for name in MODEL_NAMES:
        mine = [r for r in rows if r["model"] == name]
        n = len(mine)
        top1 = sum(int(r["top1_hit"]) for r in mine)
        top10 = sum(int(r["top10_hit"]) for r in mine)
        board.append({"model": name, "n": n, "top1_hits": top1, "top10_hits": top10,
                      "top10_rate": top10 / n if n else None})
    return board


def export_all(draws: list[Draw], tests: list[TestResult], selection: dict, backtests: list[BacktestResult],
               scores_csv: Path, pred_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _write(out_dir / "draws.json", {
        "updated": draws[-1].draw_date if draws else None,
        "count": len(draws),
        "draws": [{"date": d.draw_date, "first_prize": d.first_prize, "last2": d.last2} for d in draws],
    })
    _write(out_dir / "randomness.json", {
        "alpha": ALPHA, "bonferroni_alpha": ALPHA / N_TESTS, "tests": [asdict(t) for t in tests],
    })
    _write(out_dir / "backtest.json", {
        "chance": {"top1": 0.01, "top10": 0.10, "log_loss": math.log(100)},
        "split_date": selection.get("split_date", SPLIT_DATE),
        "selection": selection,
        "results": [asdict(b) for b in backtests],
    })
    rows = [{**r, "top1_hit": int(r["top1_hit"]), "top10_hit": int(r["top10_hit"])} for r in read_scores(scores_csv)]
    _write(out_dir / "live.json", {
        "next_forecast": _latest_forecast(pred_dir),
        "leaderboard": _leaderboard(rows),
        "history": rows,
    })
