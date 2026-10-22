"""Live forecast log: predict the next draw before it happens, score it after.

Forecast files are never overwritten, so the git history proves each forecast came first.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from lotto.io import DATA_DIR, Draw, last2_ints
from lotto.models import ML_NAMES, MODEL_NAMES, make_model

PRED_DIR = DATA_DIR / "predictions"
SCORES_CSV = DATA_DIR / "scores.csv"
BANGKOK = timezone(timedelta(hours=7))
SCORE_FIELDS = ["after", "draw_date", "model", "actual", "top1_hit", "top10_hit"]


def write_forecast(draws: list[Draw], pred_dir: Path, made_at: str, chosen: dict[str, int]) -> Path | None:
    after = draws[-1].draw_date
    path = pred_dir / f"after-{after}.json"
    if path.exists():
        return None
    history = last2_ints(draws)
    models = {}
    for name in MODEL_NAMES:
        lags = chosen[name] if name in ML_NAMES else None
        m = make_model(name, lags) if lags else make_model(name)
        m.fit(history)
        models[name] = {"lags": lags, "top10": [f"{x:02d}" for x in m.top_k(10)]}
    pred_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"after": after, "made_at": made_at, "models": models}, indent=1), encoding="utf-8")
    return path


def read_scores(scores_csv: Path) -> list[dict]:
    if not scores_csv.exists():
        return []
    with scores_csv.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _made_before(made_at: str, draw_date: str) -> bool:
    """True only if the forecast was made on a Bangkok calendar day before the draw day.

    A forecast written on draw day (e.g. after the job was down for weeks) is never scored,
    so the log can't count a "prediction" made once the result could be known.
    """
    try:
        made = datetime.fromisoformat(made_at.replace("Z", "+00:00"))
    except ValueError:
        return False
    if made.tzinfo is None:
        return False
    return made.astimezone(BANGKOK).date().isoformat() < draw_date


def score_forecasts(draws: list[Draw], pred_dir: Path, scores_csv: Path) -> int:
    done = {(r["after"], r["model"]) for r in read_scores(scores_csv)}
    new_rows = []
    for f in sorted(pred_dir.glob("after-*.json")):
        fc = json.loads(f.read_text(encoding="utf-8"))
        nxt = next((d for d in draws if d.draw_date > fc["after"]), None)
        if nxt is None or not _made_before(fc["made_at"], nxt.draw_date):
            continue
        for name, m in fc["models"].items():
            if (fc["after"], name) in done:
                continue
            new_rows.append({"after": fc["after"], "draw_date": nxt.draw_date, "model": name,
                             "actual": nxt.last2, "top1_hit": int(m["top10"][0] == nxt.last2),
                             "top10_hit": int(nxt.last2 in m["top10"])})
    if new_rows:
        new_file = not scores_csv.exists() or scores_csv.stat().st_size == 0
        scores_csv.parent.mkdir(parents=True, exist_ok=True)
        with scores_csv.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=SCORE_FIELDS, lineterminator="\n")
            if new_file:
                w.writeheader()
            w.writerows(new_rows)
    return len(new_rows)
