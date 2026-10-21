"""Command line: `python -m lotto.pipeline backfill|update`."""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

from lotto.backtest import run_backtests, select_lags
from lotto.export import export_all
from lotto.glo import Poster, requests_poster
from lotto.io import load_draws, save_draws
from lotto.live import score_forecasts, write_forecast
from lotto.myhora import fetch_myhora, merge_sources, parse_myhora
from lotto.randomness import run_all
from lotto.scrape import rebuild_from_raw, scrape_new

MYHORA_FILE = "myhora_vx35.html"


def backfill(today: date, root: Path = Path(".")) -> None:
    data = root / "data"
    raw = data / "raw"
    csv = data / "draws.csv"
    raw.mkdir(parents=True, exist_ok=True)
    scrape_new(csv, raw, today)
    glo = rebuild_from_raw(raw)
    page_file = raw / MYHORA_FILE
    if page_file.exists():
        page = page_file.read_text(encoding="utf-8")
    else:
        page = fetch_myhora()
        page_file.write_text(page, encoding="utf-8")
    draws = merge_sources(glo, parse_myhora(page))
    save_draws(csv, draws)
    d = load_draws(csv)
    print(f"{len(d)} draws, first {d[0].draw_date}, last {d[-1].draw_date}")


def _up_to_date(last_draw: str, data: Path, site: Path) -> bool:
    """True when the forecast for the next draw exists and the site shows the latest draw."""
    if not (data / "predictions" / f"after-{last_draw}.json").exists():
        return False
    try:
        return json.loads((site / "draws.json").read_text(encoding="utf-8")).get("updated") == last_draw
    except (OSError, ValueError):
        return False


def update(today: date, post: Poster = requests_poster, sleep: Callable[[float], None] = time.sleep,
           root: Path = Path(".")) -> bool:
    """Fetch new draws; if any (or the site was never built), score, forecast, test and export.

    Returns False and writes nothing (except the scan marker) when there is no new draw.
    """
    data, site = root / "data", root / "site" / "data"
    raw, csv = data / "raw", data / "draws.csv"
    raw.mkdir(parents=True, exist_ok=True)
    if not load_draws(csv):
        raise SystemExit(f"{csv} is empty: run `python -m lotto.pipeline backfill` first")
    new = scrape_new(csv, raw, today, post, sleep)
    draws = load_draws(csv)
    # Draws saved to raw by an earlier run that failed before writing the CSV
    known = {d.draw_date for d in draws}
    recovered = [d for d in rebuild_from_raw(raw) if d.draw_date not in known]
    if not new and not recovered and _up_to_date(draws[-1].draw_date, data, site):
        return False
    if recovered:
        save_draws(csv, draws + recovered)
        draws = load_draws(csv)
    sel_file = data / "selection.json"
    if sel_file.exists():
        selection = json.loads(sel_file.read_text(encoding="utf-8"))
    else:
        selection = select_lags(draws)
        sel_file.write_text(json.dumps(selection, indent=1), encoding="utf-8")
    chosen = selection["chosen"]
    pred, scores = data / "predictions", data / "scores.csv"
    score_forecasts(draws, pred, scores)
    write_forecast(draws, pred, datetime.now(timezone.utc).isoformat(timespec="seconds"), chosen)
    export_all(draws, run_all(draws), selection, run_backtests(draws, chosen), scores, pred, site)
    return True


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lotto.pipeline")
    p.add_argument("command", choices=["backfill", "update"])
    args = p.parse_args(argv)
    if args.command == "backfill":
        backfill(date.today())
        return
    changed = update(date.today())
    draws = load_draws(Path("data") / "draws.csv")
    print(f"new draw: {draws[-1].draw_date}" if changed else "no new draw")
    if out := os.environ.get("GITHUB_OUTPUT"):
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"changed={'true' if changed else 'false'}\n")
            if changed:
                f.write(f"draw_date={draws[-1].draw_date}\n")


if __name__ == "__main__":
    main()
