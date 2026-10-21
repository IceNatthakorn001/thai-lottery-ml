"""Scan calendar days against the GLO API and keep draws.csv up to date."""
from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

from lotto.glo import Poster, fetch_draw, requests_poster
from lotto.io import Draw, load_draws, save_draws

GLO_START = date(2010, 1, 1)
SCANNED = "_scanned_until.txt"
SLEEP_SECONDS = 0.5
RESCAN_DAYS = 3


def scrape_range(start: date, end: date, raw_dir: Path, post: Poster = requests_poster,
                 sleep: Callable[[float], None] = time.sleep) -> list[Draw]:
    """Ask the API about every day in [start, end]. Draw dates are irregular, so no day is skipped."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    new: list[Draw] = []
    day = start
    while day <= end:
        got = fetch_draw(day, post)
        if got is not None:
            draw, raw = got
            (raw_dir / f"{draw.draw_date}.json").write_text(
                json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
            new.append(draw)
        (raw_dir / SCANNED).write_text(day.isoformat() + "\n", encoding="utf-8")
        sleep(SLEEP_SECONDS)
        day += timedelta(days=1)
    return new


def _scanned_until(raw_dir: Path) -> date | None:
    f = raw_dir / SCANNED
    return date.fromisoformat(f.read_text(encoding="utf-8").strip()) if f.exists() else None


def scrape_new(draws_csv: Path, raw_dir: Path, today: date, post: Poster = requests_poster,
               sleep: Callable[[float], None] = time.sleep) -> list[Draw]:
    draws = load_draws(draws_csv)
    marks = [date.fromisoformat(draws[-1].draw_date)] if draws else []
    if (s := _scanned_until(raw_dir)) is not None:
        marks.append(s)
    if marks:
        # Always re-check the last few days: results may not have been out yet on the last run
        start = min(max(marks) + timedelta(days=1), today - timedelta(days=RESCAN_DAYS - 1))
    else:
        start = GLO_START
    known = {d.draw_date for d in draws}
    found = scrape_range(start, today, raw_dir, post, sleep)  # raises before the CSV is touched
    new = [d for d in found if d.draw_date not in known]
    if new:
        save_draws(draws_csv, draws + new)
    return new


def rebuild_from_raw(raw_dir: Path) -> list[Draw]:
    """Read every saved GLO result file (YYYY-MM-DD.json) back into Draws."""
    draws = []
    for f in sorted(raw_dir.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9].json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        data = r["data"]
        draws.append(Draw(r["date"], data["first"]["number"][0]["value"], data["last2"]["number"][0]["value"]))
    return draws
