"""Command line: `python -m lotto.pipeline backfill|update`."""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from lotto.io import load_draws, save_draws
from lotto.myhora import fetch_myhora, merge_sources, parse_myhora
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


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lotto.pipeline")
    p.add_argument("command", choices=["backfill"])
    args = p.parse_args(argv)
    if args.command == "backfill":
        backfill(date.today())


if __name__ == "__main__":
    main()
