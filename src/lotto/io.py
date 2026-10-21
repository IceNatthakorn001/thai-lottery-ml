"""Reading and writing the clean draws table. All numbers stay strings."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path("data")
DRAWS_CSV = DATA_DIR / "draws.csv"
FIELDS = ["draw_date", "first_prize", "last2"]

_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_FIRST = re.compile(r"\d{6,7}")  # 7 digits = pre-1995 format
_LAST2 = re.compile(r"\d{2}")


@dataclass(frozen=True)
class Draw:
    draw_date: str
    first_prize: str
    last2: str

    def __post_init__(self) -> None:
        if not _DATE.fullmatch(self.draw_date):
            raise ValueError(f"bad draw_date: {self.draw_date!r}")
        if not _FIRST.fullmatch(self.first_prize):
            raise ValueError(f"bad first_prize: {self.first_prize!r}")
        if not _LAST2.fullmatch(self.last2):
            raise ValueError(f"bad last2: {self.last2!r}")


def load_draws(path: Path) -> list[Draw]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        draws = [Draw(r["draw_date"], r["first_prize"], r["last2"]) for r in csv.DictReader(f)]
    return sorted(draws, key=lambda d: d.draw_date)


def save_draws(path: Path, draws: list[Draw]) -> None:
    unique = {d.draw_date: d for d in draws}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        for d in sorted(unique.values(), key=lambda d: d.draw_date):
            w.writerow([d.draw_date, d.first_prize, d.last2])


def last2_ints(draws: list[Draw]) -> list[int]:
    return [int(d.last2) for d in draws]
