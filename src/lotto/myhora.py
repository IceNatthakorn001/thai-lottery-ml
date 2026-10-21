"""One-time import of 1991+ history from myhora.com (never called by CI)."""
from __future__ import annotations

import html as htmllib
import re
import time
from typing import Callable

import requests

from lotto.io import Draw

MYHORA_URL = "https://myhora.com/lottery/stats.aspx?mx=09&vx=35"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36"
THAI_MONTHS = {
    "มกราคม": 1, "กุมภาพันธ์": 2, "มีนาคม": 3, "เมษายน": 4, "พฤษภาคม": 5, "มิถุนายน": 6,
    "กรกฎาคม": 7, "สิงหาคม": 8, "กันยายน": 9, "ตุลาคม": 10, "พฤศจิกายน": 11, "ธันวาคม": 12,
}
# day, month name, short month, BE year, 2-digit year, first prize, last 2 of first, last 3 of first, last-2 prize
ROW = re.compile(r"(\d{1,2}) (\S+) \S+ (25\d\d) \d\d (\d{6,7}) \d\d \d{3} (\d\d) ")


class MyhoraError(Exception):
    """Blocked by Cloudflare, or the page has no result rows."""


def requests_get(url: str) -> tuple[int, str]:
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
    r.encoding = "utf-8"
    return r.status_code, r.text


def parse_myhora(page: str) -> list[Draw]:
    if "Just a moment" in page:
        raise MyhoraError("Cloudflare challenge page")
    text = htmllib.unescape(re.sub(r"<[^>]+>", " ", page))
    text = re.sub(r"\s+", " ", text) + " "
    draws = []
    for day, month, be_year, first, last2 in ROW.findall(text):
        if month not in THAI_MONTHS:
            continue
        draws.append(Draw(f"{int(be_year) - 543:04d}-{THAI_MONTHS[month]:02d}-{int(day):02d}", first, last2))
    if not draws:
        raise MyhoraError("no result rows found")
    return sorted(draws, key=lambda d: d.draw_date)


def fetch_myhora(get: Callable[[str], tuple[int, str]] = requests_get, tries: int = 5,
                 sleep: Callable[[float], None] = time.sleep) -> str:
    last = ""
    for _ in range(tries):
        try:
            status, page = get(MYHORA_URL)
        except requests.RequestException as e:
            last = str(e)
        else:
            if status == 200 and "Just a moment" not in page:
                return page
            last = f"HTTP {status}" if status != 200 else "Cloudflare challenge"
        sleep(3)
    raise MyhoraError(f"gave up after {tries} tries: {last}")


def merge_sources(glo: list[Draw], myhora: list[Draw]) -> list[Draw]:
    """Old history from myhora, everything from the first GLO draw on from GLO. Overlap must match."""
    by_date = {d.draw_date: d for d in myhora}
    for g in sorted(glo, key=lambda d: d.draw_date):
        m = by_date.get(g.draw_date)
        if m is not None and m != g:
            raise ValueError(f"sources disagree on {g.draw_date}: GLO {g} vs myhora {m}")
    if not glo:
        return sorted(myhora, key=lambda d: d.draw_date)
    first_glo = min(d.draw_date for d in glo)
    old = [d for d in myhora if d.draw_date < first_glo]
    return sorted(old + list(glo), key=lambda d: d.draw_date)
