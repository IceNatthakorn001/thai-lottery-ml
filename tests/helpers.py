"""Shared test helpers (imported by tests; pytest puts tests/ on sys.path)."""
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from lotto.io import Draw

FIX = Path(__file__).parent / "fixtures"
DRAW_TEXT = (FIX / "glo_2026-10-16.json").read_text(encoding="utf-8")
NULL_TEXT = (FIX / "glo_null.json").read_text(encoding="utf-8")


def draw_text(day: str, first: str, last2: str) -> str:
    j = json.loads(DRAW_TEXT)
    r = j["response"]["result"]
    r["date"] = day
    r["data"]["first"]["number"][0]["value"] = first
    r["data"]["last2"]["number"][0]["value"] = last2
    return json.dumps(j, ensure_ascii=False)


def fake_post(responses):
    """responses: {"YYYY-MM-DD": (status, text)}; other days return the null response."""
    calls = []

    def post(url, body):
        key = f'{body["year"]}-{body["month"]}-{body["date"]}'
        calls.append(key)
        return responses.get(key, (200, NULL_TEXT))

    post.calls = calls
    return post


def no_sleep(seconds):
    return None


def synth(n_before, n_after, seed=0):
    """n_before draws dated from 1991-01-01 and n_after from 2010-01-01, one every 15 days."""
    rng = np.random.default_rng(seed)
    days = [date(1991, 1, 1) + timedelta(15 * i) for i in range(n_before)] + \
           [date(2010, 1, 1) + timedelta(15 * i) for i in range(n_after)]
    return [Draw(d.isoformat(), f"{rng.integers(0, 10**6):06d}", f"{rng.integers(0, 100):02d}") for d in days]
