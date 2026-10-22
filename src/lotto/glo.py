"""Client for the GLO (Government Lottery Office) results API."""
from __future__ import annotations

import json
import time
from datetime import date
from typing import Callable

import requests

from lotto.io import Draw

GLO_URL = "https://www.glo.or.th/api/checking/getLotteryResult"

Poster = Callable[[str, dict], "tuple[int, str]"]


class GloError(Exception):
    """The API answered with an error or something we cannot read."""


def _plain_post(url: str, body: dict) -> tuple[int, str]:
    r = requests.post(url, json=body, timeout=30)
    return r.status_code, r.text


def with_retries(post: Poster, tries: int = 4, sleep: Callable[[float], None] = time.sleep,
                 backoff: float = 5.0) -> Poster:
    """Retry timeouts, connection errors, 5xx and 429 so one blip doesn't fail the daily job."""
    def retrying(url: str, body: dict) -> tuple[int, str]:
        for attempt in range(1, tries + 1):
            last = attempt == tries
            try:
                status, text = post(url, body)
            except requests.RequestException:
                if last:
                    raise
            else:
                if not (status == 429 or status >= 500) or last:
                    return status, text
            sleep(backoff * attempt)
        raise AssertionError("unreachable")
    return retrying


requests_poster: Poster = with_retries(_plain_post)


def fetch_draw(day: date, post: Poster = requests_poster) -> tuple[Draw, dict] | None:
    body = {"date": f"{day.day:02d}", "month": f"{day.month:02d}", "year": f"{day.year:04d}"}
    try:
        status, text = post(GLO_URL, body)
    except requests.RequestException as e:
        raise GloError(f"{day}: request failed: {e}") from e
    if status != 200:
        raise GloError(f"{day}: HTTP {status}")
    try:
        j = json.loads(text)
    except json.JSONDecodeError as e:
        raise GloError(f"{day}: response is not JSON") from e
    if not j.get("status"):
        raise GloError(f"{day}: API status false: {j.get('statusMessage')}")
    response = j.get("response")
    if response is None:
        return None
    try:
        result = response["result"]
        data = result["data"]
        draw = Draw(result["date"], data["first"]["number"][0]["value"], data["last2"]["number"][0]["value"])
    except (KeyError, IndexError, TypeError) as e:
        raise GloError(f"{day}: unexpected response shape") from e
    except ValueError as e:  # e.g. placeholder digits while the draw is still being broadcast
        raise GloError(f"{day}: incomplete result: {e}") from e
    return draw, result
