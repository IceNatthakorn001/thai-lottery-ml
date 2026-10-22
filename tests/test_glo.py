from datetime import date

import pytest
from helpers import DRAW_TEXT, fake_post

from lotto.glo import GloError, fetch_draw
from lotto.io import Draw


def test_fetch_draw_parses_result():
    draw, raw = fetch_draw(date(2026, 10, 16), fake_post({"2026-10-16": (200, DRAW_TEXT)}))
    assert draw == Draw("2026-10-16", "011781", "48")
    assert raw["date"] == "2026-10-16"


def test_fetch_draw_none_on_non_draw_day():
    assert fetch_draw(date(2026, 10, 15), fake_post({})) is None


def test_body_is_zero_padded():
    post = fake_post({})
    fetch_draw(date(2026, 1, 2), post)
    assert post.calls == ["2026-01-02"]


@pytest.mark.parametrize("resp", [(500, "x"), (200, "<html>"), (200, '{"status": false, "response": null}')])
def test_fetch_draw_raises_on_api_failure(resp):
    with pytest.raises(GloError):
        fetch_draw(date(2026, 10, 16), lambda u, b: resp)


def test_placeholder_values_raise_glo_error():
    import json
    j = json.loads(DRAW_TEXT)
    j["response"]["result"]["data"]["first"]["number"][0]["value"] = "xxxxxx"
    with pytest.raises(GloError, match="2026-10-16"):
        fetch_draw(date(2026, 10, 16), lambda u, b: (200, json.dumps(j)))


def _flaky(failures):
    """A poster that fails with each item of `failures` in turn (exception or status), then succeeds."""
    import requests
    seen = []

    def post(url, body):
        seen.append(body)
        if len(seen) <= len(failures):
            f = failures[len(seen) - 1]
            if f == "timeout":
                raise requests.Timeout("slow")
            return f, ""
        return 200, DRAW_TEXT
    post.seen = seen
    return post


def test_retries_timeouts_and_server_errors():
    from helpers import no_sleep
    from lotto.glo import with_retries
    post = _flaky(["timeout", 503, 429])
    draw, _ = fetch_draw(date(2026, 10, 16), with_retries(post, tries=4, sleep=no_sleep))
    assert draw == Draw("2026-10-16", "011781", "48") and len(post.seen) == 4


def test_gives_up_after_tries():
    from helpers import no_sleep
    from lotto.glo import with_retries
    post = _flaky(["timeout"] * 10)
    with pytest.raises(GloError):
        fetch_draw(date(2026, 10, 16), with_retries(post, tries=3, sleep=no_sleep))
    assert len(post.seen) == 3


def test_client_errors_are_not_retried():
    from helpers import no_sleep
    from lotto.glo import with_retries
    post = _flaky([404] * 10)
    with pytest.raises(GloError):
        fetch_draw(date(2026, 10, 16), with_retries(post, tries=3, sleep=no_sleep))
    assert len(post.seen) == 1
