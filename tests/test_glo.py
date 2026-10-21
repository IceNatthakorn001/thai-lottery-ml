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
