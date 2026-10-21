import pytest
from helpers import FIX

from lotto.io import Draw
from lotto.myhora import MyhoraError, fetch_myhora, merge_sources, parse_myhora

SAMPLE = (FIX / "myhora_sample.html").read_text(encoding="utf-8")
CLOUDFLARE = (FIX / "cloudflare.html").read_text(encoding="utf-8")


def test_parse_myhora_rows():
    draws = parse_myhora(SAMPLE)
    assert Draw("2026-10-16", "011781", "48") in draws
    assert Draw("1995-01-16", "922388", "40") in draws
    assert Draw("1994-12-30", "6284069", "90") in draws
    assert len(draws) == 3


def test_parse_myhora_rejects_cloudflare():
    with pytest.raises(MyhoraError):
        parse_myhora(CLOUDFLARE)


def test_parse_myhora_rejects_page_without_rows():
    with pytest.raises(MyhoraError):
        parse_myhora("<html><body>nothing</body></html>")


def test_fetch_myhora_retries_then_succeeds():
    pages = iter([(200, CLOUDFLARE), (503, ""), (200, SAMPLE)])
    assert fetch_myhora(lambda url: next(pages), sleep=lambda s: None) == SAMPLE


def test_fetch_myhora_gives_up():
    with pytest.raises(MyhoraError):
        fetch_myhora(lambda url: (200, CLOUDFLARE), tries=3, sleep=lambda s: None)


def test_merge_prefers_glo_and_keeps_old_history():
    old, both = Draw("1995-01-16", "922388", "40"), Draw("2010-06-16", "500104", "73")
    assert merge_sources([both], [old, both]) == [old, both]


def test_merge_fails_on_mismatch():
    with pytest.raises(ValueError, match="2010-06-16"):
        merge_sources([Draw("2010-06-16", "500104", "73")], [Draw("2010-06-16", "500104", "74")])
