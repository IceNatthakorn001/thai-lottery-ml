from datetime import date

import pytest
from helpers import draw_text, fake_post, no_sleep

from lotto.glo import GloError
from lotto.io import Draw, load_draws, save_draws
from lotto.scrape import scrape_new, scrape_range


def test_scrape_range_finds_irregular_dates(tmp_path):
    # draws on Jan 17 and Dec 30 only — no 1st/16th assumption
    texts = {"2007-01-17": (200, draw_text("2007-01-17", "123456", "56")),
             "2007-12-30": (200, draw_text("2007-12-30", "654321", "21"))}
    new = scrape_range(date(2007, 1, 1), date(2007, 12, 31), tmp_path, fake_post(texts), sleep=no_sleep)
    assert [d.draw_date for d in new] == ["2007-01-17", "2007-12-30"]
    assert (tmp_path / "2007-01-17.json").exists()
    assert (tmp_path / "_scanned_until.txt").read_text().strip() == "2007-12-31"


def test_scrape_new_resumes_and_noop_when_nothing_new(tmp_path):
    csv, raw = tmp_path / "draws.csv", tmp_path / "raw"
    raw.mkdir()
    save_draws(csv, [Draw("2026-10-16", "011781", "48")])
    post = fake_post({})
    assert scrape_new(csv, raw, date(2026, 10, 20), post, sleep=no_sleep) == []
    assert post.calls == ["2026-10-17", "2026-10-18", "2026-10-19", "2026-10-20"]
    assert load_draws(csv) == [Draw("2026-10-16", "011781", "48")]


def test_scrape_new_skips_days_already_scanned(tmp_path):
    csv, raw = tmp_path / "draws.csv", tmp_path / "raw"
    raw.mkdir()
    save_draws(csv, [Draw("2026-10-16", "011781", "48")])
    (raw / "_scanned_until.txt").write_text("2026-10-19\n")
    post = fake_post({})
    scrape_new(csv, raw, date(2026, 10, 30), post, sleep=no_sleep)
    assert post.calls[0] == "2026-10-20"  # far from today: resumes after the marker


def test_scrape_new_appends_new_draw(tmp_path):
    csv, raw = tmp_path / "draws.csv", tmp_path / "raw"
    raw.mkdir()
    save_draws(csv, [Draw("2026-10-16", "011781", "48")])
    post = fake_post({"2026-11-01": (200, draw_text("2026-11-01", "000001", "01"))})
    new = scrape_new(csv, raw, date(2026, 11, 1), post, sleep=no_sleep)
    assert new == [Draw("2026-11-01", "000001", "01")]
    assert load_draws(csv)[-1] == Draw("2026-11-01", "000001", "01")


def test_scrape_new_writes_nothing_when_api_fails(tmp_path):
    csv, raw = tmp_path / "draws.csv", tmp_path / "raw"
    raw.mkdir()
    save_draws(csv, [Draw("2026-10-16", "011781", "48")])
    with pytest.raises(GloError):
        scrape_new(csv, raw, date(2026, 10, 18), lambda u, b: (503, ""), sleep=no_sleep)
    assert load_draws(csv) == [Draw("2026-10-16", "011781", "48")]


def test_rebuild_from_raw_reads_all_draw_files(tmp_path):
    import json
    from lotto.scrape import rebuild_from_raw
    for day, first, last2 in [("2026-10-16", "011781", "48"), ("2010-06-16", "500104", "73")]:
        raw = json.loads(draw_text(day, first, last2))["response"]["result"]
        (tmp_path / f"{day}.json").write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "_scanned_until.txt").write_text("2026-10-20\n")
    assert rebuild_from_raw(tmp_path) == [Draw("2010-06-16", "500104", "73"), Draw("2026-10-16", "011781", "48")]


def test_draw_day_rescanned_when_results_were_late(tmp_path):
    csv, raw = tmp_path / "draws.csv", tmp_path / "raw"
    raw.mkdir()
    save_draws(csv, [Draw("2026-10-16", "011781", "48")])
    scrape_new(csv, raw, date(2026, 11, 1), fake_post({}), sleep=no_sleep)  # results not out yet
    late = fake_post({"2026-11-01": (200, draw_text("2026-11-01", "000001", "01"))})
    assert scrape_new(csv, raw, date(2026, 11, 1), late, sleep=no_sleep) == [Draw("2026-11-01", "000001", "01")]
    assert scrape_new(csv, raw, date(2026, 11, 2), late, sleep=no_sleep) == []  # not reported twice
