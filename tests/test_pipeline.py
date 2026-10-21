import json
from datetime import date, timedelta

from helpers import NULL_TEXT, draw_text, no_sleep, synth

import lotto.backtest as backtest_mod
from lotto.io import Draw, load_draws, save_draws
from lotto.pipeline import update


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
            if p.is_file() and p.name != "_scanned_until.txt"}


def test_update_noop_writes_nothing(tmp_path):
    save_draws(tmp_path / "data/draws.csv", [Draw("2026-10-16", "011781", "48")])
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "site/data").mkdir(parents=True)
    (tmp_path / "site/data/draws.json").write_text('{"updated": "2026-10-16"}')
    (tmp_path / "data/predictions").mkdir(parents=True)
    (tmp_path / "data/predictions/after-2026-10-16.json").write_text("{}")
    before = snapshot(tmp_path)
    assert update(date(2026, 10, 20), post=lambda u, b: (200, NULL_TEXT), sleep=no_sleep, root=tmp_path) is False
    assert snapshot(tmp_path) == before


def test_update_new_draw_writes_all_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(backtest_mod, "ML_REFIT_EVERY", 40)  # speed only
    draws = synth(200, 130)
    save_draws(tmp_path / "data/draws.csv", draws)
    next_day = date.fromisoformat(draws[-1].draw_date) + timedelta(days=1)
    key = next_day.isoformat()
    fake = lambda u, b: (200, draw_text(key, "123456", "07")) \
        if f'{b["year"]}-{b["month"]}-{b["date"]}' == key else (200, NULL_TEXT)
    assert update(next_day, post=fake, sleep=no_sleep, root=tmp_path) is True
    for f in ["draws.json", "randomness.json", "backtest.json", "live.json"]:
        assert (tmp_path / "site/data" / f).exists()
    assert list((tmp_path / "data/predictions").glob("after-*.json"))
    assert json.loads((tmp_path / "data/selection.json").read_text())["chosen"]
    assert load_draws(tmp_path / "data/draws.csv")[-1] == Draw(key, "123456", "07")
    # second run for the same day: nothing new, nothing rewritten
    before = snapshot(tmp_path)
    assert update(next_day, post=fake, sleep=no_sleep, root=tmp_path) is False
    assert snapshot(tmp_path) == before


def test_update_reuses_saved_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(backtest_mod, "ML_REFIT_EVERY", 40)
    draws = synth(200, 130)
    save_draws(tmp_path / "data/draws.csv", draws)
    (tmp_path / "data/selection.json").write_text(json.dumps(
        {"split_date": "2010-01-01", "chosen": {"logistic": 20, "gbm": 10, "mlp": 5}, "scores": []}))
    import lotto.pipeline as pipeline_mod
    monkeypatch.setattr(pipeline_mod, "select_lags", lambda d: (_ for _ in ()).throw(AssertionError("re-selected")))
    update(date.fromisoformat(draws[-1].draw_date), post=lambda u, b: (200, NULL_TEXT), sleep=no_sleep, root=tmp_path)
    fc = json.loads(next((tmp_path / "data/predictions").glob("after-*.json")).read_text())
    assert fc["models"]["logistic"]["lags"] == 20


def test_update_recovers_draw_left_in_raw_after_failed_run(tmp_path, monkeypatch):
    # an earlier run saved a raw draw, then the API failed before the CSV was written
    monkeypatch.setattr(backtest_mod, "ML_REFIT_EVERY", 40)
    draws = synth(200, 130)
    save_draws(tmp_path / "data/draws.csv", draws)
    last = date.fromisoformat(draws[-1].draw_date)
    lost = (last + timedelta(days=1)).isoformat()
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    (raw / f"{lost}.json").write_text(json.dumps(json.loads(draw_text(lost, "654321", "21"))["response"]["result"]))
    (raw / "_scanned_until.txt").write_text((last + timedelta(days=4)).isoformat() + "\n")
    (tmp_path / "site/data").mkdir(parents=True)
    (tmp_path / "site/data/draws.json").write_text("{}")
    assert update(last + timedelta(days=5), post=lambda u, b: (200, NULL_TEXT), sleep=no_sleep, root=tmp_path) is True
    assert load_draws(tmp_path / "data/draws.csv")[-1] == Draw(lost, "654321", "21")


def test_update_heals_missing_forecast_and_stale_site(tmp_path, monkeypatch):
    # a previous local run crashed after saving the draw but before forecasting/exporting
    monkeypatch.setattr(backtest_mod, "ML_REFIT_EVERY", 40)
    draws = synth(200, 130)
    save_draws(tmp_path / "data/draws.csv", draws)
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "site/data").mkdir(parents=True)
    (tmp_path / "site/data/draws.json").write_text('{"updated": "1999-01-01"}')
    last = date.fromisoformat(draws[-1].draw_date)
    assert update(last, post=lambda u, b: (200, NULL_TEXT), sleep=no_sleep, root=tmp_path) is True
    assert (tmp_path / f"data/predictions/after-{draws[-1].draw_date}.json").exists()
    assert json.loads((tmp_path / "site/data/draws.json").read_text())["updated"] == draws[-1].draw_date


def test_update_without_draws_explains(tmp_path):
    import pytest
    with pytest.raises(SystemExit, match="backfill"):
        update(date(2026, 10, 20), post=lambda u, b: (200, NULL_TEXT), sleep=no_sleep, root=tmp_path)
