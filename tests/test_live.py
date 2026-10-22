import csv
import json

from lotto.io import Draw
from lotto.live import score_forecasts, write_forecast

D = [Draw("2026-10-01", "111111", "11"), Draw("2026-10-16", "011781", "48")]
CH = {"logistic": 5, "gbm": 5, "mlp": 5}


def test_write_forecast_never_overwrites(tmp_path):
    p = write_forecast(D, tmp_path, "2026-10-16T09:30:00Z", CH)
    first = p.read_text()
    assert write_forecast(D, tmp_path, "2026-10-17T00:00:00Z", CH) is None
    assert p.read_text() == first and p.name == "after-2026-10-16.json"


def test_top10_are_two_char_strings(tmp_path):
    data = json.loads(write_forecast(D, tmp_path, "t", CH).read_text())
    tops = data["models"]["uniform"]["top10"]
    assert tops[:3] == ["00", "01", "02"] and len(data["models"]) == 6
    assert data["models"]["hot"]["top10"][:2] == ["11", "48"]
    assert data["models"]["logistic"]["lags"] == 5 and data["models"]["hot"]["lags"] is None
    assert data["after"] == "2026-10-16" and data["made_at"] == "t"


def test_score_is_idempotent(tmp_path):
    write_forecast(D[:1], tmp_path, "2026-10-01T10:00:00+00:00", CH)  # after-2026-10-01
    scores = tmp_path / "scores.csv"
    assert score_forecasts(D, tmp_path, scores) == 6
    assert score_forecasts(D, tmp_path, scores) == 0
    rows = list(csv.DictReader(scores.open(encoding="utf-8")))
    assert len(rows) == 6
    assert {r["draw_date"] for r in rows} == {"2026-10-16"} and {r["actual"] for r in rows} == {"48"}
    assert {r["after"] for r in rows} == {"2026-10-01"}


def test_score_uses_first_draw_after_forecast(tmp_path):
    write_forecast(D[:1], tmp_path, "2026-10-01T10:00:00+00:00", CH)
    later = D + [Draw("2026-11-01", "222222", "22")]
    scores = tmp_path / "scores.csv"
    score_forecasts(later, tmp_path, scores)
    rows = list(csv.DictReader(scores.open(encoding="utf-8")))
    assert {r["draw_date"] for r in rows} == {"2026-10-16"}
    hot = next(r for r in rows if r["model"] == "hot")
    assert hot["top1_hit"] == "0" and hot["top10_hit"] in ("0", "1")


def test_unscored_until_next_draw(tmp_path):
    write_forecast(D, tmp_path, "t", CH)
    assert score_forecasts(D, tmp_path, tmp_path / "s.csv") == 0


def test_empty_scores_file_gets_header(tmp_path):
    write_forecast(D[:1], tmp_path, "2026-10-01T10:00:00+00:00", CH)
    scores = tmp_path / "scores.csv"
    scores.write_text("")
    assert score_forecasts(D, tmp_path, scores) == 6
    rows = list(csv.DictReader(scores.open(encoding="utf-8")))
    assert len(rows) == 6 and rows[0]["model"] == "uniform"


def test_scores_csv_uses_lf(tmp_path):
    write_forecast(D[:1], tmp_path, "2026-10-01T10:00:00+00:00", CH)
    score_forecasts(D, tmp_path, tmp_path / "s.csv")
    assert b"\r\n" not in (tmp_path / "s.csv").read_bytes()


def test_forecast_made_on_or_after_draw_day_is_not_scored(tmp_path):
    # job recovered late: forecast "after 10-01" written on 10-16 Bangkok time, the day of the draw it targets
    write_forecast(D[:1], tmp_path, "2026-10-15T17:00:00+00:00", CH)  # = 2026-10-16 00:00 Bangkok
    assert score_forecasts(D, tmp_path, tmp_path / "s.csv") == 0


def test_forecast_made_day_before_draw_is_scored(tmp_path):
    write_forecast(D[:1], tmp_path, "2026-10-15T16:59:59+00:00", CH)  # = 2026-10-15 23:59 Bangkok
    assert score_forecasts(D, tmp_path, tmp_path / "s.csv") == 6
