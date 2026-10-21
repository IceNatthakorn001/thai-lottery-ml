import pytest

from lotto.io import Draw, last2_ints, load_draws, save_draws


def test_roundtrip_keeps_leading_zeros(tmp_path):
    p = tmp_path / "draws.csv"
    save_draws(p, [Draw("2026-10-16", "011781", "07")])
    assert load_draws(p) == [Draw("2026-10-16", "011781", "07")]


def test_save_sorts_and_dedupes(tmp_path):
    p = tmp_path / "d.csv"
    a, b = Draw("2020-07-01", "347258", "83"), Draw("2010-06-16", "500104", "73")
    save_draws(p, [a, b, a])
    assert load_draws(p) == [b, a]


def test_missing_file_is_empty(tmp_path):
    assert load_draws(tmp_path / "nope.csv") == []


def test_seven_digit_first_prize_allowed():
    assert Draw("1994-12-30", "6284069", "90").first_prize == "6284069"


@pytest.mark.parametrize("args", [("2026-10-16", "11781", "07"), ("2026-10-16", "01178100", "07"),
                                  ("2026-10-16", "011781", "7"), ("16/10/2026", "011781", "07"),
                                  ("2026-10-16", "01178a", "07")])
def test_draw_rejects_bad_values(args):
    with pytest.raises(ValueError):
        Draw(*args)


def test_last2_ints():
    assert last2_ints([Draw("2026-10-16", "011781", "07")]) == [7]


def test_draws_csv_uses_lf(tmp_path):
    p = tmp_path / "d.csv"
    save_draws(p, [Draw("2026-10-16", "011781", "07")])
    assert b"\r\n" not in p.read_bytes()
