from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path

import pytest

from ma_trading.config import COMPANIES, TEST_END, TEST_START
from ma_trading.data.decision_days import decision_pairs, load_sessions

HOLIDAYS = {date(2026, 9, 7), date(2026, 11, 26)}  # Labor Day (Monday), Thanksgiving (Thursday)


def weekdays(start: date, end: date) -> list[date]:
    days = (start + timedelta(days=n) for n in range((end - start).days + 1))
    return [day for day in days if day.weekday() < 5 and day not in HOLIDAYS]


def test_returns_23_pairs_covering_the_test_period() -> None:
    pairs = decision_pairs(weekdays(date(2026, 6, 1), TEST_END))

    assert len(pairs) == 23
    assert pairs[0] == (date(2026, 6, 29), TEST_START)
    assert pairs[-1] == (date(2026, 11, 30), date(2026, 12, 7))
    # Each pair starts where the one before it ended.
    assert all(earlier[1] == later[0] for earlier, later in pairwise(pairs))


def test_holiday_on_monday_moves_the_decision_to_tuesday() -> None:
    pairs = decision_pairs(weekdays(date(2026, 6, 1), TEST_END))

    assert (date(2026, 8, 31), date(2026, 9, 8)) in pairs
    assert (date(2026, 9, 8), date(2026, 9, 14)) in pairs


def test_week_belongs_to_one_decision_across_new_year() -> None:
    sessions = [date(2025, 12, 22), date(2025, 12, 29), date(2026, 1, 2), date(2026, 1, 5)]

    pairs = decision_pairs(sessions, date(2025, 12, 29), date(2026, 1, 9))

    assert pairs == [(date(2025, 12, 22), date(2025, 12, 29)), (date(2025, 12, 29), date(2026, 1, 5))]


def test_rejects_data_without_a_previous_week() -> None:
    with pytest.raises(ValueError):
        decision_pairs(weekdays(TEST_START, TEST_END))


def write_prices(directory: Path, ticker: str, days: list[str]) -> None:
    rows = "".join(f"{day},1.0\n" for day in days)
    (directory / f"{ticker}.csv").write_text(f"Date,Close\n{rows}")


def test_load_sessions_reads_dates(tmp_path: Path) -> None:
    for ticker in COMPANIES:
        write_prices(tmp_path, ticker, ["2026-07-02", "2026-07-06"])

    assert load_sessions(tmp_path) == [date(2026, 7, 2), date(2026, 7, 6)]


def test_load_sessions_rejects_different_calendars(tmp_path: Path) -> None:
    for ticker in COMPANIES:
        write_prices(tmp_path, ticker, ["2026-07-02", "2026-07-06"])
    write_prices(tmp_path, "JNJ", ["2026-07-02"])

    with pytest.raises(ValueError, match="JNJ"):
        load_sessions(tmp_path)
