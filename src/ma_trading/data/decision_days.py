"""Derive the weekly decision days from the sessions present in the price files."""

from collections.abc import Iterable
from datetime import date
from itertools import pairwise
from pathlib import Path

import pandas as pd

from ma_trading.config import COMPANIES, PRICES_DIR, TEST_END, TEST_START


def load_sessions(directory: Path = PRICES_DIR) -> list[date]:
    """Return the session dates from the price files, which must agree for all companies."""
    calendars: dict[str, list[date]] = {}
    for ticker in COMPANIES:
        prices = pd.read_csv(directory / f"{ticker}.csv", usecols=["Date"], parse_dates=["Date"])
        calendars[ticker] = prices["Date"].dt.date.tolist()
    first, *others = calendars
    for ticker in others:
        if calendars[ticker] != calendars[first]:
            raise ValueError(f"{ticker} and {first} have different session dates")
    return calendars[first]


def decision_pairs(
    sessions: Iterable[date],
    start: date = TEST_START,
    end: date = TEST_END,
) -> list[tuple[date, date]]:
    """Return (previous decision day, decision day) for every decision in [start, end].

    A decision day is the first session of an ISO week, so holidays need no
    special handling. The previous day of the first pair lies before `start`.
    """
    first_sessions: dict[tuple[int, int], date] = {}
    for session in sorted(sessions):
        year, week, _ = session.isocalendar()
        first_sessions.setdefault((year, week), session)

    pairs = [(previous, current) for previous, current in pairwise(first_sessions.values()) if start <= current <= end]

    if not any(day < start for day in first_sessions.values()):
        raise ValueError(f"no session before {start}, so the first decision has no previous one")
    return pairs
