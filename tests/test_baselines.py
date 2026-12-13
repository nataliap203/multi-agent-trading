from datetime import date
from pathlib import Path

import pytest

from ma_trading.backtest import Action, run_backtest
from ma_trading.baselines import buy_and_hold
from ma_trading.config import COMPANIES, NEWS_DIR, PRICES_DIR, TEST_END, TEST_START
from ma_trading.data.inputs import load_prices
from ma_trading.metrics import value_series

PAIRS = [(date(2026, 6, 29), date(2026, 7, 6)), (date(2026, 7, 6), date(2026, 7, 13))]


def test_buys_once_and_keeps_the_shares_to_the_end(data: Path) -> None:
    result = run_backtest(buy_and_hold, data / "out.jsonl", PAIRS, prices_dir=data, news_dir=data)

    for portfolio in result.portfolios.values():
        assert [(trade.action, trade.day) for trade in portfolio.history] == [(Action.BUY, date(2026, 7, 6))]
        assert portfolio.cash == 0
        assert portfolio.shares > 0


HAS_DATA = all(
    (PRICES_DIR / f"{ticker}.csv").exists() and (NEWS_DIR / f"{ticker}.json").exists() for ticker in COMPANIES
)


@pytest.mark.skipif(not HAS_DATA, reason="run `make prices` and `make news` first")
def test_matches_a_direct_calculation_on_the_downloaded_data(tmp_path: Path) -> None:
    """Buy at the first open of the test period, value at its last close."""
    expected = 0.0
    for ticker in COMPANIES:
        prices = load_prices(ticker)
        period = prices[(prices["Date"] >= TEST_START) & (prices["Date"] <= TEST_END)]
        expected += 20_000 / (period["Open"].iloc[0] * 1.001) * period["Close"].iloc[-1]

    result = run_backtest(buy_and_hold, tmp_path / "out.jsonl")

    assert value_series(result)[-1] == pytest.approx(expected)
