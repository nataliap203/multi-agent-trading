from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from ma_trading.data.prices import fetch_prices, save_prices


def fake_history() -> pd.DataFrame:
    index = pd.DatetimeIndex(["2026-12-10", "2026-12-11"], tz="America/New_York", name="Date")
    columns = ["Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits"]
    return pd.DataFrame([[1.0, 2.0, 0.5, 1.5, 100, 0.0, 0.0]] * 2, index=index, columns=columns)


@patch("ma_trading.data.prices.yf.Ticker")
def test_fetch_prices_includes_end_date_and_adjusts(ticker_mock) -> None:
    ticker_mock.return_value.history.return_value = fake_history()

    prices = fetch_prices("AAPL", date(2025, 1, 1), date(2026, 12, 11))

    ticker_mock.return_value.history.assert_called_once_with(
        start="2025-01-01", end="2026-12-12", interval="1d", auto_adjust=True
    )
    assert list(prices.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert prices.index[-1] == date(2026, 12, 11)


@patch("ma_trading.data.prices.yf.Ticker")
def test_fetch_prices_rejects_empty_response(ticker_mock) -> None:
    ticker_mock.return_value.history.return_value = pd.DataFrame()

    with pytest.raises(RuntimeError):
        fetch_prices("AAPL", date(2025, 1, 1), date(2026, 12, 11))


def test_save_prices_writes_csv_per_ticker(tmp_path: Path) -> None:
    prices = fake_history()[["Open", "High", "Low", "Close", "Volume"]]

    path = save_prices(prices, "AAPL", tmp_path / "prices")

    assert path.name == "AAPL.csv"
    assert path.read_text().startswith("Date,Open,High,Low,Close,Volume\n")
