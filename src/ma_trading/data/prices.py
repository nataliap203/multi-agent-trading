"""Download daily OHLCV prices from yfinance and save one CSV file per company.

Usage: uv run python -m ma_trading.data.prices
"""

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from ma_trading.config import COMPANIES, PRICES_DIR, PRICES_END, PRICES_START

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def fetch_prices(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Return prices for [start, end], adjusted for splits and dividends."""
    history = yf.Ticker(ticker).history(
        start=start.isoformat(),
        # yfinance excludes the end date, so ask for one day more.
        end=(end + timedelta(days=1)).isoformat(),
        interval="1d",
        auto_adjust=True,
    )
    if history.empty:
        raise RuntimeError(f"{ticker}: yfinance nie zwrócił żadnych notowań")

    prices = history[COLUMNS].copy()
    # The index is in the exchange time zone; the file only needs the session date.
    prices.index = pd.Index(prices.index.date, name="Date")

    if prices.isna().any().any():
        raise RuntimeError(f"{ticker}: w notowaniach są braki danych")
    return prices


def save_prices(prices: pd.DataFrame, ticker: str, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{ticker}.csv"
    prices.to_csv(path)
    return path


def main() -> None:
    for ticker in COMPANIES:
        prices = fetch_prices(ticker, PRICES_START, PRICES_END)
        path = save_prices(prices, ticker, PRICES_DIR)
        print(f"{ticker}: {len(prices)} sesji, {prices.index[0]} - {prices.index[-1]} -> {path}")


if __name__ == "__main__":
    main()
