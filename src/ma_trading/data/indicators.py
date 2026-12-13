"""Technical indicators computed from daily closing prices."""

import pandas as pd


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index with Wilder's smoothing of gains and losses."""
    change = close.diff()
    average_gain = change.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    average_loss = (-change).clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    # Without losses the ratio is infinite, which correctly gives 100.
    return 100 - 100 / (1 + average_gain / average_loss)


def add_indicators(prices: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the prices with indicator columns, all based on Close.

    Every value uses only the closes up to and including its own row. The first
    19 rows of sma20 and 49 rows of sma50 are empty. The exponential averages
    have values from the start, but are reliable only after some warm-up.
    """
    close = prices["Close"]
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26

    return prices.assign(
        sma20=close.rolling(20).mean(),
        sma50=close.rolling(50).mean(),
        macd=macd,
        macd_signal=macd.ewm(span=9, adjust=False).mean(),
        rsi14=rsi(close),
    )
