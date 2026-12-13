import pandas as pd
import pytest

from ma_trading.data.indicators import add_indicators, rsi


def prices(closes: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"Close": closes})


RISING = prices([float(n) for n in range(1, 61)])


def test_adds_columns_without_changing_the_input() -> None:
    data = prices([1.0, 2.0, 3.0])

    result = add_indicators(data)

    assert list(result.columns) == ["Close", "sma20", "sma50", "macd", "macd_signal", "rsi14"]
    assert list(data.columns) == ["Close"]


def test_moving_averages_need_a_full_window() -> None:
    result = add_indicators(RISING)

    assert result["sma20"].isna().sum() == 19
    assert result["sma50"].isna().sum() == 49
    assert result["sma20"].iloc[19] == pytest.approx(10.5)  # mean of 1..20
    assert result["sma50"].iloc[-1] == pytest.approx(35.5)  # mean of 11..60


def test_macd_matches_hand_computed_values() -> None:
    result = add_indicators(prices([100.0, 110.0]))

    ema12 = 100 + 2 / 13 * 10
    ema26 = 100 + 2 / 27 * 10
    assert result["macd"].tolist() == pytest.approx([0.0, ema12 - ema26])
    assert result["macd_signal"].tolist() == pytest.approx([0.0, 2 / 10 * (ema12 - ema26)])


def test_rsi_uses_wilder_smoothing() -> None:
    # Changes: +2, -1. Averages: gain 2 -> 2 * 13/14, loss 0 -> 1/14.
    result = rsi(pd.Series([10.0, 12.0, 11.0]))

    assert result.iloc[2] == pytest.approx(100 - 100 / (1 + (2 * 13 / 14) / (1 / 14)))


@pytest.mark.parametrize(("closes", "expected"), [([1.0, 2.0, 3.0], 100.0), ([3.0, 2.0, 1.0], 0.0)])
def test_rsi_limits(closes: list[float], expected: float) -> None:
    assert rsi(pd.Series(closes)).iloc[-1] == expected


def test_later_prices_do_not_change_earlier_values() -> None:
    closes = [100.0 + (n * 7) % 13 for n in range(80)]

    full = add_indicators(prices(closes))
    shortened = add_indicators(prices(closes[:60]))

    pd.testing.assert_frame_equal(full.iloc[:60], shortened)
