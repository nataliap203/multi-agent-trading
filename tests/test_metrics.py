from datetime import date
from statistics import mean, stdev

import pytest

from ma_trading.backtest import BacktestResult, WeeklyValue
from ma_trading.metrics import compute_metrics, max_drawdown, sharpe_ratio, total_return, value_series


def test_series_starts_with_the_initial_capital() -> None:
    weeks = [WeeklyValue(date(2026, 7, 6), date(2026, 7, 10), {"AAPL": 60_000.0, "JPM": 50_000.0})] * 23

    values = value_series(BacktestResult(portfolios={}, weekly_values=weeks))

    assert len(values) == 24
    assert values[:2] == [100_000.0, 110_000.0]


def test_total_return() -> None:
    assert total_return([100.0, 50.0, 120.0]) == pytest.approx(0.2)


def test_sharpe_is_annualised_and_uses_the_sample_deviation() -> None:
    # Weekly returns: +10%, -5%, +2%
    values = [100.0, 110.0, 104.5, 106.59]
    returns = [0.10, -0.05, 0.02]

    assert sharpe_ratio(values) == pytest.approx(mean(returns) / stdev(returns) * 52**0.5)


@pytest.mark.parametrize("values", [[100.0] * 24, [100.0 * 1.01**n for n in range(24)], [100.0, 101.0]])
def test_sharpe_is_missing_without_variation(values: list[float]) -> None:
    assert sharpe_ratio(values) is None


def test_max_drawdown_is_measured_from_the_running_peak() -> None:
    # The deepest fall is 130 -> 91 (-30%); the later, higher peak does not change it.
    assert max_drawdown([100.0, 130.0, 91.0, 150.0, 135.0]) == pytest.approx(-0.3)


def test_max_drawdown_counts_a_fall_below_the_initial_capital() -> None:
    assert max_drawdown([100.0, 80.0, 90.0]) == pytest.approx(-0.2)
    assert max_drawdown([100.0, 110.0, 120.0]) == 0.0


def test_compute_metrics_of_a_variant_that_never_buys() -> None:
    metrics = compute_metrics([100_000.0] * 24)

    assert (metrics.total_return, metrics.sharpe, metrics.max_drawdown) == (0.0, None, 0.0)
