"""Checks against numbers calculated by hand.

Resuming an interrupted run is covered by test_resumes_after_an_interruption
in test_backtest.py.
"""

from datetime import date
from pathlib import Path

import pytest

from ma_trading.backtest import Action, Decision, Portfolio, run_backtest
from ma_trading.config import INITIAL_CAPITAL
from ma_trading.metrics import compute_metrics, value_series

PAIRS = [(date(2026, 6, 29), date(2026, 7, 6)), (date(2026, 7, 6), date(2026, 7, 13))]


def test_buy_value_and_sell() -> None:
    portfolio = Portfolio(cash=20_000)

    portfolio.execute(Action.BUY, 200.0, date(2026, 7, 6))
    assert portfolio.shares == pytest.approx(99.9001, abs=0.00005)
    assert portfolio.value(210.0) == pytest.approx(20_979.02, abs=0.005)

    portfolio.execute(Action.SELL, 220.0, date(2026, 7, 13))
    assert portfolio.cash == pytest.approx(21_956.04, abs=0.005)


def test_metrics_of_a_short_series() -> None:
    metrics = compute_metrics([100.0, 110.0, 99.0, 108.9])

    assert metrics.total_return == pytest.approx(0.089)
    assert metrics.max_drawdown == pytest.approx(-0.10)
    assert metrics.sharpe == pytest.approx(2.08, abs=0.005)


def test_always_hold_ends_with_exactly_the_initial_capital(data: Path) -> None:
    def hold(inputs, portfolio_state: str) -> Decision:
        return Decision(action=Action.HOLD, justification="test")

    result = run_backtest(hold, data / "out.jsonl", PAIRS, prices_dir=data, news_dir=data)

    assert value_series(result) == [INITIAL_CAPITAL] * (len(PAIRS) + 1)


def test_sell_without_shares_changes_nothing() -> None:
    portfolio = Portfolio(cash=20_000)

    assert not portfolio.execute(Action.SELL, 220.0, date(2026, 7, 6))
    assert portfolio == Portfolio(cash=20_000)
