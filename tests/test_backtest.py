import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from ma_trading.backtest import Action, Decision, Portfolio, results_path, run_backtest
from ma_trading.config import COMPANIES

DAY = date(2026, 7, 6)
PAIRS = [(date(2026, 6, 29), DAY), (DAY, date(2026, 7, 13))]


def test_buy_spends_all_cash_including_the_cost() -> None:
    portfolio = Portfolio(cash=20_000)

    assert portfolio.execute(Action.BUY, 200.0, DAY)

    assert portfolio.cash == 0
    assert portfolio.shares == pytest.approx(20_000 / (200 * 1.001))
    assert (portfolio.purchase_price, portfolio.purchase_date) == (200.0, DAY)
    (trade,) = portfolio.history
    assert trade.shares * trade.price + trade.cost == pytest.approx(20_000)


def test_sell_sells_everything_minus_the_cost() -> None:
    portfolio = Portfolio(cash=0, shares=10, purchase_price=100.0, purchase_date=DAY)

    assert portfolio.execute(Action.SELL, 150.0, DAY)

    assert portfolio.cash == pytest.approx(10 * 150 * 0.999)
    assert (portfolio.shares, portfolio.purchase_price, portfolio.purchase_date) == (0, None, None)
    assert portfolio.history[0].cost == pytest.approx(1.5)


@pytest.mark.parametrize(("shares", "action"), [(0, Action.SELL), (0, Action.HOLD), (5, Action.BUY), (5, Action.HOLD)])
def test_decisions_that_change_nothing(shares: float, action: Action) -> None:
    portfolio = Portfolio(cash=100, shares=shares)

    assert not portfolio.execute(action, 10.0, DAY)
    assert (portfolio.cash, portfolio.shares, portfolio.history) == (100, shares, [])


def test_describe_values_the_position_at_the_last_close() -> None:
    portfolio = Portfolio(cash=1001)
    assert "No open position." in portfolio.describe(100.0)
    assert "Transaction history: none" in portfolio.describe(100.0)

    portfolio.execute(Action.BUY, 100.0, DAY)
    text = portfolio.describe(110.0)

    assert "Shares held: 10.0000" in text
    assert "Bought on 2026-07-06 at 100.00 USD" in text
    assert "(110.00 USD): +99.00 USD (+9.89%)" in text
    assert "2026-07-06 BUY 10.0000 shares at 100.00 USD, cost 1.00 USD" in text
    assert portfolio.value(110.0) == pytest.approx(1100)


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """Weekday prices for all companies; open = day number, close = open + 0.5."""
    days = [date(2026, 3, 2) + timedelta(days=n) for n in range(140)]
    days = [day for day in days if day.weekday() < 5]
    opens = [100.0 + n for n in range(len(days))]
    prices = pd.DataFrame(
        {
            "Date": days,
            "Open": opens,
            "High": [o + 1 for o in opens],
            "Low": [o - 1 for o in opens],
            "Close": [o + 0.5 for o in opens],
            "Volume": 100,
        }
    )
    for ticker in COMPANIES:
        prices.to_csv(tmp_path / f"{ticker}.csv", index=False)
        (tmp_path / f"{ticker}.json").write_text("[]")
    return tmp_path


def open_of(data: Path, day: date, column: str = "Open") -> float:
    prices = pd.read_csv(data / "AAPL.csv")
    return float(prices.loc[prices["Date"] == day.isoformat(), column].iloc[0])


def run(decide, data: Path, path: Path):
    return run_backtest(decide, path, PAIRS, prices_dir=data, news_dir=data)


def buy_then_sell(inputs, state: str) -> Decision:
    return Decision(Action.BUY if inputs.decision_date == DAY else Action.SELL, "test")


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_loop_goes_week_by_week_and_saves_every_decision(data: Path) -> None:
    path = results_path("test", 1, data / "results")

    result = run(buy_then_sell, data, path)

    rows = read(path)
    assert path.name == "test_run1.jsonl"
    assert [(r["date"], r["ticker"]) for r in rows] == [
        (day.isoformat(), ticker) for _, day in PAIRS for ticker in COMPANIES
    ]
    first = rows[0]
    assert first == {
        "date": "2026-07-06",
        "ticker": "AAPL",
        "decision": "BUY",
        "traded": True,
        "price": open_of(data, DAY),
        "shares": pytest.approx(20_000 / (open_of(data, DAY) * 1.001)),
        "cash": 0.0,
        "justification": "test",
    }

    # The first week is valued at the close of its Friday.
    week = result.weekly_values[0]
    assert week.valuation_date == date(2026, 7, 10)
    assert week.total == pytest.approx(5 * first["shares"] * open_of(data, date(2026, 7, 10), "Close"))
    assert result.weekly_values[1].total == pytest.approx(5 * result.portfolios["AAPL"].cash)


def test_decision_function_sees_only_the_state_before_the_open(data: Path) -> None:
    seen: list[tuple[str, date, str]] = []

    def decide(inputs, state: str) -> Decision:
        seen.append((inputs.ticker, inputs.decision_date, state))
        return Decision(Action.BUY, "test")

    run(decide, data, data / "out.jsonl")

    second_week = seen[len(COMPANIES)][2]
    last_close = open_of(data, date(2026, 7, 10), "Close")
    assert f"at the last close ({last_close:.2f} USD)" in second_week
    assert "No open position." in seen[0][2]


def test_resumes_after_an_interruption(data: Path) -> None:
    complete = run(buy_then_sell, data, data / "complete.jsonl")
    path = data / "resumed.jsonl"
    calls: list[tuple[str, date]] = []

    def failing(inputs, state: str) -> Decision:
        if len(calls) == 7:
            raise KeyboardInterrupt
        calls.append((inputs.ticker, inputs.decision_date))
        return buy_then_sell(inputs, state)

    with pytest.raises(KeyboardInterrupt):
        run(failing, data, path)
    path.write_text(path.read_text() + '{"date": "2026-07-')  # a half-written line

    calls.clear()
    resumed = run(failing, data, path)

    assert len(calls) == 3  # 10 decisions, 7 of them were saved
    assert read(path) == read(data / "complete.jsonl")
    assert resumed == complete


def test_finished_run_is_replayed_without_new_decisions(data: Path) -> None:
    path = data / "out.jsonl"
    first = run(buy_then_sell, data, path)

    def never(inputs, state: str) -> Decision:
        raise AssertionError("no new decision expected")

    assert run(never, data, path) == first


def test_rejects_saved_decisions_that_do_not_fit_the_data(data: Path) -> None:
    path = data / "out.jsonl"
    run(buy_then_sell, data, path)
    path.write_text(path.read_text().replace('"price": ', '"price": 1', 1))

    with pytest.raises(ValueError, match="price"):
        run(buy_then_sell, data, path)
