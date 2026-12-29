import json
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from unittest.mock import ANY

import pandas as pd
import pytest

from ma_trading.backtest import Action, Decision, Portfolio, run_backtest
from ma_trading.config import COMPANIES, MARKET_TIMEZONE
from ma_trading.records import results_path
from ma_trading.schemas import AgentMessage, ModelAnswer, ModelSettings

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


def open_of(data: Path, day: date, column: str = "Open") -> float:
    prices = pd.read_csv(data / "AAPL.csv")
    return float(prices.loc[prices["Date"] == day.isoformat(), column].iloc[0])


def run(decide, data: Path, path: Path):
    return run_backtest(decide, path, PAIRS, prices_dir=data, news_dir=data)


def buy_then_sell(inputs, state: str) -> Decision:
    return Decision(action=Action.BUY if inputs.decision_date == DAY else Action.SELL, justification="test")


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
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
        "model": None,
        "effort": None,
        "prompt_version": None,
        "input_hash": ANY,
    }
    assert len({row["input_hash"] for row in rows}) == len(rows)

    # The first week is valued at the close of its Friday.
    week = result.weekly_values[0]
    assert week.valuation_date == date(2026, 7, 10)
    assert week.total == pytest.approx(5 * first["shares"] * open_of(data, date(2026, 7, 10), "Close"))
    assert result.weekly_values[1].total == pytest.approx(5 * result.portfolios["AAPL"].cash)


def test_saves_what_the_model_call_cost(data: Path) -> None:
    path = data / "out.jsonl"

    def decide(inputs, state: str) -> ModelAnswer:
        return ModelAnswer(
            decision=Decision(action=Action.BUY, justification="from a fake model"),
            input_tokens=1500,
            output_tokens=300,
            seconds=2.5,
            settings=ModelSettings(model="fake-model", effort="low", prompt_version="abc123"),
        )

    result = run(decide, data, path)

    row = read(path)[0]
    assert (row["decision"], row["justification"], row["traded"]) == ("BUY", "from a fake model", True)
    assert (row["input_tokens"], row["output_tokens"], row["seconds"]) == (1500, 300, 2.5)
    assert (row["model"], row["effort"], row["prompt_version"]) == ("fake-model", "low", "abc123")
    assert len(row["input_hash"]) == 64
    assert result.portfolios["AAPL"].shares > 0


def test_saves_the_conversation_of_several_agents(data: Path) -> None:
    path = data / "out.jsonl"
    conversation = (
        AgentMessage("technical", 1, {"signal": "BUY"}, 100, 20, seconds=0.5),
        AgentMessage("manager", 1, {"action": "BUY"}, 300, 40, seconds=0.25),
    )

    def decide(inputs, state: str) -> ModelAnswer:
        return ModelAnswer(
            decision=Decision(action=Action.BUY, justification="test"),
            input_tokens=400,
            output_tokens=60,
            seconds=1.0,
            settings=SETTINGS,
            conversation=conversation,
        )

    run_backtest(decide, path, PAIRS, prices_dir=data, news_dir=data, settings=SETTINGS)

    assert read(path)[0]["conversation"] == [
        {
            "agent": "technical",
            "round": 1,
            "content": {"signal": "BUY"},
            "input_tokens": 100,
            "output_tokens": 20,
            "seconds": 0.5,
        },
        {
            "agent": "manager",
            "round": 1,
            "content": {"action": "BUY"},
            "input_tokens": 300,
            "output_tokens": 40,
            "seconds": 0.25,
        },
    ]
    # A replay of such a file works as for any other.
    run_backtest(never_answer, path, PAIRS, prices_dir=data, news_dir=data, settings=SETTINGS)


def test_decision_function_sees_only_the_state_before_the_open(data: Path) -> None:
    seen: list[tuple[str, date, str]] = []

    def decide(inputs, state: str) -> Decision:
        seen.append((inputs.ticker, inputs.decision_date, state))
        return Decision(action=Action.BUY, justification="test")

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


@pytest.mark.parametrize("tail", ['{"date": "2026-07-', '{"date": "2026-07-\n'])
def test_damaged_last_line_is_cut_off_the_file(data: Path, tail: str) -> None:
    path = data / "out.jsonl"
    run(buy_then_sell, data, path)
    content = path.read_text()
    path.write_text(content + tail)

    def never(inputs, state: str) -> Decision:
        raise AssertionError("no new decision expected")

    run(never, data, path)

    assert path.read_text() == content


def test_complete_last_line_without_a_newline_is_kept(data: Path) -> None:
    path = data / "out.jsonl"
    run(buy_then_sell, data, path)
    content = path.read_text()
    path.write_text(content.removesuffix("\n"))

    def never(inputs, state: str) -> Decision:
        raise AssertionError("no new decision expected")

    run(never, data, path)

    assert path.read_text() == content


def test_damaged_line_in_the_middle_is_an_error(data: Path) -> None:
    path = data / "out.jsonl"
    run(buy_then_sell, data, path)
    lines = path.read_text().splitlines(keepends=True)
    lines[3] = lines[3][:20] + "\n"
    path.write_text("".join(lines))
    damaged = path.read_bytes()

    with pytest.raises(ValueError, match="line 4 is damaged"):
        run(buy_then_sell, data, path)
    assert path.read_bytes() == damaged


SETTINGS = ModelSettings(model="fake-model", effort="low", prompt_version="abc123")


def model_answer(inputs, state: str) -> ModelAnswer:
    return ModelAnswer(
        decision=buy_then_sell(inputs, state),
        input_tokens=1500,
        output_tokens=300,
        seconds=2.5,
        settings=SETTINGS,
    )


def never_answer(inputs, state: str) -> ModelAnswer:
    raise AssertionError("no model call expected")


def run_model(decide, data: Path, path: Path, settings: ModelSettings = SETTINGS, pairs=PAIRS):
    return run_backtest(decide, path, pairs, prices_dir=data, news_dir=data, settings=settings)


def test_unchanged_model_run_is_replayed(data: Path) -> None:
    path = data / "out.jsonl"
    first = run_model(model_answer, data, path)

    assert run_model(never_answer, data, path) == first


@pytest.mark.parametrize("name", ["model", "effort", "prompt_version"])
def test_changed_model_settings_stop_the_resume(data: Path, name: str) -> None:
    path = data / "out.jsonl"
    run_model(model_answer, data, path, pairs=PAIRS[:1])
    saved = path.read_bytes()

    with pytest.raises(ValueError, match=name):
        run_model(never_answer, data, path, replace(SETTINGS, **{name: "other"}))
    assert path.read_bytes() == saved


def test_changed_settings_are_noticed_for_weeks_that_are_not_replayed(data: Path) -> None:
    path = data / "out.jsonl"
    run_model(model_answer, data, path, pairs=PAIRS[:1])

    with pytest.raises(ValueError, match="prompt_version"):
        run_model(never_answer, data, path, replace(SETTINGS, prompt_version="other"), pairs=PAIRS[1:])


def test_changed_news_stop_the_resume(data: Path) -> None:
    path = data / "out.jsonl"
    run_model(model_answer, data, path, pairs=PAIRS[:1])
    saved = path.read_bytes()
    published = datetime(2026, 7, 2, 12, tzinfo=MARKET_TIMEZONE)
    news = {"id": 1, "datetime": int(published.timestamp()), "headline": "Apple news", "summary": "", "source": "x"}
    (data / "AAPL.json").write_text(json.dumps([news]))

    with pytest.raises(ValueError, match="AAPL 2026-07-06 has a different input_hash"):
        run_model(never_answer, data, path)
    assert path.read_bytes() == saved


def test_rejects_saved_decisions_that_do_not_fit_the_data(data: Path) -> None:
    path = data / "out.jsonl"
    run(buy_then_sell, data, path)
    path.write_text(path.read_text().replace('"price": ', '"price": 1', 1))

    with pytest.raises(ValueError, match="price"):
        run(buy_then_sell, data, path)
