"""Portfolio bookkeeping and the weekly backtest loop.

The decision function is a parameter, so the single agent and both
orchestration strategies run on exactly the same backtest. Every decision is
appended to a JSONL file at once; running again with the same file replays the
saved decisions and asks only for the missing ones.
"""

import hashlib
import json
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from ma_trading.config import (
    COMPANIES,
    INITIAL_CAPITAL,
    NEWS_DIR,
    PRICES_DIR,
    RESULTS_DIR,
    TEST_END,
    TRANSACTION_COST,
)
from ma_trading.data.decision_days import decision_pairs, load_sessions
from ma_trading.data.inputs import WeeklyInputs, build_inputs, load_prices
from ma_trading.prompts import user_message
from ma_trading.schemas import Action, Decision, ModelAnswer

# Receives the weekly inputs and the description of the portfolio state. Variants
# that call a language model return a ModelAnswer, the others just a Decision.
DecisionFunction = Callable[[WeeklyInputs, str], Decision | ModelAnswer]


@dataclass(frozen=True)
class Trade:
    day: date
    action: Action
    price: float
    shares: float
    cost: float  # transaction cost in USD


@dataclass
class Portfolio:
    """Cash and shares of one company; companies never share money."""

    cash: float
    shares: float = 0.0
    purchase_price: float | None = None
    purchase_date: date | None = None
    history: list[Trade] = field(default_factory=list)

    def execute(self, action: Action, price: float, day: date) -> bool:
        """Carry out a decision and report whether a transaction took place.

        BUY spends all cash and SELL sells all shares; fractions are allowed.
        BUY with a position, SELL without one and HOLD change nothing.
        """
        if action == Action.BUY and self.shares == 0:
            shares = self.cash / (price * (1 + TRANSACTION_COST))
            self.shares, self.cash = shares, 0.0
            self.purchase_price, self.purchase_date = price, day
        elif action == Action.SELL and self.shares > 0:
            shares = self.shares
            self.cash += shares * price * (1 - TRANSACTION_COST)
            self.shares = 0.0
            self.purchase_price, self.purchase_date = None, None
        else:
            return False

        self.history.append(Trade(day, action, price, shares, shares * price * TRANSACTION_COST))
        return True

    def value(self, price: float) -> float:
        return self.cash + self.shares * price

    def describe(self, last_close: float) -> str:
        """Render the state for the portfolio manager.

        `last_close` is the last close before the decision: the opening price of
        the decision day is not known yet.
        """
        lines = [f"Cash: {self.cash:.2f} USD", f"Shares held: {self.shares:.4f}"]
        if self.purchase_price is None:
            lines.append("No open position.")
        else:
            paid = self.shares * self.purchase_price * (1 + TRANSACTION_COST)
            profit = self.shares * last_close - paid
            lines.append(f"Bought on {self.purchase_date} at {self.purchase_price:.2f} USD per share")
            lines.append(
                f"Unrealized profit/loss at the last close ({last_close:.2f} USD): "
                f"{profit:+.2f} USD ({profit / paid:+.2%})"
            )

        lines.append("Transaction history:" if self.history else "Transaction history: none")
        lines += [
            f"{t.day} {t.action} {t.shares:.4f} shares at {t.price:.2f} USD, cost {t.cost:.2f} USD"
            for t in self.history
        ]
        return "\n".join(lines)


@dataclass(frozen=True)
class WeeklyValue:
    """Value of all portfolios at the last close of a decision week."""

    decision_date: date
    valuation_date: date
    by_ticker: dict[str, float]

    @property
    def total(self) -> float:
        return sum(self.by_ticker.values())


@dataclass(frozen=True)
class BacktestResult:
    portfolios: dict[str, Portfolio]
    weekly_values: list[WeeklyValue]


def results_path(variant: str, run: int, directory: Path = RESULTS_DIR) -> Path:
    return directory / f"{variant}_run{run}.jsonl"


def load_records(path: Path) -> dict[tuple[str, str], dict]:
    """Read saved decisions, keyed by (date, ticker).

    Only the last line may be damaged, by an interruption while it was being
    written. It is cut off the file, so that decision is made again. A damaged
    line anywhere else is an error.
    """
    if not path.exists():
        return {}

    content = path.read_bytes()
    lines = content.splitlines(keepends=True)
    if lines:
        last = lines[-1]
        try:
            json.loads(last)
        except ValueError:
            # Truncating in place cannot lose the lines before the damaged one.
            os.truncate(path, len(content) - len(last))
            lines.pop()
        else:
            if not last.endswith(b"\n"):
                # Only the newline is missing; add it, so the next record does not stick to this one.
                with path.open("ab") as file:
                    file.write(b"\n")

    records: dict[tuple[str, str], dict] = {}
    for number, line in enumerate(lines, start=1):
        try:
            record = json.loads(line)
        except ValueError as error:
            raise ValueError(f"{path}: line {number} is damaged") from error
        key = record["date"], record["ticker"]
        if key in records:
            raise ValueError(f"{path}: two decisions for {key}")
        records[key] = record
    return records


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def input_hash(inputs: WeeklyInputs, portfolio_state: str) -> str:
    """Fingerprint of the user message that describes one decision."""
    return hashlib.sha256(user_message(inputs, portfolio_state).encode("utf-8")).hexdigest()


def usage_fields(answer: Decision | ModelAnswer) -> dict:
    """What a record says about the model call; empty values for a variant without a model."""
    if isinstance(answer, ModelAnswer):
        return {
            "input_tokens": answer.input_tokens,
            "output_tokens": answer.output_tokens,
            "seconds": answer.seconds,
            "model": answer.model,
            "effort": answer.effort,
            "prompt_version": answer.prompt_version,
        }
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
        "model": None,
        "effort": None,
        "prompt_version": None,
    }


def check_replay(path: Path, record: dict, price: float, portfolio: Portfolio) -> None:
    """Make sure a saved decision still leads to the saved state."""
    expected = {"price": price, "shares": portfolio.shares, "cash": portfolio.cash}
    for name, value in expected.items():
        if not math.isclose(record[name], value, rel_tol=1e-9):
            raise ValueError(
                f"{path}: {record['ticker']} {record['date']} has {name} {record[name]}, "
                f"but {value} follows from the current data and rules"
            )


def week_close(prices: pd.DataFrame, decision: date) -> tuple[date, float]:
    """Return date and close of the last session in the week of the decision."""
    week = decision.isocalendar()[:2]
    sessions = prices[(prices["Date"] >= decision) & (prices["Date"] <= TEST_END)]
    last = sessions[[day.isocalendar()[:2] == week for day in sessions["Date"]]].iloc[-1]
    return last["Date"], float(last["Close"])


def run_backtest(
    decide: DecisionFunction,
    path: Path,
    pairs: list[tuple[date, date]] | None = None,
    prices_dir: Path = PRICES_DIR,
    news_dir: Path = NEWS_DIR,
    tickers: Sequence[str] = tuple(COMPANIES),
) -> BacktestResult:
    """Run all weeks and companies, saving every new decision to `path`.

    Every company starts with the same share of the capital, also when only
    some of them are run.
    """
    if pairs is None:
        pairs = decision_pairs(load_sessions(prices_dir))
    prices = {ticker: load_prices(ticker, prices_dir) for ticker in tickers}
    portfolios = {ticker: Portfolio(cash=INITIAL_CAPITAL / len(COMPANIES)) for ticker in tickers}
    records = load_records(path)
    weekly_values: list[WeeklyValue] = []

    for previous, decision in pairs:
        closes: dict[str, tuple[date, float]] = {}
        for ticker, portfolio in portfolios.items():
            history = prices[ticker]
            open_price = float(history.loc[history["Date"] == decision, "Open"].iloc[0])
            record = records.get((decision.isoformat(), ticker))

            if record is None:
                inputs = build_inputs(ticker, previous, decision, prices_dir, news_dir)
                state = portfolio.describe(inputs.technical.last_close)
                answer = decide(inputs, state)
                chosen = answer.decision if isinstance(answer, ModelAnswer) else answer
                traded = portfolio.execute(chosen.action, open_price, decision)
                append_record(
                    path,
                    {
                        "date": decision.isoformat(),
                        "ticker": ticker,
                        "decision": chosen.action,
                        "traded": traded,
                        "price": open_price,
                        "shares": portfolio.shares,
                        "cash": portfolio.cash,
                        "justification": chosen.justification,
                        **usage_fields(answer),
                        "input_hash": input_hash(inputs, state),
                    },
                )
            else:
                portfolio.execute(Action(record["decision"]), open_price, decision)
                check_replay(path, record, open_price, portfolio)

            closes[ticker] = week_close(history, decision)

        values = {ticker: portfolios[ticker].value(close) for ticker, (_, close) in closes.items()}
        valuation_date = max(day for day, _ in closes.values())
        weekly_values.append(WeeklyValue(decision, valuation_date, values))

    return BacktestResult(portfolios, weekly_values)
