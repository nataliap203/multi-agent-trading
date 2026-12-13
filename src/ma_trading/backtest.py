"""Portfolio bookkeeping and the weekly backtest loop.

The decision function is a parameter, so the single agent and both
orchestration strategies run on exactly the same backtest. Every decision is
saved at once; running again with the same file replays the saved decisions and
asks only for the missing ones. The file itself is handled in records.py.
"""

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
    TEST_END,
    TRANSACTION_COST,
)
from ma_trading.data.decision_days import decision_pairs, load_sessions
from ma_trading.data.inputs import WeeklyInputs, build_inputs, load_prices
from ma_trading.records import (
    append_record,
    check_input,
    check_replay,
    check_settings,
    input_hash,
    load_records,
    usage_fields,
)
from ma_trading.schemas import Action, Decision, ModelAnswer, ModelSettings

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
    settings: ModelSettings | None = None,
) -> BacktestResult:
    """Run all weeks and companies, saving every new decision to `path`.

    Every company starts with the same share of the capital, also when only
    some of them are run. Variants that call a model pass their `settings`; a
    resume then fails if the model set-up or the input of a saved decision has
    changed, so that one file never mixes two set-ups.
    """
    if pairs is None:
        pairs = decision_pairs(load_sessions(prices_dir))
    prices = {ticker: load_prices(ticker, prices_dir) for ticker in tickers}
    portfolios = {ticker: Portfolio(cash=INITIAL_CAPITAL / len(COMPANIES)) for ticker in tickers}
    records = load_records(path)
    if settings is not None:
        # All of them before the first call, also those outside the requested dates and companies:
        # new decisions would be appended next to them.
        for record in records.values():
            check_settings(path, record, settings)
    weekly_values: list[WeeklyValue] = []

    for previous, decision in pairs:
        closes: dict[str, tuple[date, float]] = {}
        for ticker, portfolio in portfolios.items():
            history = prices[ticker]
            open_price = float(history.loc[history["Date"] == decision, "Open"].iloc[0])
            record = records.get((decision.isoformat(), ticker))
            # Built before the trade: the message describes the portfolio as it is now.
            inputs = build_inputs(ticker, previous, decision, prices_dir, news_dir)
            state = portfolio.describe(inputs.technical.last_close)

            if record is None:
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
                if settings is not None:
                    check_input(path, record, inputs, state)
                portfolio.execute(Action(record["decision"]), open_price, decision)
                check_replay(path, record, open_price, portfolio.shares, portfolio.cash)

            closes[ticker] = week_close(history, decision)

        values = {ticker: portfolios[ticker].value(close) for ticker, (_, close) in closes.items()}
        valuation_date = max(day for day, _ in closes.values())
        weekly_values.append(WeeklyValue(decision, valuation_date, values))

    return BacktestResult(portfolios, weekly_values)
