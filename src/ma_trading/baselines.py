"""Reference strategies: buy and hold and a single agent.

Usage (buy and hold only, it calls no model): uv run python -m ma_trading.baselines
"""

from pathlib import Path

from langchain_anthropic import ChatAnthropic

from ma_trading.backtest import Action, Decision, DecisionFunction, run_backtest
from ma_trading.config import RESULTS_DIR
from ma_trading.data.inputs import WeeklyInputs
from ma_trading.llm import ask_decision
from ma_trading.metrics import format_metrics, value_series
from ma_trading.prompts import system_prompt, user_message
from ma_trading.records import results_path
from ma_trading.schemas import ModelAnswer


def buy_and_hold(inputs: WeeklyInputs, portfolio_state: str) -> Decision:
    """Always BUY: the backtest buys in the first week and then changes nothing.

    The shares are not sold at the end; they are valued at the last close, as in
    every other variant.
    """
    return Decision(action=Action.BUY, justification="buy and hold")


def single_agent(llm: ChatAnthropic) -> DecisionFunction:
    """Return a decision function that makes one model call per decision."""
    system = system_prompt("single_agent")

    def decide(inputs: WeeklyInputs, portfolio_state: str) -> ModelAnswer:
        return ask_decision(llm, system, user_message(inputs, portfolio_state))

    return decide


def main(results_dir: Path = RESULTS_DIR) -> None:
    """Run buy and hold once and print its metrics."""
    path = results_path("buy_and_hold", 1, results_dir)
    values = value_series(run_backtest(buy_and_hold, path))

    print(f"Buy and hold, {len(values) - 1} weeks")
    print(format_metrics(values))
    print(f"Decisions: {path}")


if __name__ == "__main__":
    main()
