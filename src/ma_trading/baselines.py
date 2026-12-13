"""Reference strategies that need no language model."""

from ma_trading.backtest import Action, Decision
from ma_trading.data.inputs import WeeklyInputs


def buy_and_hold(inputs: WeeklyInputs, portfolio_state: str) -> Decision:
    """Always BUY: the backtest buys in the first week and then changes nothing.

    The shares are not sold at the end; they are valued at the last close, as in
    every other variant.
    """
    return Decision(Action.BUY, "buy and hold")
