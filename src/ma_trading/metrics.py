"""Investment metrics of one run, computed from weekly portfolio values, and the cost of its model calls."""

import math
from dataclasses import dataclass
from itertools import pairwise
from statistics import mean, stdev

from ma_trading.backtest import BacktestResult
from ma_trading.config import INITIAL_CAPITAL, INPUT_PRICE_PER_MTOK, OUTPUT_PRICE_PER_MTOK

WEEKS_PER_YEAR = 52


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * INPUT_PRICE_PER_MTOK + output_tokens * OUTPUT_PRICE_PER_MTOK) / 1_000_000


@dataclass(frozen=True)
class Metrics:
    total_return: float  # fraction, e.g. 0.05 for +5%
    sharpe: float | None  # None when the weekly returns do not vary, e.g. nothing was ever bought
    max_drawdown: float  # fraction, zero or negative


def value_series(result: BacktestResult) -> list[float]:
    """Return the initial capital followed by the value after every week."""
    return [INITIAL_CAPITAL, *(week.total for week in result.weekly_values)]


def total_return(values: list[float]) -> float:
    return values[-1] / values[0] - 1


def sharpe_ratio(values: list[float]) -> float | None:
    """Annualised Sharpe ratio of the weekly returns, with a risk-free rate of 0."""
    returns = [current / previous - 1 for previous, current in pairwise(values)]
    if len(returns) < 2:
        return None
    deviation = stdev(returns)  # sample standard deviation, ddof=1
    # Rounding can leave a tiny non-zero deviation for equal returns.
    if math.isclose(deviation, 0.0, abs_tol=1e-12):
        return None
    return mean(returns) / deviation * math.sqrt(WEEKS_PER_YEAR)


def max_drawdown(values: list[float]) -> float:
    """Return the deepest fall below the highest value reached so far."""
    peak = values[0]
    worst = 0.0
    for value in values:
        peak = max(peak, value)
        worst = min(worst, value / peak - 1)
    return worst


def compute_metrics(values: list[float]) -> Metrics:
    return Metrics(total_return(values), sharpe_ratio(values), max_drawdown(values))


def format_metrics(values: list[float]) -> str:
    """Return the final value and the metrics of a value series, one per line."""
    metrics = compute_metrics(values)
    sharpe = "n/a" if metrics.sharpe is None else f"{metrics.sharpe:.2f}"
    return "\n".join(
        [
            f"Final value: {values[-1]:.2f} USD",
            f"Total return: {metrics.total_return:+.2%}",
            f"Sharpe ratio: {sharpe}",
            f"Max drawdown: {metrics.max_drawdown:.2%}",
        ]
    )
