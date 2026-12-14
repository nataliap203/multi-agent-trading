"""Compare buy and hold with the single agent, from their results files. No model is called.

Usage: uv run python -m ma_trading.report [--run N]

Writes main_table.csv, companies.csv, weekly_values.csv and portfolio.png to
results/report/. The results files are only read.
"""

import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from statistics import mean

from matplotlib.dates import DateFormatter, date2num
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

from ma_trading.backtest import week_close
from ma_trading.config import COMPANIES, INITIAL_CAPITAL, PRICES_DIR, RESULTS_DIR
from ma_trading.data.decision_days import decision_pairs, load_sessions
from ma_trading.data.inputs import load_prices
from ma_trading.metrics import compute_metrics, cost_usd
from ma_trading.records import results_path

BUY_AND_HOLD = "Buy and hold"
SINGLE_AGENT = "Single agent"
COLORS = {BUY_AND_HOLD: "#2a78d6", SINGLE_AGENT: "#eb6834"}  # checked for colour-blind readers
NOT_APPLICABLE = "–"


@dataclass(frozen=True)
class Run:
    """What one results file says over the whole test period."""

    dates: list[date]  # the first decision day, then the valuation day of every week
    values: list[float]  # the initial capital, then the portfolio value after every week
    company_returns: dict[str, float]
    weeks_held: dict[str, float]  # fraction of weeks with shares after the decision
    transactions: int
    input_tokens: int
    output_tokens: int
    mean_seconds: float


def read_run(path: Path, prices_dir: Path = PRICES_DIR) -> Run:
    """Value a complete run week by week. A missing or changed decision is an error."""
    if not path.exists():
        raise SystemExit(f"No such file: {path}. Make the run first.")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    records = {(row["date"], row["ticker"]): row for row in rows}

    decisions = [decision for _, decision in decision_pairs(load_sessions(prices_dir))]
    expected = {(decision.isoformat(), ticker) for decision in decisions for ticker in COMPANIES}
    if len(rows) != len(records) or set(records) != expected:
        raise SystemExit(
            f"{path}: not one decision for every company and week of the test period "
            f"({len(rows)} lines, {len(expected)} expected)"
        )

    capital = INITIAL_CAPITAL / len(COMPANIES)
    by_ticker: dict[str, list[float]] = {}
    valuation_dates: list[date] = []
    for ticker in COMPANIES:
        prices = load_prices(ticker, prices_dir)
        by_ticker[ticker] = []
        valuation_dates = []
        for decision in decisions:
            record = records[decision.isoformat(), ticker]
            open_price = float(prices.loc[prices["Date"] == decision, "Open"].iloc[0])
            if not math.isclose(record["price"], open_price, rel_tol=1e-9):
                raise SystemExit(f"{path}: {ticker} {decision} was made on other prices than the current ones")
            day, close = week_close(prices, decision)
            valuation_dates.append(day)
            by_ticker[ticker].append(record["cash"] + record["shares"] * close)

    return Run(
        dates=[decisions[0], *valuation_dates],
        values=[INITIAL_CAPITAL, *(sum(week) for week in zip(*by_ticker.values(), strict=True))],
        company_returns={ticker: values[-1] / capital - 1 for ticker, values in by_ticker.items()},
        weeks_held={ticker: mean(row["shares"] > 0 for row in rows if row["ticker"] == ticker) for ticker in COMPANIES},
        transactions=sum(row["traded"] for row in rows),
        input_tokens=sum(row["input_tokens"] for row in rows),
        output_tokens=sum(row["output_tokens"] for row in rows),
        mean_seconds=mean(row["seconds"] for row in rows),
    )


def main_table(buy_and_hold: Run, agent: Run) -> list[list[str]]:
    def investment(run: Run) -> list[str]:
        metrics = compute_metrics(run.values)
        return [
            f"{metrics.total_return:+.2%}",
            "n/a" if metrics.sharpe is None else f"{metrics.sharpe:.2f}",
            f"{metrics.max_drawdown:.2%}",
            str(run.transactions),
        ]

    model_use = [
        f"{agent.input_tokens} / {agent.output_tokens}",
        f"{cost_usd(agent.input_tokens, agent.output_tokens):.4f}",
        f"{agent.mean_seconds:.2f}",
    ]
    names = [
        "Total return",
        "Sharpe ratio",
        "Max drawdown",
        "Transactions",
        "Tokens (input / output)",
        "Cost (USD)",
        "Mean decision time (s)",
    ]
    first = investment(buy_and_hold) + [NOT_APPLICABLE] * len(model_use)
    second = investment(agent) + model_use
    return [["Metric", BUY_AND_HOLD, SINGLE_AGENT], *map(list, zip(names, first, second, strict=True))]


def company_table(buy_and_hold: Run, agent: Run) -> list[list[str]]:
    header = [
        "Company",
        f"{BUY_AND_HOLD}: return",
        f"{SINGLE_AGENT}: return",
        f"{BUY_AND_HOLD}: weeks with shares",
        f"{SINGLE_AGENT}: weeks with shares",
    ]
    runs = (buy_and_hold, agent)
    rows = [
        [
            ticker,
            *(f"{run.company_returns[ticker]:+.2%}" for run in runs),
            *(f"{run.weeks_held[ticker]:.0%}" for run in runs),
        ]
        for ticker in COMPANIES
    ]
    total = [
        "All",
        *(f"{compute_metrics(run.values).total_return:+.2%}" for run in runs),
        *(f"{mean(run.weeks_held.values()):.0%}" for run in runs),
    ]
    return [header, *rows, total]


def weekly_table(buy_and_hold: Run, agent: Run) -> list[list[str]]:
    rows = [
        [day.isoformat(), f"{first:.2f}", f"{second:.2f}"]
        for day, first, second in zip(agent.dates, buy_and_hold.values, agent.values, strict=True)
    ]
    return [["Date", BUY_AND_HOLD, SINGLE_AGENT], *rows]


def write_csv(path: Path, table: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows(table)


def format_table(table: list[list[str]]) -> str:
    widths = [max(len(row[column]) for row in table) for column in range(len(table[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip() for row in table
    )


def plot_values(path: Path, buy_and_hold: Run, agent: Run) -> None:
    figure = Figure(figsize=(10, 5), dpi=200, layout="constrained")
    axes = figure.subplots()
    axes.axhline(INITIAL_CAPITAL, color="#8a8a86", linewidth=1, linestyle="--")

    higher = max(buy_and_hold.values[-1], agent.values[-1])
    for name, run in ((BUY_AND_HOLD, buy_and_hold), (SINGLE_AGENT, agent)):
        days = date2num(run.dates)
        axes.plot(days, run.values, label=name, color=COLORS[name], linewidth=2, marker="o", markersize=4)
        # The final values are labelled, one above and one below, so that they never overlap.
        axes.annotate(
            f"{run.values[-1]:,.0f}",
            (days[-1], run.values[-1]),
            textcoords="offset points",
            xytext=(6, 5 if run.values[-1] == higher else -11),
        )

    axes.set_title("Portfolio value at the end of every week", loc="left")
    axes.set_ylabel("USD")
    axes.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes.xaxis_date()
    axes.xaxis.set_major_formatter(DateFormatter("%d %b"))
    axes.grid(axis="y", color="#e6e6e3", linewidth=0.8)
    axes.spines[["top", "right"]].set_visible(False)
    axes.margins(x=0.05)
    axes.legend(frameon=False)
    figure.savefig(path)


def main(argv: list[str] | None = None, results_dir: Path = RESULTS_DIR, prices_dir: Path = PRICES_DIR) -> None:
    parser = argparse.ArgumentParser(description="Compare buy and hold with the single agent.")
    parser.add_argument("--run", type=int, default=1, help="number of the single agent run")
    args = parser.parse_args(argv)

    # Buy and hold has no randomness, so one run of it is enough.
    buy_and_hold = read_run(results_path("buy_and_hold", 1, results_dir), prices_dir)
    agent = read_run(results_path("single_agent", args.run, results_dir), prices_dir)

    directory = results_dir / "report"
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "main_table": main_table(buy_and_hold, agent),
        "companies": company_table(buy_and_hold, agent),
        "weekly_values": weekly_table(buy_and_hold, agent),
    }
    for name, table in tables.items():
        write_csv(directory / f"{name}.csv", table)
    plot_values(directory / "portfolio.png", buy_and_hold, agent)

    print(format_table(tables["main_table"]))
    print()
    print(format_table(tables["companies"]))
    print(f"\nSaved in {directory}")


if __name__ == "__main__":
    main()
