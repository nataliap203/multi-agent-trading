"""Compare the variants from their results files. No model is called.

Usage: uv run python -m ma_trading.report

Reads every complete run in results/ (results/trial/ is left out) and writes
main_table.csv, companies.csv, cost.csv, agents.csv, agreement.csv,
process.csv, weekly_values.csv and portfolio.png to results/report/. The results files are
only read.
"""

import argparse
import csv
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from itertools import combinations, product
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

BUY_AND_HOLD = "buy_and_hold"
LABELS = {
    BUY_AND_HOLD: "Buy and hold",
    "single_agent": "Single agent",
    "parallel": "Parallel",
    "group_chat": "Group chat",
}
# Checked for colour-blind readers; a variant keeps its colour whichever variants are present.
COLORS = {BUY_AND_HOLD: "#2a78d6", "single_agent": "#eb6834", "parallel": "#1baf7a", "group_chat": "#4a3aa7"}
EXPECTED_RUNS = 3  # of every variant that calls a model
NOT_APPLICABLE = "–"
ANALYSTS = ("technical_analyst", "news_analyst")
TEAM = (*ANALYSTS, "critic")  # a conversation with all of them can be measured

Key = tuple[str, str]  # decision date and ticker
Table = list[list[str]]


@dataclass(frozen=True)
class AgentUse:
    """What one agent used over a whole run."""

    answers: int
    input_tokens: int
    output_tokens: int
    seconds: float | None  # None if the results file does not say


@dataclass(frozen=True)
class Discussion:
    """The conversation behind one decision, with the position before and after it."""

    held_before: bool  # whether the company had shares
    held_after: bool
    statements: list[dict]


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
    decisions: dict[Key, str]
    input_hashes: dict[Key, str]
    settings: tuple[str | None, str | None, str | None]  # model, effort, prompt version
    agents: dict[str, AgentUse]  # empty for a variant without a model
    discussions: list[Discussion]  # only with a team


def agent_use(rows: list[dict]) -> dict[str, AgentUse]:
    """Sum the usage of every agent; a record without a conversation is one answer of its variant."""
    statements: dict[str, list[dict]] = {}
    for row in rows:
        if row["model"] is None:
            continue
        for statement in row.get("conversation", [{**row, "agent": "single_agent"}]):
            statements.setdefault(statement["agent"], []).append(statement)

    uses = {}
    for agent, answers in statements.items():
        seconds = [answer["seconds"] for answer in answers if answer.get("seconds") is not None]
        uses[agent] = AgentUse(
            answers=len(answers),
            input_tokens=sum(answer["input_tokens"] for answer in answers),
            output_tokens=sum(answer["output_tokens"] for answer in answers),
            seconds=sum(seconds) if len(seconds) == len(answers) else None,
        )
    return uses


def team_discussions(records: dict[Key, dict]) -> list[Discussion]:
    """Return the conversations of a team, each with the position it started from."""
    held = dict.fromkeys(COMPANIES, False)  # every company starts with cash only
    discussions = []
    for _, ticker in sorted(records):  # by date, so `held` is the position of the week before
        record = records[_, ticker]
        statements = record.get("conversation", [])
        holds = record["shares"] > 0
        if set(TEAM) <= {statement["agent"] for statement in statements}:
            discussions.append(Discussion(held[ticker], holds, statements))
        held[ticker] = holds
    return discussions


def read_run(path: Path, prices_dir: Path = PRICES_DIR) -> Run:
    """Value a complete run week by week. A missing or changed decision is an error."""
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
        decisions={key: row["decision"] for key, row in records.items()},
        input_hashes={key: row["input_hash"] for key, row in records.items()},
        settings=(rows[0]["model"], rows[0]["effort"], rows[0]["prompt_version"]),
        agents=agent_use(rows),
        discussions=team_discussions(records),
    )


def read_runs(results_dir: Path = RESULTS_DIR, prices_dir: Path = PRICES_DIR) -> dict[str, list[Run]]:
    """Read every run of every variant, in the order of LABELS and of the run numbers."""
    runs: dict[str, list[Run]] = {}
    for variant in LABELS:
        if variant == BUY_AND_HOLD:
            # Buy and hold has no randomness, so one run of it is enough.
            paths = [path for path in [results_path(variant, 1, results_dir)] if path.exists()]
        else:
            pattern = re.compile(rf"{variant}_run(\d+)\.jsonl")
            numbers = sorted(int(m[1]) for path in results_dir.glob("*.jsonl") if (m := pattern.fullmatch(path.name)))
            paths = [results_path(variant, number, results_dir) for number in numbers]
        if paths:
            runs[variant] = [read_run(path, prices_dir) for path in paths]
    if not runs:
        raise SystemExit(f"No results in {results_dir}. Make the runs first.")
    check_comparable(runs)
    return runs


def check_comparable(runs: dict[str, list[Run]]) -> None:
    """Make sure that only the randomness of the model differs where the report assumes it."""
    for variant, variant_runs in runs.items():
        if len({run.settings for run in variant_runs}) > 1:
            raise SystemExit(f"The runs of {variant} differ in model, effort or prompt version.")

    # In the first week every portfolio is empty, so every variant must have got the same message.
    every_run = [run for variant_runs in runs.values() for run in variant_runs]
    for key in first_week(every_run[0]):
        if len({run.input_hashes[key] for run in every_run}) > 1:
            raise SystemExit(f"The runs got different data for {key[1]} {key[0]}; they cannot be compared.")


def first_week(run: Run) -> list[Key]:
    day = run.dates[0].isoformat()
    return [(day, ticker) for ticker in COMPANIES]


def spread(values: Sequence[float | None], form: Callable[[float], str]) -> str:
    """Render the mean of several runs, followed by their minimum and maximum."""
    present = [value for value in values if value is not None]
    if not present or len(present) < len(values):
        return "n/a"
    if len(present) == 1:
        return form(present[0])
    return f"{form(mean(present))} [{form(min(present))}, {form(max(present))}]"


def percent(value: float) -> str:
    return f"{value:+.2%}"


def main_table(runs: dict[str, list[Run]]) -> Table:
    """Investment results: the mean of the runs, with minimum and maximum."""
    metrics = {name: [compute_metrics(run.values) for run in variant] for name, variant in runs.items()}
    return [
        ["Metric", *(LABELS[name] for name in runs)],
        ["Runs", *(str(len(variant)) for variant in runs.values())],
        ["Total return", *(spread([m.total_return for m in metrics[name]], percent) for name in runs)],
        ["Sharpe ratio", *(spread([m.sharpe for m in metrics[name]], "{:.2f}".format) for name in runs)],
        ["Max drawdown", *(spread([m.max_drawdown for m in metrics[name]], "{:.2%}".format) for name in runs)],
        ["Transactions", *(spread([run.transactions for run in runs[name]], "{:.3g}".format) for name in runs)],
    ]


def company_table(runs: dict[str, list[Run]]) -> Table:
    """Return and share of weeks with shares, per company, as means of the runs."""
    header = [
        "Company",
        *(f"{LABELS[name]}: return" for name in runs),
        *(f"{LABELS[name]}: weeks with shares" for name in runs),
    ]
    rows = [
        [
            ticker,
            *(percent(mean(run.company_returns[ticker] for run in variant)) for variant in runs.values()),
            *(f"{mean(run.weeks_held[ticker] for run in variant):.0%}" for variant in runs.values()),
        ]
        for ticker in COMPANIES
    ]
    total = [
        "All",
        *(percent(mean(compute_metrics(run.values).total_return for run in variant)) for variant in runs.values()),
        *(f"{mean(mean(run.weeks_held.values()) for run in variant):.0%}" for variant in runs.values()),
    ]
    return [header, *rows, total]


def agent_seconds(run: Run) -> float | None:
    """Mean time of a decision as the sum of the times of its agents."""
    times = [use.seconds for use in run.agents.values() if use.seconds is not None]
    return sum(times) / len(run.decisions) if len(times) == len(run.agents) else None


def cost_table(runs: dict[str, list[Run]]) -> Table:
    """Model use of one whole run, as the mean of the runs.

    The wall clock time is what a decision takes; agents that work at the same
    time make it shorter than the sum of their times, which measures the work.
    """
    header = [
        "Variant",
        "Runs",
        "Input tokens",
        "Output tokens",
        "Cost (USD)",
        "Mean decision time, wall clock (s)",
        "Mean decision time, sum of agents (s)",
    ]
    rows = []
    for name, variant in runs.items():
        if not variant[0].agents:
            rows.append([LABELS[name], str(len(variant)), *[NOT_APPLICABLE] * 5])
            continue
        input_tokens = mean(run.input_tokens for run in variant)
        output_tokens = mean(run.output_tokens for run in variant)
        work = [seconds for run in variant if (seconds := agent_seconds(run)) is not None]
        rows.append(
            [
                LABELS[name],
                str(len(variant)),
                f"{input_tokens:.0f}",
                f"{output_tokens:.0f}",
                f"{cost_usd(input_tokens, output_tokens):.4f}",
                f"{mean(run.mean_seconds for run in variant):.2f}",
                f"{mean(work):.2f}" if len(work) == len(variant) else "n/a",
            ]
        )
    return [header, *rows]


def agent_table(runs: dict[str, list[Run]]) -> Table:
    """Where the cost goes: the use of every agent in one run, as the mean of the runs."""
    header = [
        "Variant",
        "Agent",
        "Answers",
        "Input tokens",
        "Output tokens",
        "Cost (USD)",
        "Share of cost",
        "Mean time per answer (s)",
    ]
    rows = []
    for name, variant in runs.items():
        total = sum(cost_usd(run.input_tokens, run.output_tokens) for run in variant) / len(variant)
        for agent in dict.fromkeys(agent for run in variant for agent in run.agents):
            uses = [run.agents[agent] for run in variant]
            answers = mean(use.answers for use in uses)
            input_tokens = mean(use.input_tokens for use in uses)
            output_tokens = mean(use.output_tokens for use in uses)
            cost = cost_usd(input_tokens, output_tokens)
            times = [use.seconds / use.answers for use in uses if use.seconds is not None]
            rows.append(
                [
                    LABELS[name],
                    agent,
                    f"{answers:.0f}",
                    f"{input_tokens:.0f}",
                    f"{output_tokens:.0f}",
                    f"{cost:.4f}",
                    f"{cost / total:.0%}",
                    f"{mean(times):.2f}" if len(times) == len(uses) else "n/a",
                ]
            )
    return [header, *rows]


def agreement(pairs: list[tuple[Run, Run]], keys: list[Key]) -> str:
    """Mean share of identical decisions over pairs of runs."""
    if not pairs:
        return "n/a"
    return f"{mean(a.decisions[key] == b.decisions[key] for a, b in pairs for key in keys):.1%}"


def identical_in_all(variant: list[Run], keys: list[Key]) -> str:
    """Share of decisions that are the same in every run of a variant."""
    if len(variant) < 2:
        return "n/a"
    return f"{mean(len({run.decisions[key] for run in variant}) == 1 for key in keys):.1%}"


def agreement_table(runs: dict[str, list[Run]]) -> Table:
    """Repeatability within a variant (the noise level) and agreement between variants.

    Buy and hold is left out: it does not decide anything. Both kinds of rows
    have a mean over pairs of runs, so that they can be compared.
    """
    model_runs = {name: variant for name, variant in runs.items() if name != BUY_AND_HOLD}
    header = [
        "Compared",
        "Run pairs",
        "Pairwise, all weeks",
        "Pairwise, first week",
        "In all runs, all weeks",
        "In all runs, first week",
    ]
    rows = []
    for name, variant in model_runs.items():
        keys, first = list(variant[0].decisions), first_week(variant[0])
        pairs = list(combinations(variant, 2))
        rows.append(
            [
                f"{LABELS[name]} (between its runs)",
                str(len(pairs)),
                agreement(pairs, keys),
                agreement(pairs, first),
                identical_in_all(variant, keys),
                identical_in_all(variant, first),
            ]
        )
    for (name, variant), (other_name, other) in combinations(model_runs.items(), 2):
        keys, first = list(variant[0].decisions), first_week(variant[0])
        pairs = list(product(variant, other))
        rows.append(
            [
                f"{LABELS[name]} vs {LABELS[other_name]}",
                str(len(pairs)),
                agreement(pairs, keys),
                agreement(pairs, first),
                NOT_APPLICABLE,
                NOT_APPLICABLE,
            ]
        )
    return [header, *rows]


def called_for(signal: str, held_before: bool) -> bool:
    """The position a signal calls for: shares after BUY, none after SELL, no change after HOLD."""
    return {"BUY": True, "SELL": False, "HOLD": held_before}[signal]


def process_measures(discussions: list[Discussion], second_round_possible: bool) -> dict[str, float | None]:
    """How the team of one run worked. A share is None if there was no case to take it of.

    The manager is compared with the analysts by positions, not by the names of
    the actions: with shares already held, HOLD follows a BUY signal.
    """
    disagree_first, disagree_last, asked, differs_from_both = [], [], [], []
    changed: dict[str, list[bool]] = {analyst: [] for analyst in ANALYSTS}
    changed_any: list[bool] = []
    agreed: list[bool] = []  # per decision with agreeing analysts: did the manager differ?
    disputed: list[tuple[bool, bool]] = []  # otherwise: did the manager follow the technical or the news signal?

    for discussion in discussions:
        said = {(statement["agent"], statement["round"]): statement["content"] for statement in discussion.statements}
        rounds = max(round_number for agent, round_number in said if agent in ANALYSTS)
        first = [said[analyst, 1]["signal"] for analyst in ANALYSTS]
        technical, news = last = [said[analyst, rounds]["signal"] for analyst in ANALYSTS]
        follows_technical, follows_news = (
            discussion.held_after == called_for(signal, discussion.held_before) for signal in last
        )

        disagree_first.append(first[0] != first[1])
        disagree_last.append(technical != news)
        # Only the first review decides about a second round.
        if second_round_possible:
            asked.append(said["critic", 1]["needs_another_round"])
        differs_from_both.append(not (follows_technical or follows_news))
        if rounds > 1:
            moved = [before != after for before, after in zip(first, last, strict=True)]
            for analyst, change in zip(ANALYSTS, moved, strict=True):
                changed[analyst].append(change)
            changed_any.append(any(moved))
        if technical == news:
            agreed.append(not follows_technical)
        else:
            disputed.append((follows_technical, follows_news))

    def share(cases: list[bool]) -> float | None:
        return mean(cases) if cases else None

    return {
        "Analysts disagree, first round": share(disagree_first),
        "Analysts disagree, last round": share(disagree_last),
        "Critic asks for a second round": share(asked),
        "Second rounds held (number)": len(changed_any),
        "Signal changed in the second round: technical analyst": share(changed["technical_analyst"]),
        "Signal changed in the second round: news analyst": share(changed["news_analyst"]),
        "Signal changed in the second round: at least one analyst": share(changed_any),
        "Manager differs from both analysts": share(differs_from_both),
        "Analysts agree (number)": len(agreed),
        "Agreeing analysts: manager decides otherwise": share(agreed),
        "Analysts disagree (number)": len(disputed),
        "Disagreeing analysts: manager follows technical only": share([t and not n for t, n in disputed]),
        "Disagreeing analysts: manager follows news only": share([n and not t for t, n in disputed]),
        # Possible because e.g. BUY and HOLD call for the same position when shares are held.
        "Disagreeing analysts: manager follows both": share([t and n for t, n in disputed]),
        "Disagreeing analysts: manager follows neither": share([not (t or n) for t, n in disputed]),
    }


def process_table(runs: dict[str, list[Run]]) -> Table:
    """Process measures of the variants with a team: the mean of the runs, with minimum and maximum."""
    measures = {
        # The parallel strategy ignores the critic's wish for another round.
        name: [process_measures(run.discussions, name != "parallel") for run in variant]
        for name, variant in runs.items()
        if all(run.discussions for run in variant)
    }
    header = ["Measure", *(LABELS[name] for name in measures)]
    if not measures:
        return [header]

    rows = []
    for measure in next(iter(measures.values()))[0]:
        form = "{:.0f}".format if measure.endswith("(number)") else "{:.1%}".format
        cells = []
        for of_runs in measures.values():
            # A run without a single case has no share; the others still do.
            values = [run[measure] for run in of_runs if run[measure] is not None]
            cells.append(spread(values, form))
        rows.append([measure, *cells])
    return [header, *rows]


def weekly_means(variant: list[Run]) -> list[tuple[float, float, float]]:
    """Mean, minimum and maximum of the runs at the end of every week."""
    return [(mean(week), min(week), max(week)) for week in zip(*(run.values for run in variant), strict=True)]


def weekly_table(runs: dict[str, list[Run]]) -> Table:
    header = ["Date"]
    columns = []
    for name, variant in runs.items():
        label = LABELS[name]
        header += [label] if len(variant) == 1 else [f"{label}: mean", f"{label}: min", f"{label}: max"]
        columns.append(
            [[f"{value:.2f}" for value in week[: 1 if len(variant) == 1 else 3]] for week in weekly_means(variant)]
        )
    dates = next(iter(runs.values()))[0].dates
    rows = [
        [day.isoformat(), *(value for week in weeks for value in week)]
        for day, *weeks in zip(dates, *columns, strict=True)
    ]
    return [header, *rows]


def write_csv(path: Path, table: Table) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows(table)


def format_table(table: Table) -> str:
    widths = [max(len(row[column]) for row in table) for column in range(len(table[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip() for row in table
    )


def plot_values(path: Path, runs: dict[str, list[Run]]) -> None:
    figure = Figure(figsize=(10, 5.5), dpi=200, layout="constrained")
    axes = figure.subplots()
    axes.axhline(INITIAL_CAPITAL, color="#8a8a86", linewidth=1, linestyle="--")

    for name, variant in runs.items():
        days = date2num(variant[0].dates)
        means, lows, highs = zip(*weekly_means(variant), strict=True)
        # The final value is part of the legend: labels at the ends of close lines would overlap.
        of_runs = f", mean of {len(variant)} runs" if len(variant) > 1 else ""
        label = f"{LABELS[name]}{of_runs}: {means[-1]:,.0f}"
        axes.plot(days, means, label=label, color=COLORS[name], linewidth=2, marker="o", markersize=3)
        if len(variant) > 1:
            axes.fill_between(days, lows, highs, color=COLORS[name], alpha=0.15, linewidth=0)

    title = "Portfolio value at the end of every week"
    if any(len(variant) > 1 for variant in runs.values()):
        title += " (band: minimum to maximum of the runs)"
    axes.set_title(title, loc="left")
    axes.set_ylabel("USD")
    axes.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes.xaxis_date()
    axes.xaxis.set_major_formatter(DateFormatter("%d %b"))
    axes.grid(axis="y", color="#e6e6e3", linewidth=0.8)
    axes.spines[["top", "right"]].set_visible(False)
    figure.legend(loc="outside lower center", ncols=2, frameon=False)
    figure.savefig(path)


def main(argv: list[str] | None = None, results_dir: Path = RESULTS_DIR, prices_dir: Path = PRICES_DIR) -> None:
    argparse.ArgumentParser(description="Compare all runs of all variants.").parse_args(argv)
    runs = read_runs(results_dir, prices_dir)

    directory = results_dir / "report"
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "main_table": main_table(runs),
        "companies": company_table(runs),
        "cost": cost_table(runs),
        "agents": agent_table(runs),
        "agreement": agreement_table(runs),
        "process": process_table(runs),
        "weekly_values": weekly_table(runs),
    }
    for name, table in tables.items():
        write_csv(directory / f"{name}.csv", table)
    plot_values(directory / "portfolio.png", runs)

    for name, table in tables.items():
        # A table with nothing but its header, e.g. without any team variant, is not worth printing.
        if name != "weekly_values" and len(table) > 1:
            print(format_table(table), end="\n\n")
    for name, variant in runs.items():
        if name != BUY_AND_HOLD and len(variant) != EXPECTED_RUNS:
            print(f"Note: {LABELS[name]} has {len(variant)} run(s), not {EXPECTED_RUNS}.")
    print(f"Saved in {directory}")


if __name__ == "__main__":
    main()
