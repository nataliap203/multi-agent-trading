"""The report, on synthetic prices and hand-written decisions."""

import csv
from pathlib import Path

import pytest

from ma_trading import report
from ma_trading.backtest import Action, Decision, run_backtest
from ma_trading.records import results_path
from ma_trading.schemas import AgentMessage, ModelAnswer, ModelSettings


def buy(inputs, state: str) -> Decision:
    return Decision(action=Action.BUY, justification="test")


def buy_in_the_second_week(inputs, state: str) -> Decision:
    action = Action.BUY if inputs.decision_date.isoformat() == "2026-07-13" else Action.HOLD
    return Decision(action=action, justification="test")


@pytest.fixture
def results(data: Path) -> Path:
    directory = data / "results"
    for variant, decide in (("buy_and_hold", buy), ("single_agent", buy_in_the_second_week)):
        run_backtest(decide, results_path(variant, 1, directory), prices_dir=data, news_dir=data)
    return directory


def read_csv(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.reader(file))


def test_values_match_the_backtest(data: Path, results: Path) -> None:
    expected = run_backtest(buy, data / "other.jsonl", prices_dir=data, news_dir=data)

    run = report.read_run(results_path("buy_and_hold", 1, results), data)

    assert run.values == pytest.approx([100_000, *(week.total for week in expected.weekly_values)])
    assert run.dates[1:] == [week.valuation_date for week in expected.weekly_values]


def test_writes_tables_and_chart(data: Path, results: Path) -> None:
    before = results_path("single_agent", 1, results).read_bytes()

    report.main([], results_dir=results, prices_dir=data)

    main_table = read_csv(results / "report" / "main_table.csv")
    weeks = len(read_csv(results / "report" / "weekly_values.csv")) - 2  # without header and initial capital
    assert [row[0] for row in main_table][4:] == [
        "Transactions",
        "Tokens (input / output)",
        "Cost (USD)",
        "Mean decision time (s)",
    ]
    assert main_table[4] == ["Transactions", "5", "5"]
    assert main_table[5] == ["Tokens (input / output)", "–", "0 / 0"]
    companies = read_csv(results / "report" / "companies.csv")
    assert companies[1][3:] == ["100%", f"{(weeks - 1) / weeks:.0%}"]
    assert (results / "report" / "portfolio.png").stat().st_size > 0
    assert results_path("single_agent", 1, results).read_bytes() == before


def test_tolerates_records_with_a_conversation(data: Path, results: Path) -> None:
    def team(inputs, state: str) -> ModelAnswer:
        return ModelAnswer(
            decision=Decision(action=Action.HOLD, justification="test"),
            input_tokens=10,
            output_tokens=5,
            seconds=1.0,
            settings=ModelSettings(model="fake-model", effort="low", prompt_version="abc123"),
            conversation=(AgentMessage("technical", 1, {"signal": "HOLD"}, 4, 2),),
        )

    path = results_path("single_agent", 2, results)
    run_backtest(team, path, prices_dir=data, news_dir=data)
    decisions = len(path.read_text().splitlines())

    report.main(["--run", "2"], results_dir=results, prices_dir=data)

    main_table = read_csv(results / "report" / "main_table.csv")
    assert main_table[5] == ["Tokens (input / output)", "–", f"{10 * decisions} / {5 * decisions}"]


def test_rejects_an_incomplete_run(data: Path, results: Path) -> None:
    path = results_path("single_agent", 1, results)
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))

    with pytest.raises(SystemExit, match="not one decision for every company and week"):
        report.main([], results_dir=results, prices_dir=data)
