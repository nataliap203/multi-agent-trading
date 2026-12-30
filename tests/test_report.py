"""The report, on synthetic prices and hand-written decisions."""

import csv
from pathlib import Path

import pytest

from ma_trading import report
from ma_trading.backtest import Action, Decision, run_backtest
from ma_trading.config import COMPANIES
from ma_trading.records import results_path
from ma_trading.schemas import AgentMessage, ModelAnswer, ModelSettings

SETTINGS = ModelSettings(model="fake-model", effort="low", prompt_version="abc123")


def buy(inputs, state: str) -> Decision:
    return Decision(action=Action.BUY, justification="test")


def model(choose, conversation: tuple[AgentMessage, ...] | None = None, settings: ModelSettings = SETTINGS):
    """A variant that calls a model; `choose` picks the action from the inputs."""

    def decide(inputs, state: str) -> ModelAnswer:
        return ModelAnswer(
            decision=Decision(action=choose(inputs), justification="test"),
            input_tokens=10,
            output_tokens=5,
            seconds=1.0,
            settings=settings,
            conversation=conversation,
        )

    return decide


def hold(inputs) -> Action:
    return Action.HOLD


def buy_in_the_second_week(inputs) -> Action:
    return Action.BUY if inputs.decision_date.isoformat() == "2026-07-13" else Action.HOLD


def buy_apple(inputs) -> Action:
    return Action.BUY if inputs.ticker == "AAPL" else Action.HOLD


TEAM = (
    AgentMessage("technical_analyst", 1, {"signal": "HOLD"}, 4, 2, seconds=2.0),
    AgentMessage("manager", 1, {"action": "HOLD"}, 6, 3, seconds=0.5),
)


@pytest.fixture
def results(data: Path) -> Path:
    directory = data / "results"

    def save(variant: str, run: int, decide) -> None:
        run_backtest(decide, results_path(variant, run, directory), prices_dir=data, news_dir=data)

    save("buy_and_hold", 1, buy)
    # Two runs that agree and a third one that does not.
    save("single_agent", 1, model(hold))
    save("single_agent", 2, model(hold))
    save("single_agent", 3, model(buy_apple))
    for run in (1, 2, 3):
        save("parallel", run, model(buy_in_the_second_week, TEAM))
    return directory


def read_csv(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.reader(file))


def table(results: Path, name: str) -> dict[str, list[str]]:
    """A table of the report, keyed by its first column."""
    return {row[0]: row[1:] for row in read_csv(results / "report" / f"{name}.csv")}


def make_report(data: Path, results: Path) -> None:
    report.main([], results_dir=results, prices_dir=data)


def test_values_match_the_backtest(data: Path, results: Path) -> None:
    expected = run_backtest(buy, data / "other.jsonl", prices_dir=data, news_dir=data)

    run = report.read_run(results_path("buy_and_hold", 1, results), data)

    assert run.values == pytest.approx([100_000, *(week.total for week in expected.weekly_values)])
    assert run.dates[1:] == [week.valuation_date for week in expected.weekly_values]


def test_reads_every_run_of_every_variant_and_changes_none(data: Path, results: Path) -> None:
    before = {path: path.read_bytes() for path in results.glob("*.jsonl")}

    make_report(data, results)

    main_table = table(results, "main_table")
    assert main_table["Metric"] == ["Buy and hold", "Single agent", "Parallel"]
    assert main_table["Runs"] == ["1", "3", "3"]
    assert (results / "report" / "portfolio.png").stat().st_size > 0
    assert {path: path.read_bytes() for path in results.glob("*.jsonl")} == before


def test_investment_results_are_the_mean_minimum_and_maximum_of_the_runs(data: Path, results: Path) -> None:
    make_report(data, results)

    returns = [
        report.compute_metrics(report.read_run(results_path("single_agent", run, results), data).values).total_return
        for run in (1, 2, 3)
    ]
    main_table = table(results, "main_table")
    assert main_table["Total return"][1] == f"{sum(returns) / 3:+.2%} [{min(returns):+.2%}, {max(returns):+.2%}]"
    # Buy and hold is a single run, and the single agent bought only Apple, in one run of three.
    assert "[" not in main_table["Total return"][0]
    assert main_table["Transactions"] == ["5", "0.333 [0, 1]", "5 [5, 5]"]
    # A run without any transaction has no Sharpe ratio, so there is no mean of three.
    assert main_table["Sharpe ratio"][1] == "n/a"
    weekly = read_csv(results / "report" / "weekly_values.csv")
    assert weekly[0][2:5] == ["Single agent: mean", "Single agent: min", "Single agent: max"]


def test_cost_is_given_per_variant_and_per_agent(data: Path, results: Path) -> None:
    make_report(data, results)

    decisions = len(results_path("parallel", 1, results).read_text().splitlines())
    cost = table(results, "cost")
    assert cost["Buy and hold"] == ["1", "–", "–", "–", "–", "–"]
    assert cost["Parallel"][1:3] == [str(10 * decisions), str(5 * decisions)]
    # Wall clock time and the sum of the agents' times differ when agents work at the same time.
    assert cost["Parallel"][4:] == ["1.00", "2.50"]
    assert cost["Single agent"][4:] == ["1.00", "1.00"]

    agents = {(row[0], row[1]): row[2:] for row in read_csv(results / "report" / "agents.csv")}
    assert agents["Single agent", "single_agent"][:3] == [str(decisions), str(10 * decisions), str(5 * decisions)]
    analyst = agents["Parallel", "technical_analyst"]
    assert analyst[:3] == [str(decisions), str(4 * decisions), str(2 * decisions)]
    assert analyst[4:] == ["40%", "2.00"]
    assert agents["Parallel", "manager"][4:] == ["60%", "0.50"]


def test_time_per_agent_is_unknown_in_records_without_it(data: Path, results: Path) -> None:
    path = results_path("group_chat", 1, results)
    old = (AgentMessage("critic", 1, {}, 10, 5),)
    run_backtest(model(hold, old), path, prices_dir=data, news_dir=data)

    make_report(data, results)

    rows = read_csv(results / "report" / "agents.csv")
    assert [row[-1] for row in rows if row[:2] == ["Group chat", "critic"]] == ["n/a"]
    assert table(results, "cost")["Group chat"][-1] == "n/a"


def test_repeatability_and_agreement(data: Path, results: Path) -> None:
    make_report(data, results)

    agreement = table(results, "agreement")
    weeks = len(results_path("parallel", 1, results).read_text().splitlines()) // len(COMPANIES)
    decisions = weeks * len(COMPANIES)
    # Run 3 differs from the two others in the Apple decisions of all weeks: two of the three pairs disagree.
    assert agreement["Single agent (between its runs)"] == [
        "3",
        f"{1 - 2 / 3 * weeks / decisions:.1%}",
        f"{1 - 2 / 3 / len(COMPANIES):.1%}",
        "80.0%",
        "80.0%",
    ]
    assert agreement["Parallel (between its runs)"] == ["3", "100.0%", "100.0%", "100.0%", "100.0%"]
    # In the first week only Apple in run 3 of the single agent differs: 3 of 9 pairs, one company of five.
    between = agreement["Single agent vs Parallel"]
    assert (between[0], between[2], between[3]) == ("9", f"{1 - 1 / 3 / len(COMPANIES):.1%}", "–")
    assert not any("Buy and hold" in name for name in agreement)


def discussion(technical: str, news: str, manager: str, second: tuple[str, str] | None = None):
    """The answer of a team; `second` holds the signals of a second round, asked for by the critic."""
    statements = []
    for number, signals in enumerate([(technical, news)] + ([second] if second else []), start=1):
        for analyst, signal in zip(("technical_analyst", "news_analyst"), signals, strict=True):
            statements.append(AgentMessage(analyst, number, {"signal": signal}, 1, 1, seconds=1.0))
        review = {"needs_another_round": second is not None}
        statements.append(AgentMessage("critic", number, review, 1, 1, seconds=1.0))
    return Action(manager), tuple(statements)


def save_team(data: Path, path: Path, answers: dict) -> int:
    """Save a run of a team; `answers` gives the discussion per ticker and whether it is the first week.

    Returns the number of weeks.
    """

    def team(inputs, state: str) -> ModelAnswer:
        action, statements = answers[inputs.ticker](inputs.decision_date.isoformat() == "2026-07-06")
        return model(lambda _: action, statements)(inputs, state)

    run_backtest(team, path, prices_dir=data, news_dir=data)
    return len(path.read_text().splitlines()) // len(COMPANIES)


def buys_once(technical: str, news: str):
    """A manager that buys in the first week and holds the shares afterwards."""
    return lambda first: discussion(technical, news, "BUY" if first else "HOLD")


def every_week(technical: str, news: str, manager: str, second: tuple[str, str] | None = None):
    return lambda first: discussion(technical, news, manager, second)


ANSWERS_BY_TICKER = {
    "AAPL": buys_once("BUY", "BUY"),  # holding the shares follows the signal BUY in every week
    "JPM": buys_once("HOLD", "HOLD"),  # buying goes against HOLD in the first week only
    "DHI": buys_once("BUY", "SELL"),  # follows the technical analyst
    "XOM": every_week("BUY", "SELL", "HOLD"),  # never holds shares, so follows the news analyst
    "JNJ": every_week("BUY", "HOLD", "HOLD", second=("HOLD", "HOLD")),
}


def test_process_measures(data: Path, results: Path) -> None:
    weeks = save_team(data, results_path("group_chat", 1, results), ANSWERS_BY_TICKER)

    make_report(data, results)

    process = table(results, "process")
    # The single agent has no team, and the conversations of the parallel fixture are incomplete.
    assert process.pop("Measure") == ["Group chat"]
    assert {measure: values[0] for measure, values in process.items()} == {
        "Analysts disagree, first round": "60.0%",
        "Analysts disagree, last round": "40.0%",
        "Critic asks for a second round": "20.0%",
        "Second rounds held (number)": str(weeks),
        "Signal changed in the second round: technical analyst": "100.0%",
        "Signal changed in the second round: news analyst": "0.0%",
        "Signal changed in the second round: at least one analyst": "100.0%",
        "Manager differs from both analysts": f"{1 / (5 * weeks):.1%}",
        "Analysts agree (number)": str(3 * weeks),
        "Agreeing analysts: manager decides otherwise": f"{1 / (3 * weeks):.1%}",
        "Analysts disagree (number)": str(2 * weeks),
        "Disagreeing analysts: manager follows technical only": "50.0%",
        "Disagreeing analysts: manager follows news only": "50.0%",
        "Disagreeing analysts: manager follows both": "0.0%",
        "Disagreeing analysts: manager follows neither": "0.0%",
    }


def test_the_wish_for_a_round_is_not_measured_in_the_parallel_strategy(data: Path, results: Path) -> None:
    for run in (1, 2, 3):
        results_path("parallel", run, results).unlink()
    save_team(data, results_path("parallel", 1, results), ANSWERS_BY_TICKER)

    make_report(data, results)

    process = table(results, "process")
    assert process["Measure"] == ["Parallel"]
    assert process["Critic asks for a second round"] == ["n/a"]


@pytest.mark.parametrize(
    ("held_before", "held_after", "signal", "follows"),
    [
        (False, True, "BUY", True),
        (True, True, "BUY", True),  # HOLD with shares already held
        (False, False, "BUY", False),
        (True, False, "SELL", True),
        (False, False, "SELL", True),  # HOLD without shares
        (True, True, "SELL", False),
        (True, True, "HOLD", True),
        (False, False, "HOLD", True),
        (False, True, "HOLD", False),
        (True, False, "HOLD", False),
    ],
)
def test_the_manager_follows_a_signal_by_position(
    held_before: bool, held_after: bool, signal: str, follows: bool
) -> None:
    _, statements = discussion(signal, signal, "HOLD")
    saved = [{"agent": s.agent, "round": s.round, "content": s.content} for s in statements]

    measures = report.process_measures([report.Discussion(held_before, held_after, saved)], True)

    assert measures["Agreeing analysts: manager decides otherwise"] == (not follows)


def test_says_how_many_runs_are_missing(data: Path, results: Path, capsys) -> None:
    results_path("parallel", 3, results).unlink()

    make_report(data, results)

    assert "Parallel has 2 run(s), not 3." in capsys.readouterr().out


def test_leaves_out_the_trial_runs(data: Path, results: Path) -> None:
    run_backtest(model(hold), results_path("group_chat", 1, results / "trial"), prices_dir=data, news_dir=data)

    make_report(data, results)

    assert "Group chat" not in table(results, "main_table")["Metric"]


def test_rejects_runs_of_different_prompts(data: Path, results: Path) -> None:
    path = results_path("single_agent", 4, results)
    other = ModelSettings(model="fake-model", effort="low", prompt_version="other")
    run_backtest(model(hold, settings=other), path, prices_dir=data, news_dir=data)

    with pytest.raises(SystemExit, match="differ in model, effort or prompt version"):
        make_report(data, results)


def test_rejects_runs_that_got_different_data(data: Path, results: Path) -> None:
    path = results_path("parallel", 1, results)
    lines = path.read_text().splitlines(keepends=True)
    lines[0] = lines[0].replace('"input_hash": "', '"input_hash": "x')
    path.write_text("".join(lines))

    with pytest.raises(SystemExit, match="different data"):
        make_report(data, results)


def test_rejects_an_incomplete_run(data: Path, results: Path) -> None:
    path = results_path("single_agent", 1, results)
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))

    with pytest.raises(SystemExit, match="not one decision for every company and week"):
        make_report(data, results)
