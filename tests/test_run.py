"""The command line runner, with a fake function in place of the model."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ma_trading import prompts, run
from ma_trading.llm import create_llm
from tests.test_agent_without_api import FakeModel
from tests.test_backtest import read

JUNE = ["--run", "1", "--tickers", "aapl", "--start", "2026-06-08", "--end", "2026-06-22"]


@pytest.fixture
def model(monkeypatch) -> FakeModel:
    fake = FakeModel()

    def fake_llm():
        llm = create_llm()
        client = MagicMock()
        client.messages.with_raw_response.create.side_effect = fake
        llm.__dict__["_client"] = client
        return llm

    monkeypatch.setattr(run, "create_llm", fake_llm)
    # The real .env holds keys that no test may load.
    monkeypatch.setattr(run, "load_dotenv", lambda: None)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    return fake


def start(data: Path, *arguments: str) -> None:
    run.main(list(arguments), results_dir=data / "results", prices_dir=data, news_dir=data)


def test_trial_is_saved_apart_with_messages_and_cost(data: Path, model: FakeModel, capsys) -> None:
    start(data, "single_agent", *JUNE)

    path = data / "results" / "trial" / "single_agent_run1.jsonl"
    assert [(row["date"], row["ticker"]) for row in read(path)] == [
        (day, "AAPL") for day in ("2026-06-08", "2026-06-15", "2026-06-22")
    ]
    assert not (data / "results" / "single_agent_run1.jsonl").exists()
    message = (path.with_suffix("") / "AAPL_2026-06-08.txt").read_text()
    assert message == model.requests[0]["messages"][0]["content"]
    output = capsys.readouterr().out
    assert "3000 input, 600 output" in output
    assert "Cost: 0.000600 USD" in output


def test_nothing_is_sent_without_a_yes(data: Path, model: FakeModel, monkeypatch) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt: "")

    with pytest.raises(SystemExit, match="nothing was sent"):
        start(data, "single_agent", *JUNE)
    assert model.requests == []


def test_second_start_replays_without_asking(data: Path, model: FakeModel, monkeypatch) -> None:
    start(data, "single_agent", *JUNE)
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=AssertionError("no question expected")))

    start(data, "single_agent", *JUNE)

    assert len(model.requests) == 3


def test_changed_prompt_stops_before_a_new_call(data: Path, model: FakeModel, monkeypatch) -> None:
    start(data, "single_agent", *JUNE)
    monkeypatch.setattr(prompts, "load_prompt", lambda name: "a changed prompt")

    with pytest.raises(ValueError, match="prompt_version"):
        start(data, "single_agent", *JUNE)
    assert len(model.requests) == 3


def test_whole_test_period_goes_to_the_results_folder(data: Path, model: FakeModel, capsys) -> None:
    start(data, "buy_and_hold", "--run", "1")

    assert (data / "results" / "buy_and_hold_run1.jsonl").exists()
    assert model.requests == []
    output = capsys.readouterr().out
    for label in ("Final value", "Total return", "Sharpe ratio", "Max drawdown"):
        assert label in output


def test_trial_prints_no_metrics(data: Path, model: FakeModel, capsys) -> None:
    start(data, "single_agent", *JUNE)

    assert "Total return" not in capsys.readouterr().out


def test_cost() -> None:
    assert run.cost_usd(1_000_000, 1_000_000) == pytest.approx(0.60)
