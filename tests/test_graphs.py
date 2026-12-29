"""The parallel strategy with a fake model.

The real client and the real handling of answers are used; only the HTTP client
of the model is replaced, so no test can reach the API or cost money.
"""

import json
import threading
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.runnables.config import ensure_config

from ma_trading import prompts, run
from ma_trading.backtest import run_backtest
from ma_trading.config import MARKET_TIMEZONE
from ma_trading.graphs import parallel
from ma_trading.llm import InvalidAnswerError, create_llm, model_settings
from ma_trading.prompts import prompt_version, system_prompt, variant_prompts
from ma_trading.records import load_records
from tests.test_llm import reply

PAIRS = [(date(2026, 6, 29), date(2026, 7, 6))]
ANALYSTS = ("technical_analyst", "news_analyst")
ROLES = (*ANALYSTS, "critic", "manager")
HEADLINE = "Apple unveils a new chip"
ANSWERS = {
    "technical_analyst": {"signal": "BUY", "reason": "The trend is up.", "evidence": ["price above the average"]},
    "news_analyst": {"signal": "HOLD", "reason": "Mixed news.", "evidence": ["a new product"]},
    "critic": {"issues": ["The signals differ."], "risks": ["a fall"], "needs_another_round": True},
    "manager": {"action": "BUY", "justification": "The trend outweighs the doubts of the critic."},
}


class FakeModel:
    """Answers every role; the usage differs by role, so that sums can be checked."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []  # role and user message
        self.metadata: list[dict] = []
        self.invalid_role: str | None = None
        # Both analysts pass it only if they are being asked at the same time.
        self.analysts = threading.Barrier(2, timeout=5)

    def __call__(self, **request) -> MagicMock:
        role = next(role for role in ROLES if request["system"] == system_prompt(role))
        self.calls.append((role, request["messages"][0]["content"]))
        self.metadata.append(ensure_config().get("metadata", {}))
        if role in ANALYSTS and self.invalid_role is None:
            self.analysts.wait()

        text = json.dumps({"wrong": 1} if role == self.invalid_role else ANSWERS[role])
        number = ROLES.index(role) + 1
        return MagicMock(parse=MagicMock(return_value=reply(text, 1000 * number, 10 * number)))

    def user(self, role: str) -> str:
        return next(user for called, user in self.calls if called == role)


@pytest.fixture
def model() -> FakeModel:
    return FakeModel()


def fake_llm(model: FakeModel):
    # conftest.py has already replaced the API key with a fake one.
    llm = create_llm()
    client = MagicMock()
    client.messages.with_raw_response.create.side_effect = model
    llm.__dict__["_client"] = client
    return llm


@pytest.fixture
def news(data: Path) -> Path:
    published = datetime(2026, 7, 2, 12, tzinfo=MARKET_TIMEZONE)
    item = {"id": 1, "datetime": int(published.timestamp()), "headline": HEADLINE, "summary": "", "source": "x"}
    (data / "AAPL.json").write_text(json.dumps([item]))
    return data


def backtest(model: FakeModel, data: Path, **kwargs):
    llm = fake_llm(model)
    return run_backtest(
        parallel(llm),
        data / "out.jsonl",
        PAIRS,
        prices_dir=data,
        news_dir=data,
        tickers=["AAPL"],
        settings=model_settings(llm, variant_prompts("parallel")),
        **kwargs,
    )


def saved_row(data: Path) -> dict:
    (row,) = load_records(data / "out.jsonl").values()
    return row


def test_one_decision_takes_exactly_four_calls(news: Path, model: FakeModel) -> None:
    backtest(model, news)

    roles = [role for role, _ in model.calls]
    assert set(roles[:2]) == set(ANALYSTS)
    assert roles[2:] == ["critic", "manager"]


def test_the_critic_gets_no_source_data(news: Path, model: FakeModel) -> None:
    backtest(model, news)

    # The data reaches the analysts, so their absence below means something.
    assert "RSI 14" in model.user("technical_analyst")
    assert HEADLINE in model.user("news_analyst")
    critic = model.user("critic")
    assert "The trend is up." in critic
    for source in ("RSI 14", HEADLINE, "<technical_data>", "<news>", "<portfolio>"):
        assert source not in critic


def test_the_critic_and_the_manager_are_told_the_company_and_the_date(news: Path, model: FakeModel) -> None:
    backtest(model, news)

    header = "Company: Apple (AAPL), decision date: 2026-07-06"
    for role in ("critic", "manager"):
        user = model.user(role)
        assert user.startswith(f"{header}\n\n<technical_report>")
        assert user.count("Company:") == 1
    # The analysts read the company and the date in the same words.
    for role in ANALYSTS:
        assert header in model.user(role)
    for source in ("RSI 14", HEADLINE, "<technical_data>", "<news>"):
        assert source not in model.user("critic")


def test_only_the_manager_gets_the_portfolio(news: Path, model: FakeModel) -> None:
    backtest(model, news)

    for role in ANALYSTS:
        assert "<portfolio>" not in model.user(role)
        assert "Cash:" not in model.user(role)
    assert "<portfolio>\nCash: 20000.00 USD" in model.user("manager")


def test_tokens_of_the_parallel_branches_are_all_counted(news: Path, model: FakeModel) -> None:
    backtest(model, news)

    row = saved_row(news)
    assert (row["input_tokens"], row["output_tokens"]) == (1000 + 2000 + 3000 + 4000, 10 + 20 + 30 + 40)
    tokens = {message["agent"]: (message["input_tokens"], message["output_tokens"]) for message in row["conversation"]}
    assert tokens == {role: (1000 * number, 10 * number) for number, role in enumerate(ROLES, start=1)}


@pytest.mark.parametrize("role", ROLES)
def test_an_invalid_answer_of_any_agent_stops_the_run(news: Path, model: FakeModel, role: str) -> None:
    model.invalid_role = role

    with pytest.raises(InvalidAnswerError):
        backtest(model, news)

    assert [called for called, _ in model.calls].count(role) == 2
    # No decision, and so no made-up HOLD, is saved.
    assert not (news / "out.jsonl").exists()


def test_saves_the_conversation_and_resumes_without_the_model(news: Path, model: FakeModel) -> None:
    first = backtest(model, news)

    row = saved_row(news)
    assert row["decision"] == "BUY"
    assert {message["agent"]: message["content"] for message in row["conversation"]} == ANSWERS
    assert [message["round"] for message in row["conversation"]] == [1, 1, 1, 1]

    again = FakeModel()
    assert backtest(again, news) == first
    assert again.calls == []


@pytest.mark.parametrize("changed", [*ROLES, "common"])
def test_a_change_of_any_prompt_changes_the_prompt_version(monkeypatch, changed: str) -> None:
    before = prompt_version(variant_prompts("parallel"))
    load = prompts.load_prompt
    monkeypatch.setattr(prompts, "load_prompt", lambda name: load(name) + (" changed" if name == changed else ""))

    assert prompt_version(variant_prompts("parallel")) != before


def test_the_command_line_runs_the_strategy_and_labels_its_calls(
    data: Path, model: FakeModel, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(run, "create_llm", lambda: fake_llm(model))
    # The real .env holds keys that no test may load.
    monkeypatch.setattr(run, "load_dotenv", lambda: None)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    arguments = ["parallel", "--run", "1", "--tickers", "AAPL", "--start", "2026-06-08", "--end", "2026-06-22"]

    run.main(arguments, results_dir=data / "results", prices_dir=data, news_dir=data)

    assert (data / "results" / "trial" / "parallel_run1.jsonl").exists()
    assert "Model calls to make: 12 " in capsys.readouterr().out
    assert len(model.calls) == 12
    labels = {(entry["variant"], entry["ticker"], entry["decision_date"]) for entry in model.metadata}
    assert labels == {("parallel", "AAPL", day) for day in ("2026-06-08", "2026-06-15", "2026-06-22")}
