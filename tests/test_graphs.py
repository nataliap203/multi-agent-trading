"""The multi-agent strategies with a fake model.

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
from ma_trading.graphs import group_chat, parallel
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

    def __init__(self, at_the_same_time: bool = True, another_round: bool = True) -> None:
        self.at_the_same_time = at_the_same_time  # whether the analysts are expected to overlap
        self.answers = {**ANSWERS, "critic": {**ANSWERS["critic"], "needs_another_round": another_round}}
        self.calls: list[tuple[str, str]] = []  # role and user message
        self.metadata: list[dict] = []
        self.systems: list[str] = []
        self.invalid_role: str | None = None
        # Both analysts pass it only if they are being asked at the same time.
        self.analysts = threading.Barrier(2, timeout=5)

    def __call__(self, **request) -> MagicMock:
        role = next(
            role for role in ROLES if request["system"] in (system_prompt(role), system_prompt(role, "group_chat"))
        )
        self.systems.append(request["system"])
        self.calls.append((role, request["messages"][0]["content"]))
        self.metadata.append(ensure_config().get("metadata", {}))
        if role in ANALYSTS and self.at_the_same_time and self.invalid_role is None:
            self.analysts.wait()

        text = json.dumps({"wrong": 1} if role == self.invalid_role else self.answers[role])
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


def backtest(model: FakeModel, data: Path, strategy=parallel):
    llm = fake_llm(model)
    return run_backtest(
        strategy(llm),
        data / "out.jsonl",
        PAIRS,
        prices_dir=data,
        news_dir=data,
        tickers=["AAPL"],
        settings=model_settings(llm, variant_prompts(strategy.__name__)),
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


@pytest.mark.parametrize("variant", ["parallel", "group_chat"])
@pytest.mark.parametrize("changed", [*ROLES, "common"])
def test_a_change_of_any_prompt_changes_the_prompt_version(monkeypatch, changed: str, variant: str) -> None:
    before = prompt_version(variant_prompts(variant))
    load = prompts.load_prompt
    monkeypatch.setattr(prompts, "load_prompt", lambda name: load(name) + (" changed" if name == changed else ""))

    assert prompt_version(variant_prompts(variant)) != before


def test_the_group_chat_rules_are_part_of_the_group_chat_version_only(monkeypatch) -> None:
    variants = ("single_agent", "parallel", "group_chat")
    before = {variant: prompt_version(variant_prompts(variant)) for variant in variants}
    load = prompts.load_prompt
    monkeypatch.setattr(prompts, "load_prompt", lambda name: load(name) + (" changed" if name == "group_chat" else ""))

    after = {variant: prompt_version(variant_prompts(variant)) for variant in variants}

    assert [variant for variant in variants if after[variant] != before[variant]] == ["group_chat"]


@pytest.mark.parametrize(("strategy", "variant"), [(parallel, None), (group_chat, "group_chat")])
def test_every_agent_is_instructed_for_its_strategy(news: Path, strategy, variant: str | None) -> None:
    model = FakeModel(at_the_same_time=False)

    backtest(model, news, strategy)

    assert set(model.systems) == {system_prompt(role, variant) for role in ROLES}


ONE_ROUND = [("technical_analyst", 1), ("news_analyst", 1), ("critic", 1)]
TWO_ROUNDS = [*ONE_ROUND, ("technical_analyst", 2), ("news_analyst", 2), ("critic", 2)]


def chat(news: Path, another_round: bool) -> FakeModel:
    model = FakeModel(at_the_same_time=False, another_round=another_round)
    backtest(model, news, group_chat)
    return model


# The critic of the fake model repeats its wish, so True also checks that there is no third round.
@pytest.mark.parametrize(
    ("another_round", "expected"),
    [(False, [*ONE_ROUND, ("manager", 1)]), (True, [*TWO_ROUNDS, ("manager", 2)])],
)
def test_group_chat_takes_one_or_two_rounds(news: Path, another_round: bool, expected: list) -> None:
    model = chat(news, another_round)

    row = saved_row(news)
    assert [(message["agent"], message["round"]) for message in row["conversation"]] == expected
    assert [role for role, _ in model.calls] == [role for role, _ in expected]
    assert len(model.calls) == (7 if another_round else 4)
    assert row["input_tokens"] == sum(message["input_tokens"] for message in row["conversation"])


def test_group_chat_shows_every_agent_what_was_said_before(news: Path) -> None:
    model = chat(news, another_round=True)
    users = [user for _, user in model.calls]

    # The first speaker has only its own data, as in the parallel strategy.
    assert users[0].startswith("<technical_data>")
    assert "<conversation>" not in users[0]
    assert "Mixed news." not in users[0]
    # The second sees the first, and keeps its own data.
    assert HEADLINE in users[1]
    assert "technical_analyst, round 1:" in users[1]
    assert "The trend is up." in users[1]
    # In the second round the analysts see the remarks of the critic, not its wish for a round.
    for user in users[3:5]:
        assert "critic, round 1:" in user
        assert "The signals differ." in user
        assert "needs_another_round" not in user
    assert "RSI 14" in users[3]
    # The critic still gets no source data, and only the manager gets the portfolio.
    for user in (users[2], users[5]):
        for source in ("RSI 14", HEADLINE, "<portfolio>"):
            assert source not in user
    assert all("Cash:" not in user for user in users[:6])


def test_group_chat_gives_the_manager_the_whole_history(news: Path) -> None:
    model = chat(news, another_round=True)

    manager = model.user("manager")
    assert "<portfolio>\nCash: 20000.00 USD" in manager
    for role, round_number in TWO_ROUNDS:
        assert f"{role}, round {round_number}:" in manager


@pytest.mark.parametrize("another_round", [False, True])
def test_group_chat_gives_critic_and_manager_every_report_exactly_once(news: Path, another_round: bool) -> None:
    model = chat(news, another_round)

    reports = 0
    for role, user in model.calls:
        if role in ANALYSTS:
            reports += 1
            continue
        # Each analyst answers once a round, with the same words every time.
        rounds = reports // 2
        for reason in ("The trend is up.", "Mixed news."):
            assert user.count(reason) == rounds
        assert "<technical_report>" not in user
        assert "<news_report>" not in user
        assert "<critic_review>" not in user


@pytest.mark.parametrize(("variant", "announced", "calls"), [("parallel", "12", 12), ("group_chat", "12 to 21", 21)])
def test_the_command_line_runs_the_strategy_and_labels_its_calls(
    data: Path, monkeypatch, capsys, variant: str, announced: str, calls: int
) -> None:
    model = FakeModel(at_the_same_time=variant == "parallel")
    monkeypatch.setattr(run, "create_llm", lambda: fake_llm(model))
    # The real .env holds keys that no test may load.
    monkeypatch.setattr(run, "load_dotenv", lambda: None)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    arguments = [variant, "--run", "1", "--tickers", "AAPL", "--start", "2026-06-08", "--end", "2026-06-22"]

    run.main(arguments, results_dir=data / "results", prices_dir=data, news_dir=data)

    assert (data / "results" / "trial" / f"{variant}_run1.jsonl").exists()
    assert f"Model calls to make: {announced} " in capsys.readouterr().out
    assert len(model.calls) == calls
    labels = {(entry["variant"], entry["ticker"], entry["decision_date"]) for entry in model.metadata}
    assert labels == {(variant, "AAPL", day) for day in ("2026-06-08", "2026-06-15", "2026-06-22")}
