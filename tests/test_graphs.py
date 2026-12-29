"""The parallel strategy with made-up answers in place of the model."""

import threading
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ma_trading import graphs
from ma_trading.backtest import run_backtest
from ma_trading.prompts import prompt_version, system_prompt, variant_prompts
from ma_trading.records import load_records
from ma_trading.schemas import AnalystReport, CriticReview, Decision, ModelSettings, StructuredAnswer

PAIRS = [(date(2026, 6, 29), date(2026, 7, 6))]
ROLES = ("technical_analyst", "news_analyst", "critic", "manager")


class FakeAsk:
    """Answers for every agent and remembers what each of them was sent."""

    def __init__(self) -> None:
        self.users: dict[str, str] = {}
        self.order: list[str] = []
        # The analysts pass it only if they are asked at the same time.
        self.analysts = threading.Barrier(2, timeout=5)

    def __call__(self, schema, system: str, user: str) -> StructuredAnswer:
        role = next(role for role in ROLES if system == system_prompt(role))
        self.users[role] = user
        self.order.append(role)

        if schema is AnalystReport:
            self.analysts.wait()
            parsed = AnalystReport(signal="BUY", reason=f"reason of {role}", evidence=[f"evidence of {role}"])
        elif schema is CriticReview:
            parsed = CriticReview(issues=["an issue"], risks=["a risk"], needs_another_round=True)
        else:
            parsed = Decision(action="BUY", justification="decision of the manager")
        number = ROLES.index(role) + 1
        return StructuredAnswer(parsed=parsed, input_tokens=1000 * number, output_tokens=10 * number, seconds=1.0)


@pytest.fixture
def ask() -> FakeAsk:
    return FakeAsk()


@pytest.fixture
def decide(ask: FakeAsk, monkeypatch):
    """The decision function of the strategy; no model client is created."""
    monkeypatch.setattr(graphs, "ask_structured", lambda llm, *arguments: ask(*arguments))
    monkeypatch.setattr(
        graphs, "model_settings", lambda llm, prompts: ModelSettings("fake-model", "low", prompt_version(prompts))
    )
    return graphs.parallel(MagicMock())


@pytest.fixture
def records(decide, data: Path) -> dict:
    path = data / "out.jsonl"
    run_backtest(decide, path, PAIRS, prices_dir=data, news_dir=data, tickers=["AAPL"])
    return load_records(path)


def test_agents_speak_in_the_order_of_the_graph(records: dict, ask: FakeAsk) -> None:
    assert set(ask.order[:2]) == {"technical_analyst", "news_analyst"}
    assert ask.order[2:] == ["critic", "manager"]


def test_every_agent_sees_only_its_own_data(records: dict, ask: FakeAsk) -> None:
    assert ask.users["technical_analyst"].startswith("<technical_data>")
    assert "<news>" not in ask.users["technical_analyst"]
    assert ask.users["news_analyst"].startswith("<news>")
    assert "<technical_data>" not in ask.users["news_analyst"]

    critic = ask.users["critic"]
    assert "reason of technical_analyst" in critic
    assert "evidence of news_analyst" in critic
    for section in ("<technical_data>", "<news>", "<portfolio>"):
        assert section not in critic

    manager = ask.users["manager"]
    for text in ("reason of technical_analyst", "reason of news_analyst", "an issue", "a risk", "No open position."):
        assert text in manager
    assert "needs_another_round" not in manager
    for role in ("technical_analyst", "news_analyst", "critic"):
        assert "Cash:" not in ask.users[role]


def test_saves_the_decision_the_conversation_and_the_token_sums(records: dict) -> None:
    (row,) = records.values()

    assert (row["decision"], row["justification"], row["traded"]) == ("BUY", "decision of the manager", True)
    assert (row["input_tokens"], row["output_tokens"]) == (10_000, 100)
    assert row["prompt_version"] == prompt_version(variant_prompts("parallel"))
    assert sorted(message["agent"] for message in row["conversation"]) == sorted(ROLES)
    assert all(message["round"] == 1 for message in row["conversation"])
    assert row["conversation"][-1]["agent"] == "manager"
    # The time of the whole graph, not the sum of the four calls of one second each.
    assert 0 <= row["seconds"] < 4
