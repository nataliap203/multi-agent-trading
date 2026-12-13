"""The single agent in the backtest with a fake function in place of the model.

Everything between the backtest and the HTTP request is real: the prompts, the
parsing and the retry. conftest.py also fakes the API key and blocks the network.
"""

from collections.abc import Callable
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ma_trading.backtest import BacktestResult, run_backtest
from ma_trading.baselines import single_agent
from ma_trading.config import COMPANIES
from ma_trading.llm import create_llm
from tests.test_backtest import PAIRS, read
from tests.test_llm import INVALID, VALID, reply

DECISIONS = len(PAIRS) * len(COMPANIES)


class FakeModel:
    """Answers every request and remembers it."""

    def __init__(self, answer: Callable[[int], str] = lambda number: VALID) -> None:
        self.requests: list[dict] = []
        self.answer = answer  # text of the answer to the request with this number

    def __call__(self, **request) -> MagicMock:
        text = self.answer(len(self.requests))
        self.requests.append(request)
        return MagicMock(parse=MagicMock(return_value=reply(text, input_tokens=1000, output_tokens=200)))


def run(model: FakeModel, data: Path, path: Path) -> BacktestResult:
    llm = create_llm()
    client = MagicMock()
    client.messages.with_raw_response.create.side_effect = model
    llm.__dict__["_client"] = client
    return run_backtest(single_agent(llm), path, PAIRS, prices_dir=data, news_dir=data)


def test_every_request_has_all_three_sections(data: Path) -> None:
    model = FakeModel()

    run(model, data, data / "out.jsonl")

    assert len(model.requests) == DECISIONS
    for request in model.requests:
        assert request["system"].startswith("# Role")
        (message,) = request["messages"]
        for section in ("technical_data", "news", "portfolio"):
            assert f"<{section}>\n" in message["content"]
            assert f"\n</{section}>" in message["content"]
    first = model.requests[0]["messages"][0]["content"]
    assert "Company: Apple (AAPL), decision date: 2026-07-06" in first
    assert "Last close:" in first
    assert "no news" in first
    assert "Cash: 20000.00 USD" in first


def test_tokens_and_time_are_saved(data: Path) -> None:
    path = data / "out.jsonl"

    run(FakeModel(), data, path)

    rows = read(path)
    assert len(rows) == DECISIONS
    for row in rows:
        assert (row["input_tokens"], row["output_tokens"]) == (1000, 200)
        assert row["seconds"] > 0
        assert (row["model"], row["effort"]) == ("claude-haiku-5-5", "low")


def test_invalid_answer_is_asked_again_and_counted(data: Path) -> None:
    path = data / "out.jsonl"
    model = FakeModel(lambda number: INVALID if number == 0 else VALID)

    run(model, data, path)

    assert len(model.requests) == DECISIONS + 1
    first, second = read(path)[:2]
    assert (first["decision"], first["input_tokens"], first["output_tokens"]) == ("BUY", 2000, 400)
    assert (second["input_tokens"], second["output_tokens"]) == (1000, 200)


def test_resuming_does_not_call_the_model_for_saved_decisions(data: Path) -> None:
    path = data / "out.jsonl"

    def stop_at_the_eighth(number: int) -> str:
        if number == 7:
            raise KeyboardInterrupt
        return VALID

    with pytest.raises(KeyboardInterrupt):
        run(FakeModel(stop_at_the_eighth), data, path)
    assert len(read(path)) == 7

    resumed = FakeModel()
    run(resumed, data, path)
    finished = FakeModel()
    run(finished, data, path)

    assert len(resumed.requests) == DECISIONS - 7
    assert finished.requests == []
    assert [(row["date"], row["ticker"]) for row in read(path)] == [
        (day.isoformat(), ticker) for _, day in PAIRS for ticker in COMPANIES
    ]
    assert read(path)[-1]["date"] == date(2026, 7, 13).isoformat()
