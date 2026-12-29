"""The request and the handling of answers, without any network traffic.

The real ChatAnthropic is used with a fake key, and its HTTP client is replaced
by a mock, so no test can reach the API or cost money.
"""

from unittest.mock import MagicMock

import pytest
from anthropic.types import Message
from langchain_anthropic import ChatAnthropic

from ma_trading.config import EFFORT, MAX_TOKENS, MODEL, TRANSACTION_COST
from ma_trading.llm import InvalidAnswerError, ask_decision, ask_structured, create_llm
from ma_trading.prompts import system_prompt
from ma_trading.schemas import Action, AnalystReport

VALID = '{"action": "BUY", "justification": "The trend is up. The news is good."}'
INVALID = '{"action": "WAIT", "justification": "x"}'


def reply(text: str, input_tokens: int = 1000, output_tokens: int = 200, stop_reason: str = "end_turn") -> Message:
    return Message.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "text", "text": text},
            ],
            "stop_reason": stop_reason,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        }
    )


@pytest.fixture
def client() -> MagicMock:
    """Stands in for the HTTP client of the model."""
    return MagicMock()


@pytest.fixture
def llm(client: MagicMock) -> ChatAnthropic:
    # conftest.py has already replaced the API key with a fake one.
    model = create_llm()
    model.__dict__["_client"] = client
    return model


def answer_with(client: MagicMock, *replies: Message) -> MagicMock:
    create = client.messages.with_raw_response.create
    create.side_effect = [MagicMock(parse=MagicMock(return_value=message)) for message in replies]
    return create


def test_request_uses_the_chosen_settings(llm: ChatAnthropic, client: MagicMock) -> None:
    create = answer_with(client, reply(VALID))

    ask_decision(llm, "SYSTEM", "USER")

    request = create.call_args.kwargs
    assert request["model"] == MODEL == "claude-haiku-5-5"
    assert request["max_tokens"] == MAX_TOKENS == 4000
    assert request["output_config"]["effort"] == EFFORT == "low"
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert not {"temperature", "top_p", "top_k"} & request.keys()
    assert request["system"] == "SYSTEM"
    assert request["messages"] == [{"role": "user", "content": "USER"}]


def test_returns_decision_tokens_time_and_setup(llm: ChatAnthropic, client: MagicMock) -> None:
    answer_with(client, reply(VALID, 1500, 300))

    answer = ask_decision(llm, "SYSTEM", "USER")

    assert answer.decision.action is Action.BUY
    assert (answer.input_tokens, answer.output_tokens) == (1500, 300)
    assert answer.seconds >= 0
    assert (answer.settings.model, answer.settings.effort) == (MODEL, EFFORT)
    assert len(answer.settings.prompt_version) == 12
    answer_with(client, reply(VALID))
    other = ask_decision(llm, "OTHER SYSTEM", "USER")
    assert other.settings.prompt_version != answer.settings.prompt_version


def test_asks_once_more_and_counts_both_attempts(llm: ChatAnthropic, client: MagicMock) -> None:
    create = answer_with(client, reply(INVALID, 1000, 100), reply(VALID, 1000, 150))

    answer = ask_decision(llm, "SYSTEM", "USER")

    assert create.call_count == 2
    assert (answer.input_tokens, answer.output_tokens) == (2000, 250)


@pytest.mark.parametrize(("text", "stop_reason"), [(INVALID, "end_turn"), ('{"action": "BU', "max_tokens")])
def test_stops_after_the_second_invalid_answer(
    llm: ChatAnthropic, client: MagicMock, text: str, stop_reason: str
) -> None:
    bad = reply(text, stop_reason=stop_reason)
    create = answer_with(client, bad, bad, reply(VALID))

    with pytest.raises(InvalidAnswerError, match=f"{stop_reason}, tokens used: 2000 input, 400 output"):
        ask_decision(llm, "SYSTEM", "USER")
    assert create.call_count == 2


REPORT = '{"signal": "SELL", "reason": "Downtrend.", "evidence": ["RSI = 32"]}'
TOO_MUCH_EVIDENCE = '{"signal": "SELL", "reason": "x", "evidence": ["a", "b", "c", "d", "e", "f"]}'


def test_ask_structured_returns_the_parsed_answer_in_the_requested_format(
    llm: ChatAnthropic, client: MagicMock
) -> None:
    create = answer_with(client, reply(REPORT, 1200, 150))

    answer = ask_structured(llm, AnalystReport, "SYSTEM", "USER")

    assert answer.parsed == AnalystReport(signal=Action.SELL, reason="Downtrend.", evidence=["RSI = 32"])
    assert (answer.input_tokens, answer.output_tokens) == (1200, 150)
    assert answer.seconds >= 0
    assert create.call_args.kwargs["output_config"]["format"]["type"] == "json_schema"


def test_ask_structured_asks_once_more_and_counts_both_attempts(llm: ChatAnthropic, client: MagicMock) -> None:
    create = answer_with(client, reply(TOO_MUCH_EVIDENCE, 1000, 100), reply(REPORT, 1000, 150))

    answer = ask_structured(llm, AnalystReport, "SYSTEM", "USER")

    assert (answer.input_tokens, answer.output_tokens) == (2000, 250)
    assert create.call_count == 2


def test_ask_structured_stops_after_the_second_invalid_answer(llm: ChatAnthropic, client: MagicMock) -> None:
    bad = reply(TOO_MUCH_EVIDENCE)
    create = answer_with(client, bad, bad, reply(REPORT))
    with pytest.raises(InvalidAnswerError, match="no valid AnalystReport after 2 attempts"):
        ask_structured(llm, AnalystReport, "SYSTEM", "USER")
    assert create.call_count == 2


def test_prompt_states_the_transaction_cost_of_the_backtest() -> None:
    assert f"costs {TRANSACTION_COST:.1%} of the transaction value" in system_prompt("single_agent")
