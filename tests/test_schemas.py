import pytest
from pydantic import ValidationError

from ma_trading.schemas import Action, Decision


def test_accepts_an_answer_in_json() -> None:
    decision = Decision.model_validate_json('{"action": "SELL", "justification": "Trend is down. RSI is high."}')

    assert decision.action is Action.SELL


@pytest.mark.parametrize(
    "answer",
    [
        {"action": "WAIT", "justification": "x"},
        {"action": "buy", "justification": "x"},
        {"action": "BUY"},
        {"action": "BUY", "justification": ""},
        {"action": "BUY", "justification": "x", "confidence": 0.9},
    ],
)
def test_rejects_other_answers(answer: dict) -> None:
    with pytest.raises(ValidationError):
        Decision.model_validate(answer)


def test_json_schema_sent_to_the_model() -> None:
    schema = Decision.model_json_schema()

    assert schema["required"] == ["action", "justification"]
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["Action"]["enum"] == ["BUY", "HOLD", "SELL"]
