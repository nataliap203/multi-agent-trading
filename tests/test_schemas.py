import pytest
from pydantic import ValidationError

from ma_trading.schemas import Action, AnalystReport, CriticReview, Decision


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


REPORT = {"signal": "SELL", "reason": "Downtrend.", "evidence": ["RSI = 32", "price 6% below SMA 50"]}


def test_accepts_an_analyst_report() -> None:
    report = AnalystReport.model_validate(REPORT)

    assert report.signal is Action.SELL
    assert report.evidence == ["RSI = 32", "price 6% below SMA 50"]
    assert AnalystReport.model_validate({**REPORT, "evidence": []}).evidence == []


@pytest.mark.parametrize(
    "answer",
    [
        {**REPORT, "signal": "WAIT"},
        {**REPORT, "reason": ""},
        {**REPORT, "evidence": ["a", "b", "c", "d", "e", "f"]},
        {"signal": "SELL", "reason": "x"},
        {**REPORT, "confidence": 0.9},
    ],
)
def test_rejects_other_analyst_reports(answer: dict) -> None:
    with pytest.raises(ValidationError):
        AnalystReport.model_validate(answer)


def test_accepts_a_critic_review_and_rejects_other_answers() -> None:
    review = {"issues": ["News contradicts the trend"], "risks": [], "needs_another_round": False}

    assert CriticReview.model_validate(review).needs_another_round is False
    for answer in ({"issues": [], "risks": []}, {**review, "needs_another_round": "maybe"}, {**review, "extra": 1}):
        with pytest.raises(ValidationError):
            CriticReview.model_validate(answer)
