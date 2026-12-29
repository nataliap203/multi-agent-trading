"""The agents of the multi-agent strategies.

Every agent builds its user message from what it is allowed to see, asks the
model once and returns its statement with the tokens used. The function that
asks is a parameter, so tests can answer without the model.
"""

import json
from typing import Protocol

from pydantic import BaseModel

from ma_trading.data.inputs import WeeklyInputs, format_news, format_technical, header
from ma_trading.prompts import format_sections, system_prompt
from ma_trading.schemas import AgentMessage, AnalystReport, CriticReview, Decision, StructuredAnswer


class Ask(Protocol):
    """One model call with a structured answer; llm.ask_structured with its client bound."""

    def __call__[T: BaseModel](self, schema: type[T], system: str, user: str) -> StructuredAnswer[T]: ...


def technical(ask: Ask, inputs: WeeklyInputs) -> AgentMessage:
    user = format_sections({"technical_data": format_technical(inputs)})
    return _statement(ask, "technical_analyst", AnalystReport, user)


def news(ask: Ask, inputs: WeeklyInputs) -> AgentMessage:
    user = format_sections({"news": format_news(inputs)})
    return _statement(ask, "news_analyst", AnalystReport, user)


def critic(ask: Ask, inputs: WeeklyInputs, technical_report: AgentMessage, news_report: AgentMessage) -> AgentMessage:
    # Of the inputs only the company and the date: the critic sees no source data.
    user = _with_header(inputs, _reports(technical_report, news_report))
    return _statement(ask, "critic", CriticReview, user)


def manager(
    ask: Ask,
    inputs: WeeklyInputs,
    technical_report: AgentMessage,
    news_report: AgentMessage,
    review: AgentMessage,
    portfolio_state: str,
) -> AgentMessage:
    # Whether to hold another round is not the manager's concern.
    remarks = {name: review.content[name] for name in ("issues", "risks")}
    sections = {
        **_reports(technical_report, news_report),
        "critic_review": _as_text(remarks),
        "portfolio": portfolio_state,
    }
    return _statement(ask, "manager", Decision, _with_header(inputs, sections))


def _with_header(inputs: WeeklyInputs, sections: dict[str, str]) -> str:
    """Name the company and the date once, in the same words the analysts read them."""
    return f"{header(inputs)}\n\n{format_sections(sections)}"


def _reports(technical_report: AgentMessage, news_report: AgentMessage) -> dict[str, str]:
    return {
        "technical_report": _as_text(technical_report.content),
        "news_report": _as_text(news_report.content),
    }


def _as_text(content: dict) -> str:
    return json.dumps(content, ensure_ascii=False, indent=2)


def _statement(ask: Ask, role: str, schema: type[BaseModel], user: str) -> AgentMessage:
    answer = ask(schema, system_prompt(role), user)
    return AgentMessage(
        agent=role,
        round=1,
        content=answer.parsed.model_dump(mode="json"),
        input_tokens=answer.input_tokens,
        output_tokens=answer.output_tokens,
    )
