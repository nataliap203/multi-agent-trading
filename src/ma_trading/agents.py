"""The agents of the multi-agent strategies.

Every agent builds its user message from what it is allowed to see, asks the
model once and returns its statement with the tokens used. In a group chat the
message also carries the shared history, which replaces the separate reports of
the critic and the manager. The function that asks is a parameter, so tests can
answer without the model.
"""

import json
from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel

from ma_trading.data.inputs import WeeklyInputs, format_news, format_technical, header
from ma_trading.prompts import format_sections, system_prompt
from ma_trading.schemas import AgentMessage, AnalystReport, CriticReview, Decision, StructuredAnswer

# The statements made so far in a group chat; None in the parallel strategy, which has no shared history.
History = Sequence[AgentMessage] | None


class Ask(Protocol):
    """One model call with a structured answer; llm.ask_structured with its client bound."""

    def __call__[T: BaseModel](self, schema: type[T], system: str, user: str) -> StructuredAnswer[T]: ...


def technical(ask: Ask, inputs: WeeklyInputs, history: History = None, round_number: int = 1) -> AgentMessage:
    sections = {"technical_data": format_technical(inputs), **_conversation(history)}
    return _statement(ask, "technical_analyst", AnalystReport, format_sections(sections), history, round_number)


def news(ask: Ask, inputs: WeeklyInputs, history: History = None, round_number: int = 1) -> AgentMessage:
    sections = {"news": format_news(inputs), **_conversation(history)}
    return _statement(ask, "news_analyst", AnalystReport, format_sections(sections), history, round_number)


def critic(
    ask: Ask,
    inputs: WeeklyInputs,
    technical_report: AgentMessage,
    news_report: AgentMessage,
    history: History = None,
    round_number: int = 1,
) -> AgentMessage:
    # In a group chat the reports are part of the history, and must not be repeated.
    sections = _reports(technical_report, news_report) if history is None else _conversation(history)
    # Of the inputs only the company and the date: the critic sees no source data.
    return _statement(ask, "critic", CriticReview, _with_header(inputs, sections), history, round_number)


def manager(
    ask: Ask,
    inputs: WeeklyInputs,
    technical_report: AgentMessage,
    news_report: AgentMessage,
    review: AgentMessage,
    portfolio_state: str,
    history: History = None,
    round_number: int = 1,
) -> AgentMessage:
    if history is None:
        said = {**_reports(technical_report, news_report), "critic_review": _as_text(_shared(review))}
    else:
        said = _conversation(history)
    user = _with_header(inputs, {**said, "portfolio": portfolio_state})
    return _statement(ask, "manager", Decision, user, history, round_number)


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


def _shared(message: AgentMessage) -> dict:
    """What others are told of a statement: whether to hold another round only steers the graph."""
    return {name: value for name, value in message.content.items() if name != "needs_another_round"}


def _conversation(history: History) -> dict[str, str]:
    """Render the shared history as a section: who said what, and in which round."""
    if not history:  # outside a group chat, or before anybody has spoken
        return {}
    statements = (f"{message.agent}, round {message.round}:\n{_as_text(_shared(message))}" for message in history)
    return {"conversation": "\n\n".join(statements)}


def _statement(
    ask: Ask,
    role: str,
    schema: type[BaseModel],
    user: str,
    history: History,
    round_number: int,
) -> AgentMessage:
    variant = None if history is None else "group_chat"
    answer = ask(schema, system_prompt(role, variant), user)
    return AgentMessage(
        agent=role,
        round=round_number,
        content=answer.parsed.model_dump(mode="json"),
        input_tokens=answer.input_tokens,
        output_tokens=answer.output_tokens,
        seconds=answer.seconds,
    )
