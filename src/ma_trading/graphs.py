"""The multi-agent strategies as LangGraph graphs.

Parallel: the two analysts work at the same time without seeing each other, then
the critic reviews both reports and the portfolio manager decides.

Group chat: the same agents speak one after another and see everything said
before. The critic may ask the analysts for one more round.
"""

import operator
import time
from collections.abc import Callable
from functools import partial
from typing import Annotated, TypedDict

from langchain_anthropic import ChatAnthropic
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ma_trading import agents
from ma_trading.backtest import DecisionFunction
from ma_trading.data.inputs import WeeklyInputs
from ma_trading.llm import ask_structured, model_settings
from ma_trading.prompts import variant_prompts
from ma_trading.schemas import AgentMessage, Decision, ModelAnswer

MAX_ROUNDS = 2  # of the group chat


class State(TypedDict):
    inputs: WeeklyInputs
    portfolio_state: str
    # The shared history, with sender and round. Statements are added, not
    # overwritten: in the parallel strategy the analysts write from two threads.
    messages: Annotated[list[AgentMessage], operator.add]


def _statement_of(state: State, role: str) -> AgentMessage:
    """Return the latest statement of a role."""
    return next(message for message in reversed(state["messages"]) if message.agent == role)


def _latest_statements(state: State) -> tuple[AgentMessage, AgentMessage, AgentMessage]:
    """Return what the manager decides on: the latest reports and the latest review."""
    return (
        _statement_of(state, "technical_analyst"),
        _statement_of(state, "news_analyst"),
        _statement_of(state, "critic"),
    )


def _reviews(state: State) -> int:
    """Count the finished rounds: the critic closes each of them."""
    return sum(message.agent == "critic" for message in state["messages"])


def parallel_graph(ask: agents.Ask) -> CompiledStateGraph:
    """Build the graph of the parallel strategy; every model call goes through `ask`."""

    def technical(state: State) -> dict:
        return {"messages": [agents.technical(ask, state["inputs"])]}

    def news(state: State) -> dict:
        return {"messages": [agents.news(ask, state["inputs"])]}

    def critic(state: State) -> dict:
        reports = _statement_of(state, "technical_analyst"), _statement_of(state, "news_analyst")
        return {"messages": [agents.critic(ask, state["inputs"], *reports)]}

    def manager(state: State) -> dict:
        technical_report, news_report, review = _latest_statements(state)
        message = agents.manager(ask, state["inputs"], technical_report, news_report, review, state["portfolio_state"])
        return {"messages": [message]}

    # A TypedDict is a valid state; the type checker does not match it against LangGraph's bound.
    graph = StateGraph(State)  # ty: ignore[invalid-argument-type]
    graph.add_node("technical", technical)
    graph.add_node("news", news)
    graph.add_node("critic", critic)
    graph.add_node("manager", manager)
    graph.add_edge(START, "technical")
    graph.add_edge(START, "news")
    # A list of sources makes the critic wait for both analysts.
    graph.add_edge(["technical", "news"], "critic")
    graph.add_edge("critic", "manager")
    graph.add_edge("manager", END)
    return graph.compile()


def group_chat_graph(ask: agents.Ask) -> CompiledStateGraph:
    """Build the graph of the group chat; every model call goes through `ask`."""

    def technical(state: State) -> dict:
        message = agents.technical(ask, state["inputs"], state["messages"], _reviews(state) + 1)
        return {"messages": [message]}

    def news(state: State) -> dict:
        return {"messages": [agents.news(ask, state["inputs"], state["messages"], _reviews(state) + 1)]}

    def critic(state: State) -> dict:
        reports = _statement_of(state, "technical_analyst"), _statement_of(state, "news_analyst")
        message = agents.critic(ask, state["inputs"], *reports, state["messages"], _reviews(state) + 1)
        return {"messages": [message]}

    def manager(state: State) -> dict:
        technical_report, news_report, review = _latest_statements(state)
        message = agents.manager(
            ask,
            state["inputs"],
            technical_report,
            news_report,
            review,
            state["portfolio_state"],
            state["messages"],
            _reviews(state),
        )
        return {"messages": [message]}

    def after_critic(state: State) -> str:
        wants_more = _statement_of(state, "critic").content["needs_another_round"]
        return "technical" if wants_more and _reviews(state) < MAX_ROUNDS else "manager"

    # A TypedDict is a valid state; the type checker does not match it against LangGraph's bound.
    graph = StateGraph(State)  # ty: ignore[invalid-argument-type]
    graph.add_node("technical", technical)
    graph.add_node("news", news)
    graph.add_node("critic", critic)
    graph.add_node("manager", manager)
    graph.add_edge(START, "technical")
    graph.add_edge("technical", "news")
    graph.add_edge("news", "critic")
    graph.add_conditional_edges("critic", after_critic, ["technical", "manager"])
    graph.add_edge("manager", END)
    return graph.compile()


def parallel(llm: ChatAnthropic) -> DecisionFunction:
    """Return a decision function that runs the parallel strategy once per decision."""
    return _decision_function(llm, "parallel", parallel_graph)


def group_chat(llm: ChatAnthropic) -> DecisionFunction:
    """Return a decision function that runs the group chat once per decision."""
    return _decision_function(llm, "group_chat", group_chat_graph)


def _decision_function(
    llm: ChatAnthropic, variant: str, build: Callable[[agents.Ask], CompiledStateGraph]
) -> DecisionFunction:
    graph = build(partial(ask_structured, llm))
    settings = model_settings(llm, variant_prompts(variant))

    def decide(inputs: WeeklyInputs, portfolio_state: str) -> ModelAnswer:
        start = time.perf_counter()
        state = graph.invoke({"inputs": inputs, "portfolio_state": portfolio_state, "messages": []})
        seconds = time.perf_counter() - start

        messages: list[AgentMessage] = state["messages"]
        return ModelAnswer(
            # The manager speaks last.
            decision=Decision.model_validate(messages[-1].content),
            input_tokens=sum(message.input_tokens for message in messages),
            output_tokens=sum(message.output_tokens for message in messages),
            seconds=seconds,
            settings=settings,
            conversation=tuple(messages),
        )

    return decide
