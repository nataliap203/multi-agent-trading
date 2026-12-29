"""The multi-agent strategies as LangGraph graphs.

Parallel: the two analysts work at the same time without seeing each other, then
the critic reviews both reports and the portfolio manager decides.
"""

import operator
import time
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


class State(TypedDict):
    inputs: WeeklyInputs
    portfolio_state: str
    # The analysts run in parallel threads, so their statements are added, not overwritten.
    messages: Annotated[list[AgentMessage], operator.add]


def _statement_of(state: State, role: str) -> AgentMessage:
    return next(message for message in state["messages"] if message.agent == role)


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
        statements = (_statement_of(state, role) for role in ("technical_analyst", "news_analyst", "critic"))
        return {"messages": [agents.manager(ask, state["inputs"], *statements, state["portfolio_state"])]}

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


def parallel(llm: ChatAnthropic) -> DecisionFunction:
    """Return a decision function that runs the parallel strategy once per decision."""
    graph = parallel_graph(partial(ask_structured, llm))
    settings = model_settings(llm, variant_prompts("parallel"))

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
