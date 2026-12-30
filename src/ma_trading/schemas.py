"""Formats of the agents' answers and of what a model call returns."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_EVIDENCE = 5


class Action(StrEnum):
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"


class Decision(BaseModel):
    """The weekly decision for one company."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Action = Field(description="BUY, HOLD or SELL.")
    # The sentence count is requested, not validated: splitting text with prices into sentences is unreliable.
    justification: str = Field(min_length=1, description="The reasons for the action, in 2 to 4 sentences.")


class AnalystReport(BaseModel):
    """The signal of an analyst, with the information it rests on."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    signal: Action = Field(description="BUY, HOLD or SELL.")
    reason: str = Field(min_length=1, description="The reasons for the signal.")
    evidence: list[str] = Field(description="Up to 5 key facts from the data on which the signal rests.")

    # The API does not enforce a length limit, so a sixth item must not stop a run: it is dropped.
    @field_validator("evidence")
    @classmethod
    def keep_five(cls, evidence: list[str]) -> list[str]:
        return evidence[:MAX_EVIDENCE]


class CriticReview(BaseModel):
    """The critic's assessment of the analysts' reports."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    issues: list[str] = Field(description="Contradictions and weak points in the arguments.")
    risks: list[str] = Field(description="The risks that were identified.")
    needs_another_round: bool = Field(description="Whether the analysts should answer once more.")


@dataclass(frozen=True)
class StructuredAnswer[T: BaseModel]:
    """What one model call returns: the parsed answer and what the call cost."""

    parsed: T
    input_tokens: int  # summed over all attempts
    output_tokens: int  # summed over all attempts, thinking included
    seconds: float  # wall-clock time of all attempts


@dataclass(frozen=True)
class ModelSettings:
    """What, besides its input, determines the answers of a variant that calls a model."""

    model: str
    effort: str
    prompt_version: str  # fingerprint of all prompts of the variant


@dataclass(frozen=True)
class AgentMessage:
    """One statement of an agent in the conversation that led to a decision."""

    agent: str
    round: int
    content: dict[str, Any]  # the agent's answer
    input_tokens: int
    output_tokens: int
    seconds: float | None = None  # time of this answer; None in records saved without it


@dataclass(frozen=True)
class ModelAnswer:
    """A decision made by a language model, with what is needed to report and reproduce it."""

    decision: Decision
    input_tokens: int  # summed over all attempts, and over all agents
    output_tokens: int  # summed over all attempts, and over all agents, thinking included
    seconds: float  # wall-clock time of all attempts
    settings: ModelSettings
    conversation: tuple[AgentMessage, ...] | None = None  # only for variants with more than one agent
