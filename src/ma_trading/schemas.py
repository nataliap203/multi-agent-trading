"""Formats of the agents' answers and of what a model call returns."""

from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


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


@dataclass(frozen=True)
class ModelSettings:
    """What, besides its input, determines the answers of a variant that calls a model."""

    model: str
    effort: str
    prompt_version: str  # fingerprint of the system prompt


@dataclass(frozen=True)
class ModelAnswer:
    """A decision made by a language model, with what is needed to report and reproduce it."""

    decision: Decision
    input_tokens: int  # summed over all attempts
    output_tokens: int  # summed over all attempts, thinking included
    seconds: float  # wall-clock time of all attempts
    settings: ModelSettings
