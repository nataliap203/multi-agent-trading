"""Pydantic models that define the format of the agents' answers."""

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
