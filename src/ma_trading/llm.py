"""Call the language model and measure what the call cost."""

import time
from collections.abc import Sequence
from typing import Any, cast

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

from ma_trading.config import EFFORT, MAX_TOKENS, MODEL
from ma_trading.prompts import prompt_version
from ma_trading.schemas import Decision, ModelAnswer, ModelSettings, StructuredAnswer

MAX_ATTEMPTS = 2  # an invalid answer is asked for once more


class InvalidAnswerError(RuntimeError):
    """The model did not give a valid answer; the run must stop rather than assume one."""


def create_llm() -> ChatAnthropic:
    """Create the model client. It reads ANTHROPIC_API_KEY from the environment."""
    return ChatAnthropic(model=MODEL, effort=EFFORT, max_tokens=MAX_TOKENS)


def model_settings(llm: ChatAnthropic, prompts: Sequence[str]) -> ModelSettings:
    """Describe the calls made with this client and these system prompts, as saved with every decision."""
    return ModelSettings(model=llm.model, effort=str(llm.reasoning_effort), prompt_version=prompt_version(prompts))


def ask_structured[T: BaseModel](llm: ChatAnthropic, schema: type[T], system: str, user: str) -> StructuredAnswer[T]:
    """Ask for one answer in the format of `schema`. Every call of this function may cost money.

    Network errors and overload are retried by the client itself; here only an
    answer that does not fit the schema is asked for again.
    """
    structured = llm.with_structured_output(schema, method="json_schema", include_raw=True)
    messages = [("system", system), ("human", user)]
    input_tokens = output_tokens = 0
    start = time.perf_counter()

    for _attempt in range(MAX_ATTEMPTS):
        # With include_raw the result is a dict: raw, parsed and parsing_error.
        response = cast(dict[str, Any], structured.invoke(messages))
        usage = response["raw"].usage_metadata
        input_tokens += usage["input_tokens"]
        output_tokens += usage["output_tokens"]

        if response["parsing_error"] is None and response["parsed"] is not None:
            return StructuredAnswer(
                parsed=response["parsed"],
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                seconds=time.perf_counter() - start,
            )

    stop_reason = response["raw"].response_metadata.get("stop_reason")
    raise InvalidAnswerError(
        f"no valid {schema.__name__} after {MAX_ATTEMPTS} attempts (stop reason: {stop_reason}, "
        f"tokens used: {input_tokens} input, {output_tokens} output): {response['parsing_error']}"
    )


def ask_decision(llm: ChatAnthropic, system: str, user: str) -> ModelAnswer:
    """Ask for one decision, as the single agent does. Every call of this function may cost money."""
    answer = ask_structured(llm, Decision, system, user)
    return ModelAnswer(
        decision=answer.parsed,
        input_tokens=answer.input_tokens,
        output_tokens=answer.output_tokens,
        seconds=answer.seconds,
        settings=model_settings(llm, [system]),
    )
