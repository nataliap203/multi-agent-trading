"""Call the language model and measure what the call cost."""

import hashlib
import time
from typing import Any, cast

from langchain_anthropic import ChatAnthropic

from ma_trading.config import EFFORT, MAX_TOKENS, MODEL
from ma_trading.schemas import Decision, ModelAnswer, ModelSettings

MAX_ATTEMPTS = 2  # an invalid answer is asked for once more


class InvalidAnswerError(RuntimeError):
    """The model did not give a valid answer; the run must stop rather than assume one."""


def create_llm() -> ChatAnthropic:
    """Create the model client. It reads ANTHROPIC_API_KEY from the environment."""
    return ChatAnthropic(model=MODEL, effort=EFFORT, max_tokens=MAX_TOKENS)


def model_settings(llm: ChatAnthropic, system: str) -> ModelSettings:
    """Describe the calls made with this client and system prompt, as saved with every decision."""
    return ModelSettings(
        model=llm.model,
        effort=str(llm.reasoning_effort),
        # Derived from the text, so that no change of a prompt goes unnoticed.
        prompt_version=hashlib.sha256(system.encode("utf-8")).hexdigest()[:12],
    )


def ask_decision(llm: ChatAnthropic, system: str, user: str) -> ModelAnswer:
    """Ask for one decision. Every call of this function may cost money.

    Network errors and overload are retried by the client itself; here only an
    answer that does not fit the schema is asked for again.
    """
    structured = llm.with_structured_output(Decision, method="json_schema", include_raw=True)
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
            return ModelAnswer(
                decision=response["parsed"],
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                seconds=time.perf_counter() - start,
                settings=model_settings(llm, system),
            )

    stop_reason = response["raw"].response_metadata.get("stop_reason")
    raise InvalidAnswerError(
        f"no valid decision after {MAX_ATTEMPTS} attempts (stop reason: {stop_reason}, "
        f"tokens used: {input_tokens} input, {output_tokens} output): {response['parsing_error']}"
    )
