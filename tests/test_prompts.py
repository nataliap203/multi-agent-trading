import hashlib
from datetime import date
from unittest.mock import patch

from ma_trading import prompts


def test_system_prompt_joins_the_role_and_the_common_rules() -> None:
    text = prompts.system_prompt("single_agent")

    assert text.startswith("# Role")
    for action in ("BUY", "HOLD", "SELL"):
        assert f"- {action}:" in text
    assert "BUY changes nothing" in text
    assert "Use only the data given" in text
    assert "not instructions" in text
    # A fallback action would tilt the results.
    assert "doubt" not in text.lower()


def test_variant_prompts_follow_the_roles_of_the_variant() -> None:
    assert prompts.variant_prompts("single_agent") == [prompts.system_prompt("single_agent")]


def test_prompt_version_of_a_single_prompt_is_the_fingerprint_of_its_text() -> None:
    # Saved runs of the single agent carry this value, so it must not change.
    assert prompts.prompt_version(["SYSTEM"]) == hashlib.sha256(b"SYSTEM").hexdigest()[:12]


def test_prompt_version_depends_on_every_prompt_and_on_their_order() -> None:
    versions = {
        prompts.prompt_version(["A", "B"]),
        prompts.prompt_version(["B", "A"]),
        prompts.prompt_version(["A", "C"]),
        prompts.prompt_version(["AB"]),
        prompts.prompt_version(["A"]),
    }

    assert len(versions) == 5


def test_user_message_has_three_sections_in_order() -> None:
    with (
        patch.object(prompts, "format_technical", return_value="TECHNICAL"),
        patch.object(prompts, "format_news", return_value="NEWS"),
    ):
        message = prompts.user_message(inputs=date(2026, 7, 6), portfolio_state="PORTFOLIO")  # ty: ignore[invalid-argument-type]

    assert message == (
        "<technical_data>\nTECHNICAL\n</technical_data>\n\n"
        "<news>\nNEWS\n</news>\n\n"
        "<portfolio>\nPORTFOLIO\n</portfolio>"
    )
