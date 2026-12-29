"""Assemble the messages sent to the model from the prompt files of this folder."""

import hashlib
from collections.abc import Sequence
from pathlib import Path

from ma_trading.data.inputs import WeeklyInputs, format_news, format_technical

PROMPTS_DIR = Path(__file__).parent

# Only the roles that choose the action get the rules of common.md.
DECIDING_ROLES = ("single_agent", "manager")

# The roles of every variant that calls a model. Their order is fixed: it decides the prompt version.
TEAM_ROLES = ("technical_analyst", "news_analyst", "critic", "manager")
VARIANT_ROLES = {
    "single_agent": ("single_agent",),
    # Both strategies use the same role files; the group chat adds group_chat.md to each.
    "parallel": TEAM_ROLES,
    "group_chat": TEAM_ROLES,
}


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def system_prompt(role: str, variant: str | None = None) -> str:
    """Return the instructions of a role in a variant.

    The role file comes first, then the decision rules if the role decides, then
    what only the organisation of the variant calls for.
    """
    names = [role]
    if role in DECIDING_ROLES:
        names.append("common")
    if variant == "group_chat":
        names.append("group_chat")
    return "\n\n".join(load_prompt(name) for name in names)


def variant_prompts(variant: str) -> list[str]:
    """Return the system prompts of all agents of a variant, in a fixed order."""
    return [system_prompt(role, variant) for role in VARIANT_ROLES[variant]]


def prompt_version(prompts: Sequence[str]) -> str:
    """Return a fingerprint of the prompts, so that no change of any of them goes unnoticed.

    For a single prompt it is the fingerprint of its text.
    """
    return hashlib.sha256("\0".join(prompts).encode("utf-8")).hexdigest()[:12]


def user_message(inputs: WeeklyInputs, portfolio_state: str) -> str:
    """Return the three data sections of one decision."""
    return format_sections(
        {
            "technical_data": format_technical(inputs),
            "news": format_news(inputs),
            "portfolio": portfolio_state,
        }
    )


def format_sections(sections: dict[str, str]) -> str:
    """Wrap every text in tags with its name, as the instructions of the roles refer to them."""
    return "\n\n".join(f"<{name}>\n{text}\n</{name}>" for name, text in sections.items())
