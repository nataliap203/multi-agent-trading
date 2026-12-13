"""Assemble the messages sent to the model from the prompt files of this folder."""

from pathlib import Path

from ma_trading.data.inputs import WeeklyInputs, format_news, format_technical

PROMPTS_DIR = Path(__file__).parent


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def system_prompt(role: str) -> str:
    """Return the instructions of a role followed by the decision rules shared by all who decide."""
    return f"{load_prompt(role)}\n\n{load_prompt('common')}"


def user_message(inputs: WeeklyInputs, portfolio_state: str) -> str:
    """Return the three data sections of one decision."""
    sections = {
        "technical_data": format_technical(inputs),
        "news": format_news(inputs),
        "portfolio": portfolio_state,
    }
    return "\n\n".join(f"<{name}>\n{text}\n</{name}>" for name, text in sections.items())
