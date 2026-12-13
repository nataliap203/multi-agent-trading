from unittest.mock import MagicMock

from ma_trading import baselines


def test_single_agent_makes_one_call_with_its_prompt_and_the_data(monkeypatch) -> None:
    ask = MagicMock()
    monkeypatch.setattr(baselines, "ask_decision", ask)
    monkeypatch.setattr(baselines, "user_message", lambda inputs, state: f"{inputs} | {state}")
    llm = MagicMock()

    answer = baselines.single_agent(llm)("INPUTS", "STATE")  # ty: ignore[invalid-argument-type]

    ask.assert_called_once_with(llm, baselines.system_prompt("single_agent"), "INPUTS | STATE")
    assert answer is ask.return_value
