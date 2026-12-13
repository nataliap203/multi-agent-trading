from datetime import date
from unittest.mock import MagicMock

import pytest

from ma_trading.data import show_inputs

SESSIONS = [date(2026, 6, 29), date(2026, 7, 6), date(2026, 7, 13), date(2026, 7, 20), date(2026, 7, 27)]


@pytest.fixture
def build(monkeypatch) -> MagicMock:
    build_mock = MagicMock()
    monkeypatch.setattr(show_inputs, "load_sessions", lambda: SESSIONS)
    monkeypatch.setattr(show_inputs, "build_inputs", build_mock)
    monkeypatch.setattr(show_inputs, "format_technical", lambda inputs: "TECHNICAL")
    monkeypatch.setattr(show_inputs, "format_news", lambda inputs: "NEWS")
    return build_mock


def test_prints_both_texts_with_the_previous_decision_date(build, capsys) -> None:
    show_inputs.main(["dhi", "2026-07-13"])

    build.assert_called_once_with("DHI", date(2026, 7, 6), date(2026, 7, 13))
    assert capsys.readouterr().out == "TECHNICAL\n\nNEWS\n"


def test_suggests_dates_when_it_is_not_a_decision_day(build, capsys) -> None:
    with pytest.raises(SystemExit):
        show_inputs.main(["DHI", "2026-07-15"])

    assert "nearest ones are: 2026-07-06, 2026-07-13, 2026-07-20" in capsys.readouterr().err
    build.assert_not_called()


@pytest.mark.parametrize("argv", [["TSLA", "2026-07-13"], ["DHI", "13.07.2026"], ["DHI"]])
def test_rejects_wrong_arguments(build, argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        show_inputs.main(argv)

    build.assert_not_called()
