import json
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from ma_trading.config import COMPANIES
from ma_trading.data.news import MAX_ATTEMPTS, REQUEST_PAUSE, download, fetch_day, fetch_news

DAY = date(2026, 1, 5)


def response(items: list[dict] | None = None, status: int = 200) -> requests.Response:
    result = requests.Response()
    result.status_code = status
    result._content = json.dumps(items or []).encode()
    return result


def item(news_id: int, timestamp: int = 0) -> dict:
    return {"id": news_id, "datetime": timestamp, "headline": f"News {news_id}"}


def session_returning(*responses) -> MagicMock:
    session = MagicMock()
    session.get.side_effect = responses
    return session


def test_fetch_news_asks_day_by_day_and_pauses() -> None:
    session = session_returning(response(), response(), response())
    sleep = MagicMock()

    fetch_news(session, "AAPL", date(2025, 12, 31), date(2026, 1, 2), sleep)

    params = [call.kwargs["params"] for call in session.get.call_args_list]
    assert [(p["from"], p["to"]) for p in params] == [
        ("2025-12-31", "2025-12-31"),
        ("2026-01-01", "2026-01-01"),
        ("2026-01-02", "2026-01-02"),
    ]
    assert [call.args[0] for call in sleep.call_args_list] == [REQUEST_PAUSE] * 3


def test_fetch_news_removes_duplicates_and_sorts() -> None:
    session = session_returning(response([item(2, 200), item(1, 100)]), response([item(2, 200), item(3, 50)]))

    news = fetch_news(session, "AAPL", DAY, date(2026, 1, 6), MagicMock())

    assert [n["id"] for n in news] == [3, 1, 2]


def test_fetch_day_waits_and_retries_after_429() -> None:
    session = session_returning(response(status=429), response(status=429), response([item(1)]))
    sleep = MagicMock()

    assert fetch_day(session, "AAPL", DAY, sleep) == [item(1)]
    assert [call.args[0] for call in sleep.call_args_list] == [30.0, 60.0]


@pytest.mark.parametrize("failure", [response(status=503), requests.ConnectionError(), requests.Timeout()])
def test_fetch_day_retries_temporary_failures(failure) -> None:
    session = session_returning(failure, response([item(1)]))

    assert fetch_day(session, "AAPL", DAY, MagicMock()) == [item(1)]


def test_fetch_day_gives_up_eventually() -> None:
    session = session_returning(*[response(status=429)] * MAX_ATTEMPTS)

    with pytest.raises(RuntimeError, match="429"):
        fetch_day(session, "AAPL", DAY, MagicMock())


def test_fetch_day_does_not_retry_a_wrong_key() -> None:
    session = session_returning(response(status=401))

    with pytest.raises(requests.HTTPError):
        fetch_day(session, "AAPL", DAY, MagicMock())
    assert session.get.call_count == 1


def test_download_writes_one_file_per_company_and_skips_existing(tmp_path: Path) -> None:
    (tmp_path / "AAPL.json").write_text("[]")
    session = MagicMock()
    session.get.return_value = response([item(1)])

    download(session, tmp_path, DAY, DAY, MagicMock())

    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"{t}.json" for t in COMPANIES)
    assert session.get.call_count == len(COMPANIES) - 1
    assert (tmp_path / "AAPL.json").read_text() == "[]"
    assert json.loads((tmp_path / "JPM.json").read_text()) == [item(1)]
