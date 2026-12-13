from datetime import UTC, date, datetime

import pytest

from ma_trading.data.selection import format_news, mentions_company, published_at, select_news

PREVIOUS = date(2026, 7, 6)
DECISION = date(2026, 7, 13)


def item(news_id: int, utc: str, headline: str = "", summary: str = "") -> dict:
    timestamp = int(datetime.fromisoformat(utc).replace(tzinfo=UTC).timestamp())
    return {"id": news_id, "datetime": timestamp, "headline": headline or f"Apple news {news_id}", "summary": summary}


def selected_ids(news: list[dict], **kwargs) -> list[int]:
    return [n["id"] for n in select_news(news, "AAPL", PREVIOUS, DECISION, **kwargs)]


@pytest.mark.parametrize(
    ("ticker", "text"),
    [
        ("AAPL", "Apple's sales rise"),
        ("JPM", "JPMorganChase raises dividend"),
        ("XOM", "ExxonMobil expands"),
        ("DHI", "DR Horton beats estimates"),
        ("DHI", "Shares of D.R. Horton fall"),
        ("JNJ", "Johnson &amp; Johnson settles"),
        ("AAPL", "APPLE hits a record"),
        ("AAPL", "Big tech (NASDAQ:AAPL) rallies"),
        ("JPM", "J.P. Morgan upgrades Tesla"),
        ("JPM", "Jp Morgan outlook"),
        ("JPM", "$JPM climbs"),
        ("XOM", "EXXONMOBIL expands"),
        ("XOM", "XOM's dividend"),
        ("DHI", "Why DHI fell"),
        ("JNJ", "J&J settles"),
        ("JNJ", "J&amp;J's new drug"),
        ("JNJ", "JNJ: earnings preview"),
    ],
)
def test_mentions_company(ticker: str, text: str) -> None:
    assert mentions_company({"headline": text}, ticker)
    assert mentions_company({"headline": "Markets", "summary": text}, ticker)


@pytest.mark.parametrize(
    ("ticker", "text"),
    [
        ("AAPL", "Snapple sales"),
        ("AAPL", "Applebee's closes"),
        ("AAPL", "Pineapple prices"),
        ("AAPL", "Markets today"),
        ("AAPL", "aapl in lowercase"),
        ("JPM", "JPMX fund"),
        ("DHI", "DHIL reports"),
        ("DHI", "Adhi Karya wins a contract"),
        ("XOM", "XOMA shares jump"),
        ("JNJ", "R&J Jewellers"),
        ("JNJ", "J&Joy opens"),
    ],
)
def test_does_not_mention_company(ticker: str, text: str) -> None:
    assert not mentions_company({"headline": text}, ticker)


@pytest.mark.parametrize(
    ("utc", "new_york"),
    [("2026-07-13T13:00:00", "2026-07-13T09:00:00-04:00"), ("2026-01-12T14:00:00", "2026-01-12T09:00:00-05:00")],
)
def test_published_at_handles_daylight_saving_time(utc: str, new_york: str) -> None:
    assert published_at(item(1, utc)).isoformat() == new_york


def test_window_excludes_previous_and_includes_current_decision_time() -> None:
    news = [
        item(1, "2026-07-06T13:00:00"),  # 9:00, already available for the previous decision
        item(2, "2026-07-06T13:00:01"),
        item(3, "2026-07-13T13:00:00"),  # 9:00 on the decision day
        item(4, "2026-07-13T13:00:01"),  # the future
    ]

    assert selected_ids(news) == [2, 3]


def test_takes_one_news_per_day_before_second_ones() -> None:
    # Three news on each of 7 days; id = 10 * day + order within the day.
    news = [item(10 * day + n, f"2026-07-{day:02d}T1{n}:00:00") for day in range(7, 14) for n in range(3)]

    ids = selected_ids(news)

    # The newest of all 7 days, then the second newest of the 3 latest days.
    assert ids == [72, 82, 92, 102, 111, 112, 121, 122, 131, 132]


def test_day_ends_at_nine_in_new_york() -> None:
    news = [
        item(1, "2026-07-07T12:00:00"),
        item(2, "2026-07-07T13:00:00"),  # 9:00, still the day ending on 7 July
        item(3, "2026-07-07T13:00:01"),  # already the next day
    ]

    assert selected_ids(news, limit=2) == [2, 3]


def test_prefers_company_in_headline_within_a_day() -> None:
    news = [
        item(1, "2026-07-07T10:00:00", headline="Apple story"),
        item(2, "2026-07-07T11:00:00", headline="Markets today", summary="Apple fell"),
    ]

    assert selected_ids(news, limit=1) == [1]
    assert selected_ids(news) == [1, 2]


def test_skips_news_not_mentioning_the_company() -> None:
    assert selected_ids([item(1, "2026-07-07T10:00:00", headline="Markets today")]) == []


def test_repeated_headlines_keep_newest_and_free_a_slot() -> None:
    news = [
        item(1, "2026-07-07T10:00:00", headline="Apple unveils a phone"),
        item(2, "2026-07-08T10:00:00", headline="Apple Unveils a Phone!"),
        item(3, "2026-07-07T09:00:00", headline="Apple other story"),
    ]

    assert selected_ids(news, limit=2) == [3, 2]


def test_format_news_shows_new_york_time_and_unescaped_text() -> None:
    news = [
        item(1, "2026-07-07T13:30:00", headline="Apple&#39;s day", summary="R&amp;D grows"),
        item(2, "2026-07-08T13:30:00", headline="Apple again"),
    ]

    assert format_news(news) == "[2026-07-07 09:30 ET] Apple's day\nR&D grows\n\n[2026-07-08 09:30 ET] Apple again"


def test_rejects_wrong_order_of_decisions() -> None:
    with pytest.raises(ValueError):
        select_news([], "AAPL", DECISION, PREVIOUS)
