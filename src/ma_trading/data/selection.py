"""Select the news that may be used for one investment decision."""

import html
import re
from datetime import date, datetime, timedelta
from itertools import zip_longest

from ma_trading.config import (
    ABBREVIATIONS,
    COMPANIES,
    DECISION_TIME,
    MARKET_TIMEZONE,
    MAX_NEWS_PER_DECISION,
)


def mentions_company(item: dict, ticker: str) -> bool:
    """Check whether the headline or summary mentions the company.

    Names are matched in any letter case. A name may be glued to a capitalised
    word ("ExxonMobil"), but not be a part of another word ("Snapple",
    "Applebee's"). Abbreviations and tickers must be whole, case-exact words.
    """
    text = html.unescape(f"{item.get('headline', '')}\n{item.get('summary', '')}")
    # (?i:...) limits case-insensitivity to the name, not to the surrounding checks.
    patterns = [rf"(?<![A-Za-z])(?i:{re.escape(name)})(?![a-z])" for name in COMPANIES[ticker]]
    patterns += [rf"(?<![A-Za-z0-9]){re.escape(short)}(?![A-Za-z0-9])" for short in ABBREVIATIONS[ticker]]
    return any(re.search(pattern, text) for pattern in patterns)


def published_at(item: dict) -> datetime:
    """Convert the Finnhub UNIX timestamp (UTC) to New York time."""
    return datetime.fromtimestamp(item["datetime"], tz=MARKET_TIMEZONE)


def normalise_headline(headline: str) -> str:
    """Reduce a headline to lowercase words, to recognise reprints of the same title."""
    return " ".join(re.findall(r"\w+", html.unescape(headline).casefold()))


def decision_day(item: dict) -> date:
    """Return the closing date of the 9:00-to-9:00 New York day the news belongs to."""
    published = published_at(item)
    if published.time() > DECISION_TIME:
        return published.date() + timedelta(days=1)
    return published.date()


def publication_order(item: dict) -> tuple[int, int]:
    """Sort key by publication time, then id; ascending unless reversed."""
    return item["datetime"], item["id"]


def select_news(
    news: list[dict],
    ticker: str,
    previous_decision: date,
    decision: date,
    limit: int = MAX_NEWS_PER_DECISION,
) -> list[dict]:
    """Return at most `limit` news for a decision, spread over days, oldest first.

    Only news mentioning the company and published after the previous decision
    time, but not later than the current one, are kept. Of several news with the
    same headline only the newest remains.

    The window is split into 9:00-to-9:00 days. Within a day, news naming the
    company in the headline come first, then newer ones. The best news of every
    day is taken first, then the second best and so on, newest days first.
    """
    if previous_decision >= decision:
        raise ValueError(f"previous decision {previous_decision} must be earlier than {decision}")

    after = datetime.combine(previous_decision, DECISION_TIME, tzinfo=MARKET_TIMEZONE)
    until = datetime.combine(decision, DECISION_TIME, tzinfo=MARKET_TIMEZONE)
    candidates = [item for item in news if after < published_at(item) <= until and mentions_company(item, ticker)]

    days: dict[date, list[dict]] = {}
    seen_headlines: set[str] = set()
    for item in sorted(candidates, key=publication_order, reverse=True):
        headline = normalise_headline(item.get("headline", ""))
        if headline and headline in seen_headlines:
            continue
        seen_headlines.add(headline)
        days.setdefault(decision_day(item), []).append(item)

    for items in days.values():
        # The sort is stable, so newer news stay first within both groups.
        items.sort(key=lambda item: not mentions_company({"headline": item.get("headline", "")}, ticker))

    newest_days = [days[day] for day in sorted(days, reverse=True)]
    rounds = zip_longest(*newest_days)
    selected = [item for one_round in rounds for item in one_round if item is not None][:limit]
    return sorted(selected, key=publication_order)


def format_news(news: list[dict]) -> str:
    """Render news as text for an agent, each with its New York publication time."""
    entries = []
    for item in news:
        entry = f"[{published_at(item):%Y-%m-%d %H:%M} ET] {html.unescape(item.get('headline', ''))}"
        if summary := html.unescape(item.get("summary", "")).strip():
            entry += f"\n{summary}"
        entries.append(entry)
    return "\n\n".join(entries)
