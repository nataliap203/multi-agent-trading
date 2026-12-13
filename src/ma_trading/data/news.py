"""Download company news from Finnhub and save one JSON file per company.

Usage: uv run python -m ma_trading.data.news

A full run sends one request per company per day and takes about 45 minutes.
Companies that already have a file are skipped, so an interrupted run can be
started again. Delete a file to download that company once more.
"""

import json
import os
import time
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv

from ma_trading.config import COMPANIES, NEWS_DIR, NEWS_END, NEWS_START

URL = "https://finnhub.io/api/v1/company-news"
REQUEST_PAUSE = 1.1  # seconds; the free plan allows 60 requests per minute
RETRY_PAUSE = 30.0  # seconds; multiplied by the attempt number
MAX_ATTEMPTS = 5
# Responses were observed to be cut off at about this many items.
TRUNCATION_LIMIT = 240


def fetch_day(
    session: requests.Session,
    ticker: str,
    day: date,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    """Return the news for one company and one day, retrying temporary failures."""
    params = {"symbol": ticker, "from": day.isoformat(), "to": day.isoformat()}

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = session.get(URL, params=params, timeout=30)
        except (requests.ConnectionError, requests.Timeout) as error:
            failure = type(error).__name__
        else:
            if response.status_code != 429 and response.status_code < 500:
                # Other client errors (e.g. a wrong key) will not fix themselves.
                response.raise_for_status()
                return response.json()
            failure = f"HTTP {response.status_code}"

        if attempt < MAX_ATTEMPTS:
            print(f"{ticker} {day}: {failure}, retrying in {RETRY_PAUSE * attempt:.0f} s")
            sleep(RETRY_PAUSE * attempt)

    raise RuntimeError(f"{ticker} {day}: {failure} after {MAX_ATTEMPTS} attempts")


def fetch_news(
    session: requests.Session,
    ticker: str,
    start: date,
    end: date,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    """Return unique news for [start, end], ordered from the oldest."""
    news_by_id: dict[int, dict] = {}
    day = start
    while day <= end:
        items = fetch_day(session, ticker, day, sleep)
        if len(items) >= TRUNCATION_LIMIT:
            print(f"WARNING {ticker} {day}: {len(items)} items, the response may have been truncated")
        news_by_id.update((item["id"], item) for item in items)
        sleep(REQUEST_PAUSE)
        day += timedelta(days=1)

    return sorted(news_by_id.values(), key=lambda item: (item["datetime"], item["id"]))


def save_news(news: list[dict], path: Path) -> None:
    """Write through a temporary file, so an existing file is always complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(news, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def download(
    session: requests.Session,
    directory: Path,
    start: date = NEWS_START,
    end: date = NEWS_END,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    for ticker in COMPANIES:
        path = directory / f"{ticker}.json"
        if path.exists():
            print(f"{ticker}: {path} already exists, skipping")
            continue

        print(f"{ticker}: downloading {start} - {end}")
        news = fetch_news(session, ticker, start, end, sleep)
        if not news:
            raise RuntimeError(f"{ticker}: Finnhub returned no news")
        save_news(news, path)
        print(f"{ticker}: {len(news)} news -> {path}")


def main() -> None:
    load_dotenv()
    api_key = os.getenv("FINNHUB_API_KEY")
    if not api_key:
        raise SystemExit("FINNHUB_API_KEY is missing from the environment and the .env file")

    with requests.Session() as session:
        # A header keeps the key out of URLs, which appear in error messages.
        session.headers["X-Finnhub-Token"] = api_key
        download(session, NEWS_DIR)


if __name__ == "__main__":
    main()
