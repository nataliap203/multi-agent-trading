import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from ma_trading.config import COMPANIES, DECISION_TIME, MARKET_TIMEZONE, NEWS_DIR, PRICES_DIR
from ma_trading.data.decision_days import decision_pairs, load_sessions
from ma_trading.data.indicators import add_indicators
from ma_trading.data.inputs import (
    build_inputs,
    format_news,
    format_technical,
    load_prices,
    shorten,
    technical_data,
)

PREVIOUS = date(2026, 7, 6)
DECISION = date(2026, 7, 13)


def price_frame(last_day: date = DECISION, sessions: int = 80) -> pd.DataFrame:
    """Consecutive days ending on `last_day`; close = 1, 2, 3, ..."""
    days = [last_day - timedelta(days=sessions - 1 - n) for n in range(sessions)]
    close = [float(n + 1) for n in range(sessions)]
    return pd.DataFrame(
        {
            "Date": days,
            "Open": close,
            "High": [c + 1 for c in close],
            "Low": [c - 1 for c in close],
            "Close": close,
            "Volume": [100] * (sessions - 6) + [200] * 6,
        }
    )


def news(news_id: int, utc: str, summary: str = "", headline: str = "Apple news") -> dict:
    timestamp = int(datetime.fromisoformat(utc).replace(tzinfo=UTC).timestamp())
    return {
        "id": news_id,
        "datetime": timestamp,
        "source": "Yahoo",
        "headline": f"{headline} {news_id}",
        "summary": summary,
    }


def write_data(directory: Path, items: list[dict], prices: pd.DataFrame | None = None) -> None:
    (price_frame() if prices is None else prices).to_csv(directory / "AAPL.csv", index=False)
    (directory / "AAPL.json").write_text(json.dumps(items))


def build(directory: Path):
    return build_inputs("AAPL", PREVIOUS, DECISION, prices_dir=directory, news_dir=directory)


def test_technical_data_stops_before_the_decision_day() -> None:
    data = technical_data(price_frame(), DECISION)

    # The last row of the frame is the decision day (close 80), so 79 is the newest visible close.
    assert data.last_close == 79.0
    assert data.now.session == date(2026, 7, 12)
    assert data.earlier.session == date(2026, 7, 7)
    assert data.sma20 == pytest.approx(69.5)
    assert data.sma50 == pytest.approx(54.5)
    assert data.change_5 == pytest.approx(79 / 74 - 1)
    assert data.change_20 == pytest.approx(79 / 59 - 1)
    assert (data.high_5, data.low_5) == (80.0, 74.0)
    assert data.volume_ratio == pytest.approx(200 / 125)
    assert len(data.recent_closes) == 10
    assert data.recent_closes[-1] == (date(2026, 7, 12), 79.0)


def test_prices_from_the_decision_day_on_do_not_matter() -> None:
    prices = price_frame(last_day=DECISION + timedelta(days=3), sessions=83)
    changed = prices.copy()
    future = changed["Date"] >= DECISION
    changed.loc[future, ["Open", "High", "Low", "Close", "Volume"]] = 1000

    assert technical_data(prices, DECISION) == technical_data(changed, DECISION)


def test_rejects_too_short_history() -> None:
    with pytest.raises(ValueError):
        technical_data(price_frame(sessions=50), DECISION)


def test_shorten_cuts_at_a_word_and_respects_the_limit() -> None:
    assert shorten("short", 10) == "short"
    assert shorten("alpha beta gamma", 12) == "alpha beta…"
    assert len(shorten("x" * 900)) == 500


def test_build_inputs_cleans_news(tmp_path: Path) -> None:
    write_data(tmp_path, [news(1, "2026-07-08T13:30:00", summary="R&amp;D\n grows " + "word " * 200)])

    inputs = build(tmp_path)

    assert (inputs.ticker, inputs.company, inputs.decision_date) == ("AAPL", "Apple", DECISION)
    (item,) = inputs.news
    assert item.summary.startswith("R&D grows word")
    assert len(item.summary) <= 500


def test_texts(tmp_path: Path) -> None:
    write_data(tmp_path, [news(1, "2026-07-08T13:30:00", summary="Sales up")])

    inputs = build(tmp_path)

    assert "[2026-07-08 09:30 ET] Yahoo: Apple news 1\nSales up" in format_news(inputs)
    technical = format_technical(inputs)
    assert "Last close: 79.00" in technical
    assert "2026-07-12: 79.00" in technical
    assert "2026-07-13:" not in technical


def test_says_when_there_are_no_news(tmp_path: Path) -> None:
    write_data(tmp_path, [news(1, "2026-07-13T13:00:01")])  # one second too late

    inputs = build(tmp_path)

    assert inputs.news == ()
    assert format_news(inputs).endswith("no news")


# Checks of all weekly inputs built from the downloaded data, which is not in git.

HAS_DATA = all(
    (PRICES_DIR / f"{ticker}.csv").exists() and (NEWS_DIR / f"{ticker}.json").exists() for ticker in COMPANIES
)
PAIRS = decision_pairs(load_sessions()) if HAS_DATA else []
CASES = [(ticker, previous, decision) for previous, decision in PAIRS for ticker in COMPANIES]

needs_data = pytest.mark.skipif(not HAS_DATA, reason="run `make prices` and `make news` first")
all_cases = pytest.mark.parametrize(
    ("ticker", "previous", "decision"), CASES, ids=[f"{ticker}-{decision}" for ticker, _, decision in CASES]
)


def nine_am(day: date) -> datetime:
    return datetime.combine(day, DECISION_TIME, tzinfo=MARKET_TIMEZONE)


@pytest.fixture(scope="module")
def raw_news() -> dict[str, list[dict]]:
    return {ticker: json.loads((NEWS_DIR / f"{ticker}.json").read_text(encoding="utf-8")) for ticker in COMPANIES}


@needs_data
def test_there_are_115_cases() -> None:
    assert len(CASES) == 115


@needs_data
@all_cases
def test_only_earlier_sessions_are_used(ticker: str, previous: date, decision: date, monkeypatch) -> None:
    used: list[date] = []

    def record(prices: pd.DataFrame) -> pd.DataFrame:
        used.extend(prices["Date"])
        return add_indicators(prices)

    monkeypatch.setattr("ma_trading.data.inputs.add_indicators", record)

    technical = build_inputs(ticker, previous, decision).technical

    shown = [technical.now.session, technical.earlier.session, *(day for day, _ in technical.recent_closes)]
    assert used
    assert max(used + shown) < decision


@needs_data
@all_cases
def test_news_are_inside_the_window_and_at_most_ten(ticker: str, previous: date, decision: date) -> None:
    news_items = build_inputs(ticker, previous, decision).news

    assert len(news_items) <= 10
    for item in news_items:
        assert nine_am(previous) < item.published <= nine_am(decision)


@needs_data
@all_cases
def test_data_after_the_decision_does_not_change_the_inputs(
    ticker: str, previous: date, decision: date, raw_news: dict[str, list[dict]], tmp_path: Path
) -> None:
    # The session of the decision day opens after 9:00, so it is removed too.
    prices = load_prices(ticker)
    prices[prices["Date"] < decision].to_csv(tmp_path / f"{ticker}.csv", index=False)
    known = [item for item in raw_news[ticker] if item["datetime"] <= nine_am(decision).timestamp()]
    (tmp_path / f"{ticker}.json").write_text(json.dumps(known), encoding="utf-8")

    truncated = build_inputs(ticker, previous, decision, prices_dir=tmp_path, news_dir=tmp_path)

    assert truncated == build_inputs(ticker, previous, decision)
