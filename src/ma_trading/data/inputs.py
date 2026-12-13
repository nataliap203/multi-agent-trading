"""Build the inputs of one weekly decision and render them as prompt text.

The portfolio state is not part of these inputs; the backtest adds it.
The single agent receives the same two texts as the two analysts.
"""

import html
import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from ma_trading.config import (
    COMPANIES,
    DECISION_TIME,
    MARKET_TIMEZONE,
    MAX_SUMMARY_CHARS,
    NEWS_DIR,
    PRICES_DIR,
)
from ma_trading.data.indicators import add_indicators
from ma_trading.data.selection import published_at, select_news

MIN_SESSIONS = 50  # needed for SMA 50
CROSSOVER_LOOKBACK = 5
RECENT_CLOSES = 10
NO_NEWS = "no news"


@dataclass(frozen=True)
class Momentum:
    """Indicator values of one session."""

    session: date
    rsi14: float
    macd: float
    macd_signal: float


@dataclass(frozen=True)
class TechnicalData:
    """What is known from prices before the decision day."""

    last_close: float
    sma20: float
    sma50: float
    now: Momentum
    earlier: Momentum  # CROSSOVER_LOOKBACK sessions before `now`
    change_5: float  # fraction, e.g. 0.02 for +2%
    change_20: float
    high_5: float
    low_5: float
    volume_ratio: float  # average volume of 5 sessions / average of 20
    recent_closes: tuple[tuple[date, float], ...]  # oldest first


@dataclass(frozen=True)
class NewsItem:
    published: datetime  # New York time
    source: str
    headline: str
    summary: str


@dataclass(frozen=True)
class WeeklyInputs:
    ticker: str
    company: str
    decision_date: date
    technical: TechnicalData
    news: tuple[NewsItem, ...]


def technical_data(prices: pd.DataFrame, decision: date) -> TechnicalData:
    """Summarise the sessions before `decision`.

    The decision day itself is cut off first: its open is the transaction price,
    so nothing from that day may reach an agent.
    """
    visible = prices[prices["Date"] < decision]
    if len(visible) < MIN_SESSIONS:
        raise ValueError(f"{len(visible)} sessions before {decision}, at least {MIN_SESSIONS} are needed")

    data = add_indicators(visible)
    close = data["Close"]
    volume = data["Volume"]
    last = data.iloc[-1]
    recent = data.tail(RECENT_CLOSES)

    def momentum(row: pd.Series) -> Momentum:
        return Momentum(row["Date"], float(row["rsi14"]), float(row["macd"]), float(row["macd_signal"]))

    def change(sessions: int) -> float:
        return float(close.iloc[-1] / close.iloc[-1 - sessions] - 1)

    return TechnicalData(
        last_close=float(last["Close"]),
        sma20=float(last["sma20"]),
        sma50=float(last["sma50"]),
        now=momentum(last),
        earlier=momentum(data.iloc[-1 - CROSSOVER_LOOKBACK]),
        change_5=change(5),
        change_20=change(20),
        high_5=float(data["High"].tail(5).max()),
        low_5=float(data["Low"].tail(5).min()),
        volume_ratio=float(volume.tail(5).mean() / volume.tail(20).mean()),
        recent_closes=tuple(zip(recent["Date"].tolist(), recent["Close"].tolist(), strict=True)),
    )


def clean_text(text: str) -> str:
    """Decode HTML entities and collapse whitespace."""
    return " ".join(html.unescape(text).split())


def shorten(text: str, limit: int = MAX_SUMMARY_CHARS) -> str:
    """Cut the text at a word boundary, so that it has at most `limit` characters."""
    if len(text) <= limit:
        return text
    cut = text[:limit]  # one character is left for the ellipsis
    return cut.rsplit(" ", 1)[0][: limit - 1] + "…"


def news_item(item: dict) -> NewsItem:
    return NewsItem(
        published=published_at(item),
        source=clean_text(item.get("source", "")),
        headline=clean_text(item.get("headline", "")),
        summary=shorten(clean_text(item.get("summary", ""))),
    )


def load_prices(ticker: str, directory: Path = PRICES_DIR) -> pd.DataFrame:
    prices = pd.read_csv(directory / f"{ticker}.csv", parse_dates=["Date"])
    prices["Date"] = prices["Date"].dt.date
    return prices


def build_inputs(
    ticker: str,
    previous_decision: date,
    decision: date,
    prices_dir: Path = PRICES_DIR,
    news_dir: Path = NEWS_DIR,
) -> WeeklyInputs:
    """Collect everything an agent may know about a company for one decision."""
    technical = technical_data(load_prices(ticker, prices_dir), decision)
    raw_news = json.loads((news_dir / f"{ticker}.json").read_text(encoding="utf-8"))
    news = tuple(news_item(item) for item in select_news(raw_news, ticker, previous_decision, decision))

    # A final guard against look-ahead, independent of the filtering above.
    moment = datetime.combine(decision, DECISION_TIME, tzinfo=MARKET_TIMEZONE)
    if technical.now.session >= decision or any(item.published > moment for item in news):
        raise RuntimeError(f"{ticker} {decision}: inputs contain information from the future")

    return WeeklyInputs(ticker, COMPANIES[ticker][0], decision, technical, news)


def header(inputs: WeeklyInputs) -> str:
    return f"Company: {inputs.company} ({inputs.ticker}), decision date: {inputs.decision_date}"


def format_technical(inputs: WeeklyInputs) -> str:
    data = inputs.technical
    now, earlier = data.now, data.earlier
    closes = "\n".join(f"{day}: {close:.2f}" for day, close in data.recent_closes)
    return f"""{header(inputs)}
Technical data as of the close of {now.session} (prices in USD)

Last close: {data.last_close:.2f}
SMA 20: {data.sma20:.2f}
SMA 50: {data.sma50:.2f}

Indicators: now ({now.session}) and {CROSSOVER_LOOKBACK} sessions earlier ({earlier.session})
RSI 14: {now.rsi14:.1f} (earlier {earlier.rsi14:.1f})
MACD: {now.macd:.2f} (earlier {earlier.macd:.2f})
Signal line: {now.macd_signal:.2f} (earlier {earlier.macd_signal:.2f})

Price change over 5 sessions: {data.change_5:+.2%}
Price change over 20 sessions: {data.change_20:+.2%}
Highest price of 5 sessions: {data.high_5:.2f}
Lowest price of 5 sessions: {data.low_5:.2f}
Average volume of 5 sessions / average of 20 sessions: {data.volume_ratio:.2f}

Last {len(data.recent_closes)} closing prices:
{closes}"""


def format_news(inputs: WeeklyInputs) -> str:
    entries = []
    for item in inputs.news:
        entry = f"[{item.published:%Y-%m-%d %H:%M} ET] {item.source}: {item.headline}"
        if item.summary:
            entry += f"\n{item.summary}"
        entries.append(entry)
    body = "\n\n".join(entries) or NO_NEWS
    return f"{header(inputs)}\nNews (New York time)\n\n{body}"
