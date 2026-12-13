from datetime import date, time
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

# Resolved from the repository root; data/ is ignored by git.
PRICES_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "raw" / "prices"
NEWS_DIR: Path = PRICES_DIR.parent / "news"

APP_NAME: str = "ma_trading"
DEFAULT_NAME: str = "world"

# Ticker -> names to look for in a news headline or summary, in any letter case.
COMPANIES: dict[str, tuple[str, ...]] = {
    "AAPL": ("Apple",),
    "JPM": ("JPMorgan", "JP Morgan", "J.P. Morgan"),
    "DHI": ("D.R. Horton", "DR Horton"),
    "XOM": ("Exxon",),
    "JNJ": ("Johnson & Johnson",),
}

# Abbreviations and tickers, matched only as whole words written exactly like this.
ABBREVIATIONS: dict[str, tuple[str, ...]] = {
    "AAPL": ("AAPL",),
    "JPM": ("JPM",),
    "DHI": ("DHI",),
    "XOM": ("XOM",),
    "JNJ": ("J&J", "JNJ"),
}

# Date ranges; both ends are inclusive.
PRICES_START: date = date(2025, 1, 1)
PRICES_END: date = date(2026, 12, 11)

NEWS_START: date = date(2025, 12, 14)
NEWS_END: date = date(2026, 12, 12)

# Decisions of the backtest fall within this range; both ends are inclusive.
TEST_START: date = date(2026, 7, 6)
TEST_END: date = date(2026, 12, 11)

# Decisions are made before the market opens; news published later is not visible.
MARKET_TIMEZONE: ZoneInfo = ZoneInfo("America/New_York")
DECISION_TIME: time = time(9, 0)
MAX_NEWS_PER_DECISION: int = 10
# Longer summaries are cut, to limit the tokens sent to the model.
MAX_SUMMARY_CHARS: int = 500

# Backtest: the capital is split equally between the companies.
RESULTS_DIR: Path = Path(__file__).resolve().parents[2] / "results"
INITIAL_CAPITAL: float = 100_000.0  # USD
TRANSACTION_COST: float = 0.001  # fraction of the transaction value

# Language model. Temperature, top_p and top_k are not set: Haiku 5.5 does not accept them.
MODEL: str = "claude-haiku-5-5"
# Our choice; Haiku 5.5 would use "medium" by default.
EFFORT: Literal["low", "medium", "high"] = "low"
# Thinking is on by default and counts towards this limit, hence the headroom.
MAX_TOKENS: int = 4000
# USD per million tokens of Haiku 5.5, for prompts up to 100 000 tokens.
INPUT_PRICE_PER_MTOK: float = 0.10
OUTPUT_PRICE_PER_MTOK: float = 0.50
