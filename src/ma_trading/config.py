from datetime import date
from pathlib import Path

# Resolved from the repository root; data/ is ignored by git.
PRICES_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "raw" / "prices"
NEWS_DIR: Path = PRICES_DIR.parent / "news"

APP_NAME: str = "ma_trading"
DEFAULT_NAME: str = "world"

# Ticker -> names to look for in a news headline or summary.
COMPANIES: dict[str, tuple[str, ...]] = {
    "AAPL": ("Apple",),
    "JPM": ("JPMorgan",),
    "DHI": ("D.R. Horton", "DR Horton"),
    "XOM": ("Exxon",),
    "JNJ": ("Johnson & Johnson",),
}

# Date ranges; both ends are inclusive.
PRICES_START: date = date(2025, 1, 1)
PRICES_END: date = date(2026, 12, 11)

NEWS_START: date = date(2025, 12, 14)
NEWS_END: date = date(2026, 12, 12)
