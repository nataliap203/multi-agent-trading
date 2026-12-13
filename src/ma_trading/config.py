from datetime import date

APP_NAME: str = "ma_trading"
DEFAULT_NAME: str = "world"

# Ticker -> nazwy, których szukamy w tytule lub streszczeniu wiadomości.
COMPANIES: dict[str, tuple[str, ...]] = {
    "AAPL": ("Apple",),
    "JPM": ("JPMorgan",),
    "DHI": ("D.R. Horton", "DR Horton"),
    "XOM": ("Exxon",),
    "JNJ": ("Johnson & Johnson",),
}

# Zakresy dat; obie granice włącznie.
PRICES_START: date = date(2025, 1, 1)
PRICES_END: date = date(2026, 12, 11)

NEWS_START: date = date(2025, 12, 14)
NEWS_END: date = date(2026, 12, 12)
