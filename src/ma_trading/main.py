# Import from elsewhere in the package: absolute (always starts with the package name).
import yfinance as yf

from ma_trading.config import APP_NAME


def main() -> None:
    print(f"Starting {APP_NAME}...")
    print(yf.Ticker("AAPL").history(period="5d").tail())
