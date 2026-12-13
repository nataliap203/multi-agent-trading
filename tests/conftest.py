from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from ma_trading.config import COMPANIES


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """Weekday prices for all companies; open = day number, close = open + 0.5."""
    days = [date(2026, 3, 2) + timedelta(days=n) for n in range(140)]
    days = [day for day in days if day.weekday() < 5]
    opens = [100.0 + n for n in range(len(days))]
    prices = pd.DataFrame(
        {
            "Date": days,
            "Open": opens,
            "High": [o + 1 for o in opens],
            "Low": [o - 1 for o in opens],
            "Close": [o + 0.5 for o in opens],
            "Volume": 100,
        }
    )
    for ticker in COMPANIES:
        prices.to_csv(tmp_path / f"{ticker}.csv", index=False)
        (tmp_path / f"{ticker}.json").write_text("[]")
    return tmp_path
