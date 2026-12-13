"""Print the two texts that agents receive for one company and decision date.

Usage: uv run python -m ma_trading.data.show_inputs DHI 2026-08-10
"""

import argparse
from datetime import date

from ma_trading.config import COMPANIES
from ma_trading.data.decision_days import decision_pairs, load_sessions
from ma_trading.data.inputs import build_inputs, format_news, format_technical

SUGGESTED_DATES = 3


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print the agent inputs for one decision.")
    parser.add_argument("ticker", type=str.upper, choices=list(COMPANIES))
    parser.add_argument("date", type=date.fromisoformat, help="decision date, YYYY-MM-DD")
    args = parser.parse_args(argv)

    previous_by_decision = {current: previous for previous, current in decision_pairs(load_sessions())}
    if args.date not in previous_by_decision:
        nearest = sorted(previous_by_decision, key=lambda day: abs(day - args.date))[:SUGGESTED_DATES]
        suggestions = ", ".join(str(day) for day in sorted(nearest))
        parser.error(f"{args.date} is not a decision day; the nearest ones are: {suggestions}")

    inputs = build_inputs(args.ticker, previous_by_decision[args.date], args.date)
    print(format_technical(inputs))
    print()
    print(format_news(inputs))


if __name__ == "__main__":
    main()
