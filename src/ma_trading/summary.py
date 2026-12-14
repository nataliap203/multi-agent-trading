"""Count the decisions and transactions saved in results files. It only reads them.

Usage: uv run python -m ma_trading.summary results/single_agent_run1.jsonl [more files]
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from ma_trading.schemas import Action

COLUMNS = (*Action, "decisions", "transactions", "bought", "sold")


def count_decisions(path: Path) -> dict[str, Counter]:
    """Return the counts of one file for every company in it, in the order of the file.

    "transactions" counts the decisions that changed the portfolio, split into
    "bought" and "sold"; e.g. BUY with a position is a decision but no transaction.
    """
    counts: dict[str, Counter] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        company = counts.setdefault(record["ticker"], Counter())
        company[record["decision"]] += 1
        company["decisions"] += 1
        if record["traded"]:
            company["transactions"] += 1
            company["bought" if record["decision"] == Action.BUY else "sold"] += 1
    return counts


def format_counts(counts: dict[str, Counter]) -> str:
    """Render one row per company and a row with the totals."""
    rows = {**counts, "Total": sum(counts.values(), Counter())}
    lines = ["Company " + " ".join(f"{column:>12}" for column in COLUMNS)]
    lines += [f"{name:<8}" + " ".join(f"{row[column]:>12}" for column in COLUMNS) for name, row in rows.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Count BUY, HOLD, SELL and transactions in results files.")
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args(argv).files:
        if not path.exists():
            raise SystemExit(f"No such file: {path}")
        print(f"\n{path}")
        print(format_counts(count_decisions(path)))


if __name__ == "__main__":
    main()
