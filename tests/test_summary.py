import json
from pathlib import Path

from ma_trading.summary import count_decisions, main


def write(path: Path, rows: list[tuple[str, str, bool]]) -> None:
    lines = [
        json.dumps({"ticker": ticker, "decision": decision, "traded": traded}) for ticker, decision, traded in rows
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


ROWS = [
    ("AAPL", "BUY", True),
    ("JPM", "HOLD", False),
    ("AAPL", "BUY", False),  # already holds shares
    ("JPM", "SELL", False),  # nothing to sell
    ("AAPL", "SELL", True),
]


def test_counts_decisions_apart_from_transactions(tmp_path: Path) -> None:
    write(tmp_path / "run.jsonl", ROWS)

    counts = count_decisions(tmp_path / "run.jsonl")

    assert counts["AAPL"] == {"BUY": 2, "SELL": 1, "decisions": 3, "transactions": 2, "bought": 1, "sold": 1}
    assert counts["JPM"] == {"HOLD": 1, "SELL": 1, "decisions": 2}


def test_tolerates_records_with_a_conversation(tmp_path: Path) -> None:
    record = {"ticker": "AAPL", "decision": "BUY", "traded": True, "conversation": [{"agent": "technical"}]}
    (tmp_path / "run.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")

    assert count_decisions(tmp_path / "run.jsonl")["AAPL"]["transactions"] == 1


def test_prints_totals(tmp_path: Path, capsys) -> None:
    write(tmp_path / "run.jsonl", ROWS)

    main([str(tmp_path / "run.jsonl")])

    total = capsys.readouterr().out.splitlines()[-1].split()
    # BUY, HOLD, SELL, decisions, transactions, bought, sold
    assert total == ["Total", "2", "1", "2", "5", "2", "1", "1"]
