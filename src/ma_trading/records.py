"""The JSONL file of saved decisions: reading, writing and checking it before a resume."""

import hashlib
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

from ma_trading.config import RESULTS_DIR
from ma_trading.data.inputs import WeeklyInputs
from ma_trading.prompts import user_message
from ma_trading.schemas import Decision, ModelAnswer, ModelSettings


def results_path(variant: str, run: int, directory: Path = RESULTS_DIR) -> Path:
    return directory / f"{variant}_run{run}.jsonl"


def load_records(path: Path) -> dict[tuple[str, str], dict]:
    """Read saved decisions, keyed by (date, ticker).

    Only the last line may be damaged, by an interruption while it was being
    written. It is cut off the file, so that decision is made again. A damaged
    line anywhere else is an error.
    """
    if not path.exists():
        return {}

    content = path.read_bytes()
    lines = content.splitlines(keepends=True)
    if lines:
        last = lines[-1]
        try:
            json.loads(last)
        except ValueError:
            # Truncating in place cannot lose the lines before the damaged one.
            os.truncate(path, len(content) - len(last))
            lines.pop()
        else:
            if not last.endswith(b"\n"):
                # Only the newline is missing; add it, so the next record does not stick to this one.
                with path.open("ab") as file:
                    file.write(b"\n")

    records: dict[tuple[str, str], dict] = {}
    for number, line in enumerate(lines, start=1):
        try:
            record = json.loads(line)
        except ValueError as error:
            raise ValueError(f"{path}: line {number} is damaged") from error
        key = record["date"], record["ticker"]
        if key in records:
            raise ValueError(f"{path}: two decisions for {key}")
        records[key] = record
    return records


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def input_hash(inputs: WeeklyInputs, portfolio_state: str) -> str:
    """Fingerprint of the user message that describes one decision."""
    return hashlib.sha256(user_message(inputs, portfolio_state).encode("utf-8")).hexdigest()


def usage_fields(answer: Decision | ModelAnswer) -> dict:
    """What a record says about the model call; empty values for a variant without a model."""
    if isinstance(answer, ModelAnswer):
        fields = {
            "input_tokens": answer.input_tokens,
            "output_tokens": answer.output_tokens,
            "seconds": answer.seconds,
            **asdict(answer.settings),
        }
        # Only variants with several agents have a conversation; other records stay as they were.
        if answer.conversation is not None:
            fields["conversation"] = [asdict(message) for message in answer.conversation]
        return fields
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
        "model": None,
        "effort": None,
        "prompt_version": None,
    }


def check_settings(path: Path, record: dict, settings: ModelSettings) -> None:
    """Make sure a saved decision was made by the same model set-up as the current one."""
    for name, value in asdict(settings).items():
        if record[name] != value:
            raise ValueError(
                f"{path}: {record['ticker']} {record['date']} was saved with {name} {record[name]!r}, "
                f"but the current one is {value!r}; use another run number"
            )


def check_input(path: Path, record: dict, inputs: WeeklyInputs, portfolio_state: str) -> None:
    """Make sure a saved decision was made on the message that would be sent now."""
    if record["input_hash"] != input_hash(inputs, portfolio_state):
        raise ValueError(
            f"{path}: {record['ticker']} {record['date']} has a different input_hash: the news, "
            "the technical data or the portfolio state changed since it was saved; use another run number"
        )


def check_replay(path: Path, record: dict, price: float, shares: float, cash: float) -> None:
    """Make sure a saved decision still leads to the saved state."""
    expected = {"price": price, "shares": shares, "cash": cash}
    for name, value in expected.items():
        if not math.isclose(record[name], value, rel_tol=1e-9):
            raise ValueError(
                f"{path}: {record['ticker']} {record['date']} has {name} {record[name]}, "
                f"but {value} follows from the current data and rules"
            )
