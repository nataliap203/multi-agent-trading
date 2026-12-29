"""Run one variant for chosen companies and decision dates.

Trial with the real model (costs money, asks before the first call):

    uv run python -m ma_trading.run single_agent --run 1 --tickers AAPL --start 2026-06-08 --end 2026-06-22

Only a run of all companies over the whole test period is saved in results/;
anything smaller or outside that period goes to results/trial/.
"""

import argparse
import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda

from ma_trading.backtest import DecisionFunction, run_backtest
from ma_trading.baselines import buy_and_hold, single_agent
from ma_trading.config import COMPANIES, NEWS_DIR, PRICES_DIR, RESULTS_DIR, TEST_END, TEST_START
from ma_trading.data.decision_days import decision_pairs, load_sessions
from ma_trading.data.inputs import WeeklyInputs
from ma_trading.graphs import group_chat, parallel
from ma_trading.llm import create_llm, model_settings
from ma_trading.metrics import cost_usd, format_metrics, value_series
from ma_trading.prompts import VARIANT_ROLES, user_message, variant_prompts
from ma_trading.records import load_records, results_path

# Variants that call the language model, and therefore cost money.
MODEL_VARIANTS = ("single_agent", "parallel", "group_chat")
VARIANTS = ("buy_and_hold", *MODEL_VARIANTS)


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one variant of the backtest.")
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--run", type=int, required=True, help="number of the run; each has its own file")
    parser.add_argument("--tickers", nargs="+", type=str.upper, choices=list(COMPANIES), default=list(COMPANIES))
    parser.add_argument("--start", type=date.fromisoformat, default=TEST_START, help="first decision date")
    parser.add_argument("--end", type=date.fromisoformat, default=TEST_END, help="last decision date")
    return parser.parse_args(argv)


def saved_and_traced(decide: DecisionFunction, variant: str, run: int, directory: Path) -> DecisionFunction:
    """Keep the input data of every new decision, and name its trace in LangSmith."""

    def wrapped(inputs: WeeklyInputs, portfolio_state: str):
        name = f"{inputs.ticker}_{inputs.decision_date}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{name}.txt").write_text(user_message(inputs, portfolio_state), encoding="utf-8")

        # Model calls made inside inherit the name, tags and metadata.
        return RunnableLambda(lambda _: decide(inputs, portfolio_state)).invoke(
            None,
            config={
                "run_name": f"{variant} {inputs.ticker} {inputs.decision_date}",
                "tags": [variant],
                "metadata": {
                    "variant": variant,
                    "run": run,
                    "ticker": inputs.ticker,
                    "decision_date": str(inputs.decision_date),
                },
            },
        )

    return wrapped


def print_decisions(rows: list[dict]) -> None:
    for row in rows:
        print(
            f"\n{row['date']} {row['ticker']}: {row['decision']} "
            f"(transaction: {'yes' if row['traded'] else 'no'}), "
            f"then cash {row['cash']:.2f} USD, shares {row['shares']:.4f}"
        )
        print(f"  {row['justification']}")


def main(
    argv: list[str] | None = None,
    results_dir: Path = RESULTS_DIR,
    prices_dir: Path = PRICES_DIR,
    news_dir: Path = NEWS_DIR,
) -> None:
    args = parse_arguments(argv)
    load_dotenv()

    pairs = decision_pairs(load_sessions(prices_dir), args.start, args.end)
    if not pairs:
        raise SystemExit(f"No decision day between {args.start} and {args.end}")

    tickers = [ticker for ticker in COMPANIES if ticker in args.tickers]
    whole_test = tickers == list(COMPANIES) and pairs == decision_pairs(load_sessions(prices_dir))
    path = results_path(args.variant, args.run, results_dir if whole_test else results_dir / "trial")

    saved = load_records(path)
    keys = [(current.isoformat(), ticker) for _, current in pairs for ticker in tickers]
    new = [key for key in keys if key not in saved]
    print(f"{args.variant}, run {args.run}: {len(keys)} decisions, {len(keys) - len(new)} already saved in {path}")

    calls_model = args.variant in MODEL_VARIANTS
    settings = None
    if calls_model:
        calls = str(len(VARIANT_ROLES[args.variant]) * len(new))  # every role is asked once per decision
        if args.variant == "group_chat" and new:
            # A second round repeats everybody but the manager.
            calls = f"{calls} to {7 * len(new)}"
        print(f"Model calls to make: {calls} (an invalid answer is asked for once more)")
        if new:
            if not os.getenv("ANTHROPIC_API_KEY"):
                raise SystemExit("ANTHROPIC_API_KEY is missing from the environment and the .env file")
            tracing = os.getenv("LANGSMITH_TRACING", "").lower() == "true"
            print(f"LangSmith tracing: {'on' if tracing else 'off (set LANGSMITH_TRACING and LANGSMITH_API_KEY)'}")
            if input("This costs real money. Continue? [y/N] ").strip().lower() != "y":
                raise SystemExit("Stopped, nothing was sent to the model")
        inputs_dir = path.with_suffix("")
        llm = create_llm()
        settings = model_settings(llm, variant_prompts(args.variant))
        strategy = {"single_agent": single_agent, "parallel": parallel, "group_chat": group_chat}[args.variant]
        decide = saved_and_traced(strategy(llm), args.variant, args.run, inputs_dir)
    else:
        decide = buy_and_hold

    result = run_backtest(
        decide, path, pairs, prices_dir=prices_dir, news_dir=news_dir, tickers=tickers, settings=settings
    )

    records = load_records(path)
    rows = [records[key] for key in keys]
    print_decisions(rows)

    if calls_model:
        input_tokens = sum(row["input_tokens"] for row in rows)
        output_tokens = sum(row["output_tokens"] for row in rows)
        paid = sum(cost_usd(records[key]["input_tokens"], records[key]["output_tokens"]) for key in new)
        print(f"\nTokens of these decisions: {input_tokens} input, {output_tokens} output")
        print(f"Cost: {cost_usd(input_tokens, output_tokens):.6f} USD, of which new in this run: {paid:.6f} USD")
        print(f"Input data of the decisions: {path.with_suffix('')}")
        versions = sorted({row["prompt_version"] for row in rows})
        print(f"Prompt version: {', '.join(versions)}")
        if len(keys) != len(new):
            print("Saved decisions were not asked again.")

    # The metrics start from the whole capital, so they mean nothing for a part of the companies or weeks.
    if whole_test:
        print(f"\n{args.variant}, run {args.run}, {len(pairs)} weeks")
        print(format_metrics(value_series(result)))
        print(f"Decisions: {path}")


if __name__ == "__main__":
    main()
