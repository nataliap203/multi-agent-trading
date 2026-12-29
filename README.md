# Multi-agent system for investment decision support

Can several AI agents working together make better investment decisions than a single one, and what does it cost?

Once a week, before the market opens, the system decides `BUY`, `HOLD` or `SELL` for each of five companies: Apple
(AAPL), JPMorgan Chase (JPM), D.R. Horton (DHI), Exxon Mobil (XOM) and Johnson & Johnson (JNJ). The decisions are
tested on historical data from 6 July to 11 December 2026 (23 weeks) with the Claude Haiku 5.5 model.

This is a research project, not investment advice. It does not trade on a real market.

## Status

| Part | State |
|---|---|
| Data download and preparation | done |
| Backtest and metrics | done |
| Buy and hold (reference) | done |
| Single agent (reference) | done |
| Comparison report | done |
| Multi-agent strategies: parallel and group chat | planned |

The planned system has four agents: a technical analyst, a news analyst, a critic and a portfolio manager.

## Setup

You need Python 3.13 or newer, [uv](https://docs.astral.sh/uv/) and `make`.

```bash
make install
cp .env.example .env
```

Fill in the keys in `.env`:

- `ANTHROPIC_API_KEY`: needed to run the agent,
- `FINNHUB_API_KEY`: needed to download news,
- `LANGSMITH_API_KEY`: optional, for tracing; without it set `LANGSMITH_TRACING=false`.

## Usage

| Command | What it does |
|---|---|
| `make prices` | downloads daily prices (yfinance) |
| `make news` | downloads company news (Finnhub), about 45 minutes |
| `make inputs TICKER=DHI DATE=2026-08-10` | shows the data an agent receives |
| `make buy-and-hold` | runs buy and hold |
| `make trial` | tries the agent on Apple in June 2026 (**paid**) |
| `make single-agent RUN=1` | runs the single agent over the whole test period (**paid**) |
| `make summary` | counts decisions and transactions of a run |
| `make report` | compares all runs in `results/` and writes tables and a chart to `results/report/` |
| `make test` | runs the tests; they make no real model calls |

The program asks for confirmation before paid model calls.

Decisions are saved in `results/`. An interrupted run continues with the same command. After a change of the prompt,
the model or the data, use a new run number.

## Rules of the simulation

- Starting capital is 100,000 USD, 20,000 USD per company; companies do not share cash.
- Trades are made at the opening price of the decision day and cost 0.1% of their value.
- `BUY` spends all cash of the company, `SELL` sells all its shares, `HOLD` changes nothing.
- A decision uses only information published before it.

## Project layout

```
src/ma_trading/
  data/       downloading and preparing prices and news
  prompts/    instructions for the agents
  backtest.py portfolio and weekly loop
  records.py  saved decisions
  metrics.py  return, Sharpe ratio, drawdown, cost
  report.py   comparison of the variants
  run.py      command line runner
tests/        automated tests
docs/         project documentation (in Polish)
```
