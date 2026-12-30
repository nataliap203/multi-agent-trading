# Multi-agent system for investment decision support

Can several AI agents working together make better investment decisions than a single one, and what does it cost?

Once a week, on the first trading day and before the market opens, the system decides `BUY`, `HOLD` or `SELL` for each
of five companies: Apple (AAPL), JPMorgan Chase (JPM), D.R. Horton (DHI), Exxon Mobil (XOM) and Johnson & Johnson
(JNJ). The decisions are tested on historical data from 6 July to 11 December 2026 (23 weeks, 115 decisions) with the
Claude Haiku 5.5 model.

This is a research project, not investment advice. It does not trade on a real market.

## Variants

| Variant | How a decision is made | Model calls per decision |
|---|---|---|
| Buy and hold (reference) | buys in the first week and keeps the shares; no model | 0 |
| Single agent (reference) | one agent reads the technical data, the news and the portfolio | 1 |
| Parallel | two analysts work at the same time, then the critic, then the portfolio manager | 4 |
| Group chat | the same agents speak one after another and see what was said before | 4 or 7 |

The team has four agents:

- the **technical analyst** sees only the data computed from prices,
- the **news analyst** sees only the news,
- the **critic** reviews the two reports and sees no source data,
- the **portfolio manager** decides, from the reports, the review and the state of the portfolio.

In the group chat the critic may ask for one more round, in which both analysts and the critic speak again. In the
parallel strategy there is never a second round.

## Setup

You need Python 3.13 or newer, [uv](https://docs.astral.sh/uv/) and `make`.

```bash
make install            # installs the dependencies and the pre-commit hooks
cp .env.example .env
```

Fill in `.env`:

| Variable | Needed for |
|---|---|
| `ANTHROPIC_API_KEY` | running the single agent, parallel and group chat (**paid**) |
| `FINNHUB_API_KEY` | downloading news |
| `LANGSMITH_API_KEY` | optional tracing of the model calls; without it set `LANGSMITH_TRACING=false` |

## Quick start

```bash
make prices             # 1. download prices
make news               # 2. download news (about 45 minutes)
make inputs TICKER=DHI DATE=2026-08-10   # 3. look at what the agents receive
make buy-and-hold       # 4. run the reference without a model
make trial              # 5. try the model on a few decisions (paid)
make single-agent RUN=1 # 6. run a variant over the whole test period (paid)
make report             # 7. compare all runs
```

The data is not part of the repository, so steps 1 and 2 are needed after cloning.

## Commands

### Data

| Command | What it does |
|---|---|
| `make prices` | downloads daily prices from yfinance, adjusted for splits and dividends, to `data/raw/prices/` |
| `make news` | downloads company news from Finnhub to `data/raw/news/` |
| `make inputs TICKER=DHI DATE=2026-08-10` | prints the technical data and the news for one decision; the date must be a decision day |

`make news` skips the companies that already have a file. To download one again, delete its file.

Keep a copy of `data/raw/` if you want to reproduce saved results. A later download may give different values: prices
are adjusted again after every new dividend, and the free Finnhub plan gives only about a year of news. The program
then refuses to mix the old decisions with the new data.

### Runs

| Variant | Trial: Apple, June 2026 | Whole test period |
|---|---|---|
| Buy and hold | – | `make buy-and-hold` |
| Single agent | `make trial` | `make single-agent RUN=1` |
| Parallel | `make trial-parallel` | `make parallel RUN=1` |
| Group chat | `make trial-group-chat` | `make group-chat RUN=1` |

All commands except `make buy-and-hold` call the model and **cost money**. Before the first call the program prints how
many calls it will make and asks for confirmation.

Approximate cost and time of one run over the whole test period:

| Variant | Cost | Time |
|---|---|---|
| Single agent | $0.05 | 5 minutes |
| Parallel | $0.15 | 12 minutes |
| Group chat | $0.31 | 25 minutes |

`RUN` is the number of the run and is 1 by default. Every run has its own file:

- a run of all companies over the whole test period goes to `results/<variant>_run<N>.jsonl`,
- anything smaller, such as a trial, goes to `results/trial/`,
- the input data of the decisions is kept in a directory with the same name as the file.

**Resuming.** Every decision is saved at once. If a run is interrupted, use the same command: saved decisions are read
from the file and only the missing ones are sent to the model. After a change of a prompt, the model or the data, use a
new run number.

The repository already holds runs 1–3 of every variant that calls the model (and run 1 of buy and hold). To make a new
run, use another number; `make report` then includes it.

For other companies or dates, call the runner directly. `--start` and `--end` limit the decision dates:

```bash
uv run python -m ma_trading.run parallel --run 2 --tickers AAPL JPM --start 2026-08-03 --end 2026-08-31
```

### Results

| Command | What it does |
|---|---|
| `make summary FILE=results/parallel_run1.jsonl` | counts `BUY`, `HOLD`, `SELL` and transactions of one run |
| `make report` | compares all complete runs in `results/`; calls no model, but needs the prices |

`make report` prints the tables and saves them to `results/report/`:

| File | Content |
|---|---|
| `main_table.csv` | total return, Sharpe ratio, maximum drawdown and transactions |
| `companies.csv` | return and share of weeks with shares, per company |
| `cost.csv` | tokens, cost and decision time of one run |
| `agents.csv` | the same per agent |
| `agreement.csv` | share of identical decisions between runs of a variant and between variants |
| `process.csv` | how the team works: disagreements, second rounds, what the manager follows |
| `weekly_values.csv` | portfolio value at the end of every week |
| `portfolio.png` | chart of the portfolio value |

The answers of the model are random, so the report expects three runs of every variant that calls it and shows the
mean, the minimum and the maximum. Buy and hold needs one run. `results/trial/` is left out.

### Development

| Command | What it does |
|---|---|
| `make test` | runs the tests; they make no real model calls |
| `make fmt` | formats the code |
| `make lint` | checks formatting and style (ruff) |
| `make typecheck` | checks types (ty) |
| `make check` | lint, type check and tests |
| `make clean` | removes caches and build files |

## Rules of the simulation

- Starting capital is 100,000 USD, 20,000 USD per company; companies do not share cash.
- Trades are made at the opening price of the decision day and cost 0.1% of their value.
- `BUY` spends all cash of the company, `SELL` sells all its shares, `HOLD` changes nothing.
- A decision uses only information available before 9:00 New York time on the decision day: prices up to the previous
  session and at most 10 news published since the previous decision.
- Shares are not sold at the end; they are valued at the last closing price.
- The Sharpe ratio is computed from weekly returns, annualised, with a risk-free rate of 0.

## Project layout

```
src/ma_trading/
  data/        downloading and preparing prices and news
  prompts/     instructions for the agents
  agents.py    what every agent of the team sees and answers
  graphs.py    parallel and group chat strategies (LangGraph)
  llm.py       model calls
  schemas.py   format of the answers
  backtest.py  portfolio and weekly loop
  baselines.py buy and hold and the single agent
  records.py   saved decisions
  metrics.py   return, Sharpe ratio, drawdown, cost
  summary.py   counts of decisions
  report.py    comparison of the variants
  run.py       command line runner
  config.py    companies, dates, model and simulation settings
tests/         automated tests
results/       saved decisions and the report
docs/          project documentation (in Polish)
```
