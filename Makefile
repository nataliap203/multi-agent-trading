.PHONY: install fmt lint typecheck test check run prices news inputs buy-and-hold trial single-agent trial-parallel parallel trial-group-chat group-chat summary report clean

install:
	uv sync
	uv run pre-commit install

fmt:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff format --check .
	uv run ruff check .

typecheck:
	uv run ty check

test:
	uv run pytest --cov

check: lint typecheck test

prices:
	uv run python -m ma_trading.data.prices

news:
	uv run python -m ma_trading.data.news

# Example: make inputs TICKER=DHI DATE=2026-08-10
inputs:
	@uv run python -m ma_trading.data.show_inputs $(TICKER) $(DATE)

buy-and-hold:
	@uv run python -m ma_trading.baselines

# Calls the real model and costs money; it asks before the first call.
# A changed prompt needs a new number: make trial RUN=2
RUN ?= 1
trial:
	@uv run python -m ma_trading.run single_agent --run $(RUN) --tickers AAPL --start 2026-06-08 --end 2026-06-29

# All companies over the whole test period, with metrics. Costs money; it asks before the first call.
# The next run of an experiment: make single-agent RUN=2
single-agent:
	@uv run python -m ma_trading.run single_agent --run $(RUN)

# The parallel strategy: four model calls per decision. Same arguments as for the single agent.
trial-parallel:
	@uv run python -m ma_trading.run parallel --run $(RUN) --tickers AAPL --start 2026-06-08 --end 2026-06-29

parallel:
	@uv run python -m ma_trading.run parallel --run $(RUN)

# The group chat: four or seven model calls per decision.
trial-group-chat:
	@uv run python -m ma_trading.run group_chat --run $(RUN) --tickers AAPL --start 2026-06-08 --end 2026-06-29

group-chat:
	@uv run python -m ma_trading.run group_chat --run $(RUN)

# Counts BUY, HOLD, SELL and transactions, e.g. make summary FILE=results/buy_and_hold_run1.jsonl
FILE ?= results/single_agent_run1.jsonl
summary:
	@uv run python -m ma_trading.summary $(FILE)

# Tables and chart in results/report/; calls no model. RUN picks the single agent run.
report:
	@uv run python -m ma_trading.report --run $(RUN)

clean:
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache -o -name .mypy_cache \) -not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf .coverage coverage.xml htmlcov dist build *.egg-info
