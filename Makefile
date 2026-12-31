PY ?= .venv/bin/python

.PHONY: install data backtest report plan api check docker

install:  ## Everything, including PyTorch and Chronos-3
	python3 -m venv .venv
	$(PY) -m pip install -c requirements.lock -e ".[models,deep,dev]"

data:  ## Download M5 (48 MB) and prepare three stores
	.venv/bin/demand data

backtest:  ## All models, five cutoffs; about 40 minutes with a small GPU
	.venv/bin/demand backtest

report:  ## results/results.json and the figures
	.venv/bin/demand evaluate

plan:  ## The nightly job: forecasts and margins for the API, 5 minutes with a small GPU
	.venv/bin/demand plan

api:  ## http://localhost:8000/docs
	.venv/bin/demand serve

check:  ## The same checks as in CI
	.venv/bin/ruff check src tests
	.venv/bin/ruff format --check src tests
	.venv/bin/mypy
	$(PY) -m pytest

docker:
	docker build -t demand-forecasting .
