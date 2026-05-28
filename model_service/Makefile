.PHONY: install lint test train eval serve

install:
	pip install -e ".[dev]"

lint:
	ruff check pricing tests

test:
	pytest -q

train:
	python -m pricing.train --data ../data/raw/houseaccount_pricing_sample.csv --out artifacts/

eval:
	python -m pricing.eval --data ../data/raw/houseaccount_pricing_sample.csv --model artifacts/

serve:
	uvicorn pricing.api:app --host 0.0.0.0 --port 8001 --reload
