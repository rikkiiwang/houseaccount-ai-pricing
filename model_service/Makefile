.PHONY: install lint test train eval serve

install:
	pip install -e ".[dev]"

lint:
	ruff check pricing tests

test:
	pytest -q

# --use-tfidf is the shipped v0.2.0 config (blended MAPE 10.90%). Without it you get
# the base model (~11.02%) — still beats baseline, but not the documented shipped model.
train:
	python -m pricing.train --data ../data/raw/houseaccount_pricing_sample.csv --out artifacts/ --use-tfidf

eval:
	python -m pricing.eval --data ../data/raw/houseaccount_pricing_sample.csv --model artifacts/ --use-tfidf

serve:
	uvicorn pricing.api:app --host 0.0.0.0 --port 8001 --reload
