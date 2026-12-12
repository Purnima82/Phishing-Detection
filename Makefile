.PHONY: install train analyse explain test lint run all
install:
	pip install -r requirements-dev.txt
train:
	python -m ml.train
analyse:
	python -m ml.error_analysis
explain:
	python -m ml.explain
test:
	python -m pytest -q
lint:
	ruff check .
run:
	uvicorn api:app --reload --port 8000
all: train analyse explain test
