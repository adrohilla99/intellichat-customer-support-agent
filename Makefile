.PHONY: install install-dev format lint typecheck test test-cov download-nltk train serve clean

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

format:
	black .
	ruff check --fix .

lint:
	ruff check .

typecheck:
	mypy app

test:
	pytest -q

test-cov:
	pytest --cov=app --cov-report=term-missing --cov-report=xml -q

download-nltk:
	python scripts/download_nltk_data.py

train:
	python scripts/train_model.py

serve:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage coverage.xml
