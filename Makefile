.PHONY: install test lint typecheck clean build

install:
	pip install -e ".[redis,dev]"

test:
	python -m pytest tests/ -v

test-cov:
	python -m pytest tests/ --cov=src/llm_router --cov-report=html --cov-report=term-missing

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

typecheck:
	mypy src/

clean:
	rm -rf build/ dist/ *.egg-info/ .pytest_cache/ __pycache__/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name '*.pyc' -delete

build: clean
	python -m build

check: lint typecheck test
