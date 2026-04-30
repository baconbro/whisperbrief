.PHONY: install install-linux install-mac test verify-privacy lint run clean

install:
	pip install -e ".[dev]"

install-linux:
	pip install -e ".[dev,linux,hotkey]"

install-mac:
	pip install -e ".[dev,mac,hotkey,menubar]"

test:
	pytest

verify-privacy:
	python tools/lint_privacy.py
	pytest tests/test_privacy.py -v

lint:
	ruff check whisperbrief tests tools

run:
	python -m whisperbrief start

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
