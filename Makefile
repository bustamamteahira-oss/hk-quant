.PHONY: install test lint smoke

install:
	python -m pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests scripts

smoke:
	python -m hkrocket.cli sync-universe --dry-run
	python -m hkrocket.cli backfill-bars --limit 5 --dry-run
