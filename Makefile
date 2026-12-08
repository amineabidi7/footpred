.PHONY: reproduce test lint

# Reconstruit tout : environnement figé, données depuis le remote DVC, pipeline.
reproduce:
	uv sync --frozen
	uv run dvc pull
	uv run dvc repro

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .
