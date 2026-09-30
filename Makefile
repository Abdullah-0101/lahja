.PHONY: install dev chat test lint format typecheck eval eval-text eval-check docker-build up

HOST ?= 127.0.0.1
PORT ?= 8000
MIN_SUCCESS ?= 0.85

install:  ## Install all dependencies (runtime, dev, eval)
	uv sync

dev: install  ## Run the server with auto-reload; open http://localhost:8000
	uv run uvicorn lahja.api.app:app --reload --reload-dir src --host $(HOST) --port $(PORT)

chat:  ## Text-only chat with the agent in the terminal
	uv run python -m lahja.cli

test:  ## Unit tests (offline, no API keys needed)
	uv run pytest -q

lint:  ## Ruff lint + format check + mypy
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy

eval:  ## Full evaluation: text mode (all scenarios) + audio mode (subset) -> evals/reports/latest
	uv run python -m evals.runner --mode all

eval-text:  ## Text-mode evaluation only (needs only ANTHROPIC_API_KEY)
	uv run python -m evals.runner --mode text

eval-check:  ## Fail if the latest report's success rate is below MIN_SUCCESS
	uv run python -m evals.runner.check --min-success $(MIN_SUCCESS)

docker-build:
	docker compose build

up:  ## Run in Docker on http://localhost:8000
	docker compose up --build
