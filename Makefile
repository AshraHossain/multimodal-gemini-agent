.PHONY: setup dev test lint eval eval-live check docker-build atlas-up atlas-down

setup:
	uv sync

dev:
	uv run uvicorn app.main:app --reload

lint:
	uv run ruff check .

test:
	uv run pytest --cov=app --cov-report=term-missing --cov-fail-under=80

eval:
	uv run python -m app.eval

eval-live:
	uv run python -m app.eval --live

check: lint test eval

docker-build:
	docker build -t multimodal-gemini-agent:latest .

atlas-up:
	docker compose --profile atlas-local up -d --wait atlas-local

atlas-down:
	docker compose --profile atlas-local down
