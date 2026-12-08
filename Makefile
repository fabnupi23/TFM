.PHONY: help install lint format typecheck test check train api dashboard docker-up docker-down clean

PYTHON ?= python

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

install:  ## Install the package with dev and dashboard extras
	$(PYTHON) -m pip install -e ".[dev,dashboard]"
	pre-commit install

lint:  ## Ruff lint + format check
	ruff check src tests scripts dashboard
	ruff format --check src tests scripts dashboard

format:  ## Auto-format and fix lint issues
	ruff format src tests scripts dashboard
	ruff check --fix src tests scripts dashboard

typecheck:  ## Static type checking
	mypy

test:  ## Run the test suite with coverage
	pytest --cov --cov-report=term-missing

check: lint typecheck test  ## Everything CI runs

train:  ## Generate data and train every model
	iot-anomaly-train

api:  ## Run the API with auto-reload
	uvicorn iot_anomaly.api.main:app --reload

dashboard:  ## Run the Streamlit dashboard
	streamlit run dashboard/app.py

docker-up:  ## Build and start trainer + API + dashboard
	docker compose up --build

docker-down:  ## Stop the containers
	docker compose down

clean:  ## Remove caches (keeps data and models)
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
