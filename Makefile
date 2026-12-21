.PHONY: install test lint format train app clean help

PYTHON ?= python

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install package and dev dependencies in editable mode
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

test: ## Run the test suite
	$(PYTHON) -m pytest -q

lint: ## Run ruff lint and format check
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format: ## Auto-fix lint issues and format code
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

train: ## Run the full training pipeline (data -> model -> profit curve)
	$(PYTHON) -m src.data
	$(PYTHON) -m src.train

app: ## Launch the Streamlit app
	streamlit run app/streamlit_app.py

clean: ## Remove generated artifacts and caches
	rm -rf .venv __pycache__ *.pyc .pytest_cache .ruff_cache \
		data/processed models reports/figures .streamlit/secrets.toml \
		*.duckdb *.joblib
