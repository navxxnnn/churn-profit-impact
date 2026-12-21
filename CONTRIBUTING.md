# Contributing

## Setup

Create a virtual environment and install the development dependencies from the repository root:

```bash
python -m pip install -e ".[dev]"
pre-commit install
```

## Workflow

1. Create a branch from `main`.
2. Make your changes and update relevant documentation.
3. Run `python -m ruff check .`, `python -m ruff format --check .`, and `python -m pytest`.
4. Open a pull request against `main` describing the change and its impact.

Tests use synthetic data and do not require the IBM dataset. Do not use synthetic performance or profit figures as business evidence.

## License

Contributions are licensed under the MIT License.
