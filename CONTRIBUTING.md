# Contributing to churn-profit-impact

Thanks for your interest! This is an end-to-end customer churn prediction project
with profit impact simulation. Here's how to get involved.

## Getting started

1. **Fork** the repository and clone your fork:

   ```bash
   git clone https://github.com/<your-username>/churn-profit-impact.git
   cd churn-profit-impact
   ```

2. **Create a virtual environment** and install dependencies:

   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate

   make install
   ```

3. **Install pre-commit hooks** (runs ruff + mypy on every commit):

   ```bash
   pre-commit install
   ```

## Workflow

1. Create a branch from `main`: `git checkout -b feature/your-feature`
2. Make your changes.
3. Run the checks: `make lint` and `make test`
4. Commit with a clear message.
5. Push and open a pull request against `main`.

## Code style

- We use [ruff](https://docs.astral.sh/ruff/) for linting and formatting.
- Line length: 100.
- Type hints are preferred on new public functions.
- Add docstrings to public functions and modules.

## Testing

Run the full suite:

```bash
make test
```

Tests use synthetic data in `tests/fixtures/` and `scripts/generate_sample_data.py`,
so no real IBM Telco dataset is required.

## Releasing

Maintainers create a Git tag (`git tag v0.1.0 && git push --tags`) which triggers
the Release workflow to build and publish to TestPyPI.

## License

By contributing, you agree your contributions are licensed under the MIT License.
