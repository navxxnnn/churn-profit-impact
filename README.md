# Customer Churn: Prediction + Profit Impact

[![CI](https://github.com/navxxnnn/churn-profit-impact/actions/workflows/ci.yml/badge.svg)](https://github.com/navxxnnn/churn-profit-impact/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

End-to-end DuckDB, scikit-learn, XGBoost, profit simulation, and Streamlit project
for predicting customer churn and estimating the financial impact of targeted
retention campaigns.

> ⚠️ Profit figures use business assumptions, not measured causal impact.
> Default interpretation: 30% save rate, $20 contact cost, 12 months retained value.
> Never report metrics from the synthetic sample data.

---

## Project structure

```
churn-profit-impact/
├── src/                  # Source package
│   ├── data.py           # Data loading + DuckDB export
│   ├── features.py       # Cleaning & feature engineering
│   ├── profit.py         # Campaign profit simulation
│   └── train.py          # Model training, comparison, profit curves
├── app/                  # Streamlit application
│   └── streamlit_app.py  # Interactive churn risk scorer
├── scripts/              # Utilities
│   └── generate_sample_data.py  # Synthetic Telco-schema data generator
├── tests/                # pytest suite
│   ├── conftest.py
│   ├── test_features.py
│   ├── test_pipeline.py
│   ├── test_profit.py
│   ├── test_sample_data.py
│   └── fixtures/         # Small CSV fixtures
├── config/               # Business assumptions (profit_config.yaml)
├── sql/                  # DuckDB exploratory queries
├── notebooks/            # Jupyter notebooks (.gitkeep)
├── .github/              # CI/CD, issue & PR templates
├── pyproject.toml        # Project metadata + ruff config
├── Dockerfile            # Containerised app
├── Makefile              # Common dev tasks
└── README.md
```

## Setup

1. Save the IBM Telco Customer Churn file as `data/raw/telco_churn.csv`.
2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   # or, for editable install with dev tools:
   make install
   ```

4. Run the pipeline:

   ```bash
   make train
   # or step by step:
   python -m src.data
   python -m src.train
   ```

5. Launch the Streamlit app:

   ```bash
   streamlit run app/streamlit_app.py
   ```

6. Run the test suite (no real dataset needed):

   ```bash
   make test
   ```

## Testing with synthetic sample data

`data/sample/telco_churn_sample.csv` contains 1,000 synthetic customers in the
IBM Telco schema (~26% churn, blank `TotalCharges` for tenure-0 customers). It
exists only to test the pipeline; never report metrics or profit figures from it.

```powershell
# Windows PowerShell
$env:CHURN_DATA="data/sample/telco_churn_sample.csv"
python -m src.train
streamlit run app/streamlit_app.py
Remove-Item Env:CHURN_DATA
```

```bash
# macOS/Linux
CHURN_DATA=data/sample/telco_churn_sample.csv python -m src.train
streamlit run app/streamlit_app.py
```

Regenerate or resize:

```bash
python scripts/generate_sample_data.py --rows 5000 --seed 7
```

## Profit assumptions

Edit `config/profit_config.yaml` to tune campaign economics:

- `save_rate`: probability a targeted churner is saved (default 0.30)
- `contact_cost`: cost per customer contacted (default $20.00)
- `value_months`: months of retained value per saved customer (default 12)

The training pipeline writes a profit curve to
`reports/figures/profit_curve.csv` sweeping targeting fractions from 2% to 50%.

## Docker

```bash
docker build -t churn-profit-impact .
docker run -p 8501:8501 churn-profit-impact
```

Then open http://localhost:8501.

## CI / Contributing

- Pull requests run lint + tests on Python 3.10, 3.11, and 3.12 via GitHub Actions.
- See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow.
- We use [ruff](https://docs.astral.sh/ruff/) for linting/formatting and
  [pre-commit](https://pre-commit.com/) for local hooks.

## License

[MIT License](LICENSE)
