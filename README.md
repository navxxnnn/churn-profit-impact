# Churn Profit Impact

Predict customer churn and explore the estimated economics of targeted retention campaigns. The project includes a training pipeline, a Streamlit dashboard, and a FastAPI scoring service.

[![CI](https://github.com/navxxnnn/churn-profit-impact/actions/workflows/ci.yml/badge.svg)](https://github.com/navxxnnn/churn-profit-impact/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[Live demo](https://churn-profit-impact-pmuawxjgsitsbfnj7ruyi4.streamlit.app/) · [Case study](CASE_STUDY.md) · [API reference](docs/API.md)

## Quick start

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
# Activate: .venv\Scripts\Activate.ps1 on PowerShell
# Activate: source .venv/bin/activate on macOS/Linux
python -m pip install -e ".[dev]"
```

Train using the included synthetic data for a local demonstration:

```bash
python -m src.train --data data/sample/telco_churn_sample.csv
```

The default input is `data/raw/telco_churn.csv`. To use the included sample, set the input explicitly:

```bash
# macOS/Linux
CHURN_DATA=data/sample/telco_churn_sample.csv python -m src.train
```

```powershell
# PowerShell
$env:CHURN_DATA = "data/sample/telco_churn_sample.csv"
python -m src.train
Remove-Item Env:CHURN_DATA
```

Then launch the dashboard or API:

```bash
streamlit run app/streamlit_app.py
uvicorn src.api:app --reload
```

Open the Streamlit URL printed in the terminal, or visit [API docs](http://localhost:8000/docs). The dashboard can also train the included sample when no model exists. Synthetic predictions are illustrative; sample performance and profit figures are not business results.

## How it works

1. `src.data` loads the Telco schema and can export raw data to DuckDB (`python -m src.data`).
2. `src.features` cleans charges and derives tenure, service, contract, and payment features.
3. `src.train` compares logistic regression and XGBoost on a validation split using average precision, refits the winner, and evaluates on a held out test split.
4. `src.profit` estimates retained revenue and contact costs across targeting fractions.

Training writes a model and metadata to `models/` and a comparison to `reports/figures/`. For a user supplied dataset it also writes campaign scores and a profit curve. The included sample omits performance and financial results. Generated files are ignored by Git. Use only trusted model files with joblib.

## Campaign assumptions

Edit `config/profit_config.yaml` to set the save rate, contact cost, retained months, and targeting range. The dashboard controls override these defaults for interactive exploration.

For each targeted customer, expected retained revenue is:

```text
churn probability × save rate × monthly charge × retained months
```

Net estimate = total expected retained revenue − contacts × contact cost. This is a revenue based scenario, not measured profit or causal lift; it excludes margin, offer costs beyond the contact cost, and uncertainty in the assumptions. Ranking by churn probability does not necessarily maximize value when customer values differ.

## Docker

```bash
docker compose build
docker compose run --rm -e CHURN_DATA=data/sample/telco_churn_sample.csv app python -m src.train
docker compose up
```

Open [Streamlit](http://localhost:8501) or [API docs](http://localhost:8000/docs). Compose mounts local data, models, and reports so both services share the trained model.

## Development

```bash
python -m pytest
python -m ruff check .
python -m ruff format --check .
pre-commit install
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow. CI runs lint, tests, coverage reporting, and a package build on pushes and pull requests to main.

## Limitations

- Synthetic data is provided for demonstration and pipeline checks only.
- Churn probabilities may need calibration before financial use.
- The model does not estimate whether an offer changes a customer's behavior.
- No drift monitoring or retraining schedule is included.

## License

MIT. See [LICENSE](LICENSE).
