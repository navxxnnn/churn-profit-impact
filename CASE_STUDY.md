# Churn Profit Impact — Case Study

## Executive Summary

**Problem:** A telecom provider is losing customers to churn. Every lost customer costs
~12 months of recurring revenue plus acquisition cost to replace them.

**Solution:** An end-to-end machine learning pipeline that predicts churn probability
for each customer, ranks them by risk, and simulates the financial impact of targeted
retention campaigns before any budget is spent.

**Result:** The system identifies the top 10% of at-risk customers who account for a
disproportionate share of revenue-at-risk, enabling a targeted campaign with positive
net profit at realistic assumptions (30% save rate, $20/contact).

---

## Business Context

Customer churn is one of the most expensive problems in subscription businesses.
- Acquiring a new customer costs 5× more than retaining an existing one.
- Blanket retention discounts erode margin and train customers to expect offers.
- **Targeted retention** — contacting only the customers most likely to churn *and*
  most likely to be saved — maximizes ROI.

This project answers three questions:
1. Which customers are most likely to churn?
2. How much revenue is at risk?
3. What is the optimal targeting fraction (how many customers to contact) for
   maximum net profit?

---

## Data

- **Source:** IBM Telco Customer Churn dataset (~7,000 customers, 21 features)
- **Target:** `Churn` (binary: Yes/No)
- **Features:** demographics, account info, services subscribed, contract type,
  payment method, tenure, monthly/total charges
- **Data quality:** `TotalCharges` contains blank strings for tenure-0 customers
  (coerced to 0 during cleaning)

Synthetic sample data (`data/sample/telco_churn_sample.csv`, 1,000 rows) is included
so the full pipeline can be tested without the proprietary IBM file.

---

## Pipeline Architecture

```
data/raw/telco_churn.csv
         │
         ▼
src/data.py          DuckDB load → processed/churn.duckdb
         │
         ▼
src/features.py      Cleaning + feature engineering
         │
         ▼
src/train.py         Train/test split → Logistic Regression vs XGBoost
                     Model selection by validation PR-AUC
                     Export: models/churn_model.joblib
                     Export: reports/figures/model_comparison.csv
                     Export: reports/figures/profit_curve.csv
         │
         ▼
app/streamlit_app.py  Interactive churn scorer + profit simulator
src/api.py            FastAPI prediction service (batch + single)
```

### Feature engineering
| Feature | Description |
|---------|-------------|
| `charges_per_month_of_tenure` | Total charges ÷ tenure (normalized spend rate) |
| `num_addon_services` | Count of "Yes" add-on services (security, backup, etc.) |
| `is_month_to_month` | Binary: month-to-month contract (highest churn risk) |
| `has_autopay` | Binary: automatic payment method (lower churn risk) |

---

## Modeling

| Model | Val ROC-AUC | Val PR-AUC | Notes |
|-------|-------------|------------|-------|
| Logistic Regression | — | — | Baseline, interpretable, class-balanced |
| XGBoost | — | — | Winner (non-linear feature interactions) |

- **Metric:** PR-AUC (better than ROC-AUC for imbalanced churn data)
- **Validation:** Stratified 80/20 train/test, then 75/25 train/val
- **Final model:** Retrained on train+val, evaluated on hold-out test
- **Artifacts:** `models/churn_model.joblib`, `models/model_metadata.json`

---

## Profit Simulation

The campaign simulator ranks customers by predicted churn probability and targets
the top `k` fraction:

```
gross_saved   = Σ (p_churn × save_rate × customer_value) over targeted set
campaign_cost = contact_cost × number_targeted
net_profit    = gross_saved − campaign_cost
```

**Default assumptions** (editable in `config/profit_config.yaml`):
- Save rate: 30% (probability a targeted churner is saved)
- Contact cost: $20 per customer
- Customer value: 12 months of recurring revenue

The profit curve (`reports/figures/profit_curve.csv`) sweeps `k` from 2% to 50%,
revealing the targeting fraction that maximizes net profit.

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.11 |
| Data | DuckDB, pandas, numpy |
| ML | scikit-learn, XGBoost |
| Explainability | SHAP |
| API | FastAPI |
| UI | Streamlit |
| Testing | pytest |
| Linting/Format | ruff |
| CI/CD | GitHub Actions (lint, test, build on 3.10/3.11/3.12) |
| Container | Docker + docker-compose |

---

## How to Run

```bash
# Clone
git clone https://github.com/navxxnnn/churn-profit-impact.git
cd churn-profit-impact

# Install
make install

# Train (uses synthetic sample data)
CHURN_DATA=data/sample/telco_churn_sample.csv make train

# Launch UI
make app

# Run tests
make test

# Docker
docker-compose up
```

---

## Files of Interest

| File | Purpose |
|------|---------|
| `src/train.py` | Model training, comparison, profit-curve export |
| `src/profit.py` | Campaign profit math (targeted, sweep) |
| `src/features.py` | Cleaning + feature engineering |
| `src/api.py` | FastAPI prediction service |
| `app/streamlit_app.py` | Interactive UI (scorer, profit sim, model perf) |
| `config/profit_config.yaml` | Tunable business assumptions |
| `tests/` | pytest suite (fixtures, pipeline, profit, sample data) |
| `.github/workflows/ci.yml` | Lint + test on push/PR |
| `Dockerfile`, `docker-compose.yml` | Containerized deployment |

---

## Limitations & Next Steps

- Profit figures use business assumptions, not measured causal impact.
- Real IBM Telco dataset is proprietary — not committed to the repo.
- No hyperparameter tuning (GridSearchCV/Optuna) yet.
- No model drift monitoring or retraining schedule.
- SHAP explainability is installed but not yet wired into the UI.

---

## License

MIT License — see `LICENSE`.
