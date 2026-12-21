# Architecture Decision Records

## ADR-001: Use scikit-learn Pipeline + ColumnTransformer

**Status:** Accepted

**Context:** The model needs to handle both numeric and categorical features with
different preprocessing, and must apply identical transforms at training and
inference time to avoid leakage.

**Decision:** Wrap StandardScaler + OneHotEncoder in a ColumnTransformer inside a
scikit-learn Pipeline, so `.fit()` and `.predict_proba()` apply consistent
preprocessing automatically.

**Consequences:**
- ✅ No train/test skew from manual preprocessing
- ✅ Single `joblib.dump` artifact contains preprocessing + model
- ✅ Easy to swap models (LogisticRegression ↔ XGBoost)
- ⚠️ OneHotEncoder output column names are opaque (mitigated by not relying on them)

## ADR-002: PR-AUC over ROC-AUC for model selection

**Status:** Accepted

**Context:** Churn data is imbalanced (~26% churn). ROC-AUC can be overly
optimistic when the negative class dominates.

**Decision:** Use average precision (PR-AUC) as the primary model selection metric,
with ROC-AUC reported for reference.

**Consequences:**
- ✅ More informative for imbalanced binary classification
- ✅ Directly relates to precision at relevant recall operating points
- ⚠️ Less familiar to some stakeholders than ROC-AUC (explained in README)

## ADR-003: Synthetic sample data for CI/tests

**Status:** Accepted

**Context:** The real IBM Telco dataset is proprietary and cannot be committed to a
public repo, but CI needs to run without it.

**Decision:** Include `scripts/generate_sample_data.py` to create a 1,000-row
synthetic dataset in the same schema, used by tests and CI.

**Consequences:**
- ✅ Fully reproducible CI without proprietary data
- ✅ Developers can run the full pipeline locally immediately
- ⚠️ Synthetic data may not perfectly match real-world distributions (documented)

## ADR-004: FastAPI + Streamlit dual interface

**Status:** Accepted

**Context:** Need both a technical API (for integration) and a business UI (for
demoing to stakeholders).

**Decision:** Expose predictions via FastAPI (`src/api.py`) and provide a
Streamlit frontend (`app/streamlit_app.py`).

**Consequences:**
- ✅ API can be containerized and deployed independently
- ✅ Streamlit provides instant demo for non-technical reviewers
- ⚠️ Two entry points to maintain (mitigated by shared `src.features.prepare`)
