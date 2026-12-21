"""Model training, comparison, and profit-curve generation.

Trains Logistic Regression and XGBoost candidates, selects the best by
validation PR-AUC, refits on train+val, evaluates on hold-out test, and
exports the model, a comparison table, and a profit curve.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data import load_data
from src.profit import sweep

SEED = 42


def build_pipeline(X: pd.DataFrame, model) -> Pipeline:
    """Build a preprocessing + model pipeline.

    Numeric columns are standardised; categorical columns are one-hot encoded
    with handling for unknown categories at inference time.

    Args:
        X: Feature DataFrame used to infer numeric vs categorical columns.
        model: A scikit-learn compatible estimator.

    Returns:
        An unfitted :class:`sklearn.pipeline.Pipeline`.
    """
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(include="object").columns.tolist()
    return Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", StandardScaler(), num_cols),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                    ],
                    remainder="drop",
                ),
            ),
            ("m", model),
        ]
    )


def main(path: Optional[str] = None, out_dir: str = ".") -> dict:
    """Train models, select the best, and export artifacts.

    Args:
        path: Optional path to input CSV. Defaults to the ``CHURN_DATA`` env
            var or ``data/raw/telco_churn.csv``.
        out_dir: Output directory for models and reports.

    Returns:
        Metadata dict with ``winner``, ``test_roc_auc``, and ``test_pr_auc``.
    """
    out = Path(out_dir)
    df = load_data(path)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.25, stratify=y_train, random_state=SEED
    )

    candidates = {
        "logistic": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=SEED
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=SEED,
        ),
    }

    rows = []
    fitted = {}
    for name, model in candidates.items():
        pipe = build_pipeline(X_tr, model)
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_val)[:, 1]
        fitted[name] = pipe
        rows.append(
            {
                "model": name,
                "val_roc_auc": roc_auc_score(y_val, proba),
                "val_pr_auc": average_precision_score(y_val, proba),
            }
        )

    results = pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False)
    winner = results.iloc[0]["model"]
    model = fitted[winner].fit(
        pd.concat([X_tr, X_val]), pd.concat([y_tr, y_val])
    )
    test_proba = model.predict_proba(X_test)[:, 1]

    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "reports" / "figures").mkdir(parents=True, exist_ok=True)

    joblib.dump(model, out / "models" / "churn_model.joblib")
    results.to_csv(out / "reports" / "figures" / "model_comparison.csv", index=False)

    monthly_value = X_test["MonthlyCharges"].to_numpy() * 12
    sweep(test_proba, monthly_value).to_csv(
        out / "reports" / "figures" / "profit_curve.csv", index=False
    )

    meta = {
        "winner": winner,
        "test_roc_auc": roc_auc_score(y_test, test_proba),
        "test_pr_auc": average_precision_score(y_test, test_proba),
    }
    (out / "models" / "model_metadata.json").write_text(
        json.dumps(meta, indent=2)
    )
    print(results.to_string(index=False))
    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    main()
