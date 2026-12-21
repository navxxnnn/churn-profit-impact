"""End-to-end smoke test on synthetic data: train -> save -> reload -> score."""

import joblib
import pandas as pd
from generate_sample_data import generate

from src.features import prepare
from src.train import main as train


def test_train_end_to_end(tmp_path):
    csv = tmp_path / "sample.csv"
    generate(600, seed=0).to_csv(csv, index=False)
    meta = train(path=csv, out_dir=tmp_path)

    assert meta["winner"] in {"logistic", "xgboost"}
    assert 0.5 < meta["test_roc_auc"] <= 1.0  # better than random on learnable synthetic signal
    for f in [
        "models/churn_model.joblib",
        "models/model_metadata.json",
        "reports/figures/model_comparison.csv",
        "reports/figures/profit_curve.csv",
    ]:
        assert (tmp_path / f).exists()

    model = joblib.load(tmp_path / "models/churn_model.joblib")
    p = model.predict_proba(prepare(generate(20, seed=9)).drop(columns="Churn"))[:, 1]
    assert ((p >= 0) & (p <= 1)).all()

    curve = pd.read_csv(tmp_path / "reports/figures/profit_curve.csv")
    assert {"k", "net_profit"} <= set(curve.columns)
