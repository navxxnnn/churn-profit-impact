from pathlib import Path

import pandas as pd

from src.features import prepare

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_telco.csv"


def test_fixture_cleans_without_missing_values():
    df = prepare(pd.read_csv(FIXTURE))
    assert df.isna().sum().sum() == 0
    assert "customerID" not in df
    assert set(df["Churn"].unique()) <= {0, 1}


def test_blank_total_charges_become_zero():
    raw = pd.read_csv(FIXTURE)
    blanks = raw["TotalCharges"].astype(str).str.strip().isin(["", "nan"])
    assert blanks.sum() >= 1  # fixture deliberately contains blank TotalCharges
    out = prepare(raw)
    assert (out.loc[blanks, "TotalCharges"] == 0).all()


def test_engineered_features_present_and_valid():
    df = prepare(pd.read_csv(FIXTURE))
    for col in [
        "charges_per_month_of_tenure",
        "num_addon_services",
        "is_month_to_month",
        "has_autopay",
    ]:
        assert col in df
    assert df["num_addon_services"].between(0, 6).all()
    assert set(df["is_month_to_month"].unique()) <= {0, 1}
