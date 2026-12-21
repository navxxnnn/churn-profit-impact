"""Feature engineering for the Telco churn dataset.

Cleans raw IBM Telco Customer Churn data and engineers derived features
used by the training pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ADDONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

AUTOPAY_METHODS = ["Bank transfer (automatic)", "Credit card (automatic)"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco data and engineer derived features.

    Args:
        df: Raw DataFrame in IBM Telco Customer Churn schema.

    Returns:
        Copy of ``df`` with:
        - ``TotalCharges`` coerced to numeric (blanks → 0)
        - ``Churn`` mapped to int (Yes → 1, No → 0)
        - ``customerID`` dropped
        - ``charges_per_month_of_tenure`` added
        - ``num_addon_services`` added
        - ``is_month_to_month`` added
        - ``has_autopay`` added
    """
    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    if "Churn" in df.columns:
        df["Churn"] = (df["Churn"] == "Yes").astype(int)

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    tenure = df["tenure"].replace(0, np.nan)
    df["charges_per_month_of_tenure"] = (df["TotalCharges"] / tenure).fillna(
        df["MonthlyCharges"]
    )

    addon_cols = [c for c in ADDONS if c in df.columns]
    df["num_addon_services"] = df[addon_cols].eq("Yes").sum(axis=1)

    df["is_month_to_month"] = df["Contract"].eq("Month-to-month").astype(int)

    df["has_autopay"] = df["PaymentMethod"].isin(AUTOPAY_METHODS).astype(int)

    return df
