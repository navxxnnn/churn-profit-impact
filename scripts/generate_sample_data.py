"""Generate SYNTHETIC customer data in the IBM Telco Customer Churn schema.

This is fake data for testing the pipeline only. It is not the IBM dataset and
must not be used to report real model performance or business results.

Usage:
    python scripts/generate_sample_data.py                 # 1,000 rows
    python scripts/generate_sample_data.py --rows 5000 --seed 7 --out data/sample/my.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(n_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_rows

    def pick(options, probs):
        return rng.choice(options, size=n, p=probs)

    gender = pick(["Male", "Female"], [0.5, 0.5])
    senior = rng.binomial(1, 0.16, n)
    partner = pick(["Yes", "No"], [0.48, 0.52])
    dependents = np.where(
        partner == "Yes", pick(["Yes", "No"], [0.5, 0.5]), pick(["Yes", "No"], [0.1, 0.9])
    )
    contract = pick(["Month-to-month", "One year", "Two year"], [0.55, 0.21, 0.24])

    # Longer contracts -> longer tenure
    tenure_mean = np.select([contract == "Month-to-month", contract == "One year"], [18, 40], 56)
    tenure = np.clip(rng.normal(tenure_mean, 15), 1, 72).round().astype(int)
    tenure[rng.random(n) < 0.015] = 0  # brand-new customers (blank TotalCharges edge case)

    phone = pick(["Yes", "No"], [0.9, 0.1])
    multiple = np.where(phone == "No", "No phone service", pick(["Yes", "No"], [0.42, 0.58]))
    internet = pick(["DSL", "Fiber optic", "No"], [0.34, 0.44, 0.22])

    addons = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    addon_probs = [0.35, 0.42, 0.42, 0.35, 0.48, 0.48]
    addon_cols = {}
    for col, p in zip(addons, addon_probs):
        addon_cols[col] = np.where(
            internet == "No", "No internet service", np.where(rng.random(n) < p, "Yes", "No")
        )

    paperless = pick(["Yes", "No"], [0.59, 0.41])
    payment = pick(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        [0.34, 0.23, 0.22, 0.21],
    )

    # Monthly charges driven by services
    n_addons = sum((addon_cols[c] == "Yes").astype(int) for c in addons)
    base = np.select([internet == "Fiber optic", internet == "DSL"], [70, 45], 20)
    monthly = base + 5 * n_addons + np.where(multiple == "Yes", 5, 0) + rng.normal(0, 4, n)
    monthly = np.clip(monthly, 18.25, 118.75).round(2)

    total = (monthly * tenure * rng.uniform(0.95, 1.05, n)).round(2)
    total_str = np.where(tenure == 0, " ", total.astype(str))  # mimic IBM blank-string issue

    # Churn: logistic function of known risk drivers
    logit = (
        -1.6
        + 1.3 * (contract == "Month-to-month")
        - 0.9 * (contract == "Two year")
        - 0.035 * tenure
        + 0.8 * (internet == "Fiber optic")
        + 0.6 * (payment == "Electronic check")
        + 0.4 * (paperless == "Yes")
        + 0.35 * senior
        - 0.45 * (addon_cols["TechSupport"] == "Yes")
        - 0.40 * (addon_cols["OnlineSecurity"] == "Yes")
        + 0.012 * (monthly - 65)
        + rng.normal(0, 0.5, n)
    )
    churn = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")

    ids = [f"{rng.integers(1000, 9999)}-SYN{i:05d}" for i in range(n)]

    df = pd.DataFrame(
        {
            "customerID": ids,
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            **addon_cols,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total_str,
            "Churn": churn,
        }
    )
    return df


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/sample/telco_churn_sample.csv")
    a = ap.parse_args()
    df = generate(a.rows, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(
        f"Wrote {len(df):,} SYNTHETIC rows to {a.out} | churn rate {(df.Churn == 'Yes').mean():.1%} "
        f"| tenure-0 rows {(df.tenure == 0).sum()}"
    )


if __name__ == "__main__":
    main()
