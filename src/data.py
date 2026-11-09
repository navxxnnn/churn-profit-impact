"""Data loading. Set CHURN_DATA to point at a different CSV (e.g. the synthetic sample)."""
import os
from pathlib import Path

import pandas as pd

from src.features import prepare

RAW = Path("data/raw/telco_churn.csv")
SAMPLE = Path("data/sample/telco_churn_sample.csv")


def data_path() -> Path:
    return Path(os.environ.get("CHURN_DATA", RAW))


def load_data(path=None):
    path = Path(path) if path else data_path()
    if not path.exists():
        raise FileNotFoundError(
            f"No data at {path}. Place the IBM Telco CSV at {RAW}, or test with the synthetic sample: "
            f"set CHURN_DATA={SAMPLE}"
        )
    return prepare(pd.read_csv(path))


def main():
    import duckdb  # imported here so tests don't require duckdb

    path = data_path()
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    con = duckdb.connect("data/processed/churn.duckdb")
    con.execute(f"CREATE OR REPLACE TABLE customers AS SELECT * FROM read_csv_auto('{path.as_posix()}')")
    print(f"Loaded {con.execute('SELECT COUNT(*) FROM customers').fetchone()[0]:,} rows from {path}")


if __name__ == "__main__":
    main()
