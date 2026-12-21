"""Data loading and processing.

Set the ``CHURN_DATA`` environment variable to point at a different CSV
(e.g. the synthetic sample) instead of the default IBM Telco file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import pandas as pd

from src.features import prepare

RAW = Path("data/raw/telco_churn.csv")
SAMPLE = Path("data/sample/telco_churn_sample.csv")


def data_path() -> Path:
    """Return the data file path from the ``CHURN_DATA`` env var or default."""
    return Path(os.environ.get("CHURN_DATA", str(RAW)))


def load_data(path: Optional[str | Path] = None) -> pd.DataFrame:
    """Load and prepare the churn dataset.

    Args:
        path: Optional path to a CSV file. Defaults to the ``CHURN_DATA``
            environment variable or ``data/raw/telco_churn.csv``.

    Returns:
        Prepared DataFrame with engineered features and ``Churn`` as int target.

    Raises:
        FileNotFoundError: If the resolved data file does not exist.
    """
    resolved = Path(path) if path else data_path()
    if not resolved.exists():
        raise FileNotFoundError(
            f"No data at {resolved}. Place the IBM Telco CSV at {RAW}, "
            f"or test with the synthetic sample: set CHURN_DATA={SAMPLE}"
        )
    return prepare(pd.read_csv(resolved))


def main() -> None:
    """Load data into a local DuckDB database (``data/processed/churn.duckdb``)."""
    import duckdb  # imported here so tests don't require duckdb

    path = data_path()
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    con = duckdb.connect("data/processed/churn.duckdb")
    con.execute(
        f"CREATE OR REPLACE TABLE customers AS "
        f"SELECT * FROM read_csv_auto('{path.as_posix()}')"
    )
    count = con.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    print(f"Loaded {count:,} rows from {path}")


if __name__ == "__main__":
    main()
