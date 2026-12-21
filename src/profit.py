"""Profit simulation for targeted churn-retention campaigns.

Ranks customers by churn probability, targets the top ``k`` fraction,
and computes gross saved, campaign cost, and net profit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

DEFAULT_CONFIG = Path("config/profit_config.yaml")


@dataclass(frozen=True)
class ProfitConfig:
    save_rate: float = 0.30
    contact_cost: float = 20.0
    value_months: int = 12
    k_min: float = 0.02
    k_max: float = 0.50
    k_step: float = 0.02

    def __post_init__(self):
        if not 0 <= self.save_rate <= 1 or self.contact_cost < 0 or self.value_months < 1:
            raise ValueError("Invalid campaign assumptions")
        if not 0 < self.k_min <= self.k_max <= 1 or not 0 < self.k_step <= 1:
            raise ValueError("Invalid targeting range")


def load_config(path: str | Path = DEFAULT_CONFIG) -> ProfitConfig:
    """Load and validate campaign assumptions from YAML."""
    with Path(path).open(encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    return ProfitConfig(**config.get("campaign", {}), **config.get("sweep", {}))


def targeting_fractions(config: ProfitConfig) -> np.ndarray:
    """Return configured targeting fractions, including the upper bound."""
    values = np.arange(config.k_min, config.k_max, config.k_step)
    return np.unique(np.round(np.append(values, config.k_max), 10))


def campaign_profit(
    p: np.ndarray,
    value: np.ndarray,
    k: float = 0.10,
    save_rate: float = 0.30,
    cost: float = 20.0,
) -> dict[str, float]:
    """Compute net profit for a targeted retention campaign.

    Customers are ranked by descending churn probability and the top ``k``
    fraction is targeted. Gross saved = sum(p * save_rate * value) over the
    targeted set. Campaign cost = cost * number targeted. Net = gross - cost.

    Args:
        p: Churn probabilities for each customer (values in [0, 1]).
        value: Estimated customer value (e.g. 12-month revenue).
        k: Fraction of customers to target (default 0.10).
        save_rate: Probability a targeted churner is saved (default 0.30).
        cost: Cost per contact in dollars (default 20.0).

    Returns:
        Dict with ``targeted``, ``gross_saved``, ``campaign_cost``,
        and ``net_profit`` keys.

    Raises:
        ValueError: If ``p`` and ``value`` have different lengths or are empty.
    """
    p = np.asarray(p, dtype=float)
    value = np.asarray(value, dtype=float)

    if len(p) != len(value) or len(p) == 0:
        raise ValueError("p and value must be equal-length, non-empty arrays")
    if p.ndim != 1 or value.ndim != 1 or not np.isfinite(p).all() or not np.isfinite(value).all():
        raise ValueError("p and value must be finite one-dimensional arrays")
    if ((p < 0) | (p > 1)).any() or (value < 0).any():
        raise ValueError("Probabilities must be in [0, 1] and values nonnegative")
    if not 0 <= k <= 1 or not 0 <= save_rate <= 1 or cost < 0:
        raise ValueError("Invalid targeting fraction, save rate, or cost")

    n = max(1, int(len(p) * k)) if k > 0 else 0
    idx = np.argsort(-p, kind="stable")[:n]

    gross = float((p[idx] * save_rate * value[idx]).sum())
    spend = float(cost * n)

    return {
        "targeted": n,
        "gross_saved": gross,
        "campaign_cost": spend,
        "net_profit": gross - spend,
    }


def sweep(
    p: np.ndarray,
    value: np.ndarray,
    ks: Optional[np.ndarray] = None,
    **kw,
) -> pd.DataFrame:
    """Sweep campaign profit over a range of targeting fractions ``k``.

    Args:
        p: Churn probabilities for each customer.
        value: Estimated customer value.
        ks: Array of ``k`` values to sweep. Defaults to
            ``np.arange(0.02, 0.51, 0.02)``.
        **kw: Additional keyword arguments passed to :func:`campaign_profit`.

    Returns:
        DataFrame with columns ``k``, ``targeted``, ``gross_saved``,
        ``campaign_cost``, and ``net_profit``.
    """
    if ks is None:
        ks = np.arange(0.02, 0.51, 0.02)

    rows = [{"k": float(k), **campaign_profit(p, value, float(k), **kw)} for k in ks]
    return pd.DataFrame(rows)
