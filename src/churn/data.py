"""Data layer: generate a synthetic churn dataset and load it."""
from pathlib import Path

import numpy as np
import pandas as pd


def generate_churn_data(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "tenure_months": rng.integers(1, 72, n_rows),
            "monthly_charges": rng.normal(70, 25, n_rows).clip(20, 150).round(2),
            "support_calls": rng.poisson(1.5, n_rows),
            "late_payments": rng.poisson(0.7, n_rows),
            "contract_type": rng.choice(
                ["month-to-month", "one-year", "two-year"], n_rows, p=[0.55, 0.25, 0.20]
            ),
            "payment_method": rng.choice(
                ["card", "bank_transfer", "cash"], n_rows, p=[0.5, 0.35, 0.15]
            ),
        }
    )
    # Hidden "true" rule that generates churn (what the model must learn)
    logit = (
        -1.0
        - 0.04 * df["tenure_months"]
        + 0.02 * df["monthly_charges"]
        + 0.35 * df["support_calls"]
        + 0.45 * df["late_payments"]
        + np.where(df["contract_type"] == "month-to-month", 1.0, 0.0)
        - np.where(df["contract_type"] == "two-year", 0.8, 0.0)
    )
    prob = 1 / (1 + np.exp(-logit))
    df["churned"] = (rng.random(n_rows) < prob).astype(int)
    return df


def save_data(df: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)
