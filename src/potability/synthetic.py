"""Synthetic data with the same schema as the Kaggle dataset.

Used ONLY for tests / smoke runs so CI needs no download. Never report metrics from it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RAW_FEATURES, SEED, TARGET


def make_synthetic(n: int = 1200, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "ph": rng.normal(7.0, 1.5, n).clip(0, 14),
            "Hardness": rng.normal(196, 33, n).clip(50, 330),
            "Solids": rng.normal(22000, 8800, n).clip(300, 60000),
            "Chloramines": rng.normal(7.1, 1.6, n).clip(0.5, 13),
            "Sulfate": rng.normal(333, 40, n).clip(130, 480),
            "Conductivity": rng.normal(426, 80, n).clip(180, 750),
            "Organic_carbon": rng.normal(14.3, 3.3, n).clip(2, 28),
            "Trihalomethanes": rng.normal(66, 16, n).clip(0, 124),
            "Turbidity": rng.normal(4.0, 0.8, n).clip(1.5, 6.7),
        }
    )[RAW_FEATURES]
    logit = -0.4 * np.abs(df["ph"] - 7) - 0.5 * (df["Turbidity"] - 4) + 0.02 * (df["Hardness"] - 196) / 33
    p = 1 / (1 + np.exp(-(logit - logit.mean())))
    df[TARGET] = (rng.random(n) < p).astype(int)
    for col, frac in [("ph", 0.15), ("Sulfate", 0.24), ("Trihalomethanes", 0.05)]:
        df.loc[rng.random(n) < frac, col] = np.nan
    return df
