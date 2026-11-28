"""Stateless, row-wise feature engineering.

Because nothing here is learned from data, it cannot leak information across the
train/test boundary. NaNs propagate on purpose; imputation happens later in the
pipeline and is fit on training folds only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import GUIDELINES, RAW_FEATURES

ENGINEERED = [
    "ph_deviation",
    "log_solids",
    "solids_per_conductivity",
    "hardness_per_solids",
    "chloramine_thm_interaction",
    "toc_turbidity_ratio",
    "n_guideline_violations",
]


def _violation(series: pd.Series, lo: float | None, hi: float | None) -> pd.Series:
    out = pd.Series(0.0, index=series.index)
    if lo is not None:
        out = out + (series < lo).astype(float)
    if hi is not None:
        out = out + (series > hi).astype(float)
    return out.where(series.notna(), np.nan)


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.where(b > 0)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Appends domain features to the nine raw measurements."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.array(RAW_FEATURES)
        return self

    def transform(self, X):
        df = pd.DataFrame(X, columns=RAW_FEATURES).astype(float).copy()
        df["ph_deviation"] = (df["ph"] - 7.0).abs()
        df["log_solids"] = np.log1p(df["Solids"].clip(lower=0))
        # TDS is roughly proportional to conductivity in real water; deviation hints at odd chemistry
        df["solids_per_conductivity"] = _safe_div(df["Solids"], df["Conductivity"])
        df["hardness_per_solids"] = _safe_div(df["Hardness"], df["Solids"])
        df["chloramine_thm_interaction"] = df["Chloramines"] * df["Trihalomethanes"]
        df["toc_turbidity_ratio"] = _safe_div(df["Organic_carbon"], df["Turbidity"] + 1.0)
        flags = pd.concat(
            [_violation(df[c], lo, hi) for c, (lo, hi, _) in GUIDELINES.items()], axis=1
        )
        df["n_guideline_violations"] = flags.sum(axis=1, skipna=True)
        return df

    def get_feature_names_out(self, input_features=None):
        return np.array([*RAW_FEATURES, *ENGINEERED])


def guideline_report(row: dict) -> list[str]:
    """Human-readable guideline exceedances for one sample (rule-based, no ML)."""
    msgs = []
    for col, (lo, hi, desc) in GUIDELINES.items():
        v = row.get(col)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            msgs.append(desc)
    return msgs
