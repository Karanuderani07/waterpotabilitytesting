"""Loading, validation and splitting."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import RAW_FEATURES, SEED, TARGET


def sha256_of(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Fail loudly on schema problems; drop exact duplicate rows."""
    missing_cols = [c for c in [*RAW_FEATURES, TARGET] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing columns: {missing_cols}")
    df = df[[*RAW_FEATURES, TARGET]].copy()
    if not set(df[TARGET].dropna().unique()) <= {0, 1}:
        raise ValueError(f"{TARGET} must be binary 0/1")
    if df[TARGET].isna().any():
        raise ValueError(f"{TARGET} contains missing values")
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    if len(df) != before:
        print(f"[data] dropped {before - len(df)} duplicate rows")
    df[TARGET] = df[TARGET].astype(int)
    return df


def load_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `make data` (needs Kaggle credentials) or place the "
            "CSV there manually - see data/README.md."
        )
    return validate(pd.read_csv(path))


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    """Stratified split. All fitting (imputer, scaler, search) happens AFTER this, on train only."""
    X, y = df[RAW_FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
