"""Inference helpers shared by the CLI and the API."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .config import RAW_FEATURES
from .features import guideline_report

DEFAULT_MODEL_DIR = "models"


@lru_cache(maxsize=1)
def load(model_dir: str | None = None):
    d = Path(model_dir or os.environ.get("POTABILITY_MODEL_DIR", DEFAULT_MODEL_DIR))
    model = joblib.load(d / "model.joblib")
    meta = json.loads((d / "metadata.json").read_text())
    return model, meta


def predict_one(sample: dict, model_dir: str | None = None) -> dict:
    model, meta = load(model_dir)
    X = pd.DataFrame([{c: sample.get(c) for c in RAW_FEATURES}], columns=RAW_FEATURES).astype(float)
    p = float(model.predict_proba(X)[0, 1])
    return {
        "potable_probability": round(p, 4),
        "potable": bool(p >= meta["threshold"]),
        "threshold": meta["threshold"],
        "guideline_flags": guideline_report(sample),
        "model": meta["winner"],
        "model_version": meta["package_version"],
        "trained_on_synthetic_data": meta["synthetic"],
    }
