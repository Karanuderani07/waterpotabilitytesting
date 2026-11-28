import json

import joblib
import numpy as np

from potability.config import RAW_FEATURES


def test_artifacts_and_metadata(trained_dir):
    assert (trained_dir / "model.joblib").exists()
    meta = json.loads((trained_dir / "metadata.json").read_text())
    assert meta["synthetic"] is True
    assert 0.0 < meta["threshold"] < 1.0
    assert meta["features"] == RAW_FEATURES
    assert set(meta["candidates"]) == {"logreg", "random_forest", "hist_gradient_boosting"}


def test_model_handles_missing_values(trained_dir, df):
    model = joblib.load(trained_dir / "model.joblib")
    X = df[RAW_FEATURES].head(50).copy()
    X.iloc[:, 0] = np.nan
    p = model.predict_proba(X)[:, 1]
    assert p.shape == (50,) and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()


def test_beats_or_matches_prior_baseline(trained_dir):
    meta = json.loads((trained_dir / "metadata.json").read_text())
    assert meta["test"]["roc_auc"] > 0.5
