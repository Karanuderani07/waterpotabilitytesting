"""Pipelines and hyper-parameter search spaces. Everything learned lives inside the Pipeline."""

from __future__ import annotations

from scipy.stats import loguniform
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED
from .features import FeatureEngineer


def _base(clf, scale: bool) -> Pipeline:
    steps = [
        ("features", FeatureEngineer()),
        # median imputation fit on training folds only; indicators keep "was missing" signal
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)


def candidates() -> dict[str, tuple[Pipeline, dict]]:
    return {
        "logreg": (
            _base(LogisticRegression(max_iter=2000, random_state=SEED), scale=True),
            {"clf__C": loguniform(1e-3, 1e2), "clf__class_weight": [None, "balanced"]},
        ),
        "random_forest": (
            _base(RandomForestClassifier(random_state=SEED, n_jobs=-1), scale=False),
            {
                "clf__n_estimators": [200, 400],
                "clf__max_depth": [4, 6, 8, 12, None],
                "clf__min_samples_leaf": [1, 3, 5, 10],
                "clf__max_features": ["sqrt", 0.5],
                "clf__class_weight": [None, "balanced_subsample"],
            },
        ),
        "hist_gradient_boosting": (
            _base(HistGradientBoostingClassifier(random_state=SEED), scale=False),
            {
                "clf__learning_rate": loguniform(0.01, 0.2),
                "clf__max_depth": [2, 3, 4, None],
                "clf__max_leaf_nodes": [8, 15, 31],
                "clf__min_samples_leaf": [20, 40, 80],
                "clf__l2_regularization": loguniform(1e-3, 10),
                "clf__max_iter": [100, 200, 300],
            },
        ),
    }
