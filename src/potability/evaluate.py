"""Metrics, bootstrap intervals, threshold selection and plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import CalibrationDisplay  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_threshold(y_true, proba, beta: float = 1.0) -> float:
    """Threshold maximising F-beta on (out-of-fold) predictions."""
    p, r, t = precision_recall_curve(y_true, proba)
    p, r = p[:-1], r[:-1]
    fb = (1 + beta**2) * p * r / np.clip(beta**2 * p + r, 1e-12, None)
    return float(t[int(np.argmax(fb))])


def point_metrics(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
    }


def ranking_metrics(y_true, proba) -> dict:
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
    }


def bootstrap_ci(y_true, proba, fn, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(fn(y_true[idx], proba[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def make_plots(model, X_test, y_test, proba, threshold, out_dir: Path, quick: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = (proba >= threshold).astype(int)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_title("ROC (held-out test)")
    fig.tight_layout()
    fig.savefig(out_dir / "roc.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y_test, proba, ax=ax)
    ax.axhline(float(np.mean(y_test)), ls="--", color="grey", label="prevalence")
    ax.legend()
    ax.set_title("Precision-Recall (held-out test)")
    fig.tight_layout()
    fig.savefig(out_dir / "pr.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    CalibrationDisplay.from_predictions(y_test, proba, n_bins=8, strategy="quantile", ax=ax)
    ax.set_title("Calibration (held-out test)")
    fig.tight_layout()
    fig.savefig(out_dir / "calibration.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix @ threshold {threshold:.2f}")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion.png", dpi=150)
    plt.close(fig)

    imp = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=3 if quick else 20,
        random_state=0, n_jobs=1,
    )
    order = np.argsort(imp.importances_mean)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(np.array(X_test.columns)[order], imp.importances_mean[order],
            xerr=imp.importances_std[order])
    ax.set_xlabel("Drop in ROC-AUC when shuffled")
    ax.set_title("Permutation importance (raw inputs, test)")
    fig.tight_layout()
    fig.savefig(out_dir / "permutation_importance.png", dpi=150)
    plt.close(fig)
    return dict(zip(X_test.columns, imp.importances_mean.round(5).tolist(), strict=True))
