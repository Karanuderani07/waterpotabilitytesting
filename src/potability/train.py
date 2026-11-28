"""Training entry point.

    python -m potability.train --data data/raw/water_potability.csv
    python -m potability.train --synthetic --quick      # smoke test only

Protocol
  1. stratified train/test split; the test set is touched exactly once, at the end
  2. each candidate model is tuned with repeated stratified CV on TRAIN only (ROC-AUC)
  3. the winner is chosen by CV score, never by test score
  4. probabilities are calibrated (sigmoid, internal CV)
  5. the decision threshold is picked on out-of-fold train predictions
  6. final metrics + bootstrap CIs on the untouched test set, compared with a dummy baseline
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
)

from . import __version__
from .config import RAW_FEATURES, SEED
from .data import load_csv, sha256_of, split, validate
from .evaluate import (
    best_threshold,
    bootstrap_ci,
    make_plots,
    point_metrics,
    ranking_metrics,
)
from .modeling import candidates
from .synthetic import make_synthetic


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def run(args) -> dict:
    if args.synthetic:
        df = validate(make_synthetic())
        data_hash = "synthetic"
        print("[warn] synthetic data: metrics are meaningless, this is a pipeline smoke test")
    else:
        df = load_csv(args.data)
        data_hash = sha256_of(args.data)

    X_train, X_test, y_train, y_test = split(df, seed=SEED)
    print(f"[data] train={len(X_train)} test={len(X_test)} prevalence={y_train.mean():.3f}")

    cv = RepeatedStratifiedKFold(
        n_splits=3 if args.quick else 5, n_repeats=1 if args.quick else 3, random_state=SEED
    )
    n_iter = 3 if args.quick else args.n_iter

    results, fitted = {}, {}
    for name, (pipe, space) in candidates().items():
        search = RandomizedSearchCV(
            pipe, space, n_iter=n_iter, scoring="roc_auc", cv=cv,
            random_state=SEED, n_jobs=-1, refit=True,
        )
        search.fit(X_train, y_train)
        results[name] = {
            "cv_roc_auc_mean": float(search.best_score_),
            "cv_roc_auc_std": float(
                search.cv_results_["std_test_score"][search.best_index_]
            ),
            "best_params": {k: (v.item() if hasattr(v, "item") else v)
                            for k, v in search.best_params_.items()},
        }
        fitted[name] = search.best_estimator_
        print(f"[cv] {name:24s} ROC-AUC {results[name]['cv_roc_auc_mean']:.4f} "
              f"+/- {results[name]['cv_roc_auc_std']:.4f}")

    best_name = max(results, key=lambda k: results[k]["cv_roc_auc_mean"])
    print(f"[select] winner by CV (not test): {best_name}")

    calibrated = CalibratedClassifierCV(
        fitted[best_name], method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=SEED)
    )
    # threshold from OOF predictions of the whole calibrated procedure, train only
    oof = cross_val_predict(
        calibrated, X_train, y_train,
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED + 1), method="predict_proba",
    )[:, 1]
    threshold = best_threshold(y_train, oof, beta=args.beta)
    calibrated.fit(X_train, y_train)

    # ---- single, final look at the test set ----
    proba = calibrated.predict_proba(X_test)[:, 1]
    baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)
    base_proba = baseline.predict_proba(X_test)[:, 1]

    test = {
        **ranking_metrics(y_test, proba),
        "at_tuned_threshold": point_metrics(y_test, proba, threshold),
        "at_0.5": point_metrics(y_test, proba, 0.5),
        "roc_auc_ci95": bootstrap_ci(y_test, proba, roc_auc_score, n=200 if args.quick else 1000),
        "pr_auc_ci95": bootstrap_ci(y_test, proba, average_precision_score,
                                    n=200 if args.quick else 1000),
        "baseline_prior": {**ranking_metrics(y_test, base_proba),
                           "accuracy_majority": float(max(y_test.mean(), 1 - y_test.mean()))},
    }

    out, rep = Path(args.out), Path(args.reports)
    out.mkdir(parents=True, exist_ok=True)
    importance = make_plots(calibrated, X_test, y_test, proba, threshold, rep / "figures",
                            quick=args.quick)

    metadata = {
        "package_version": __version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "data_sha256": data_hash,
        "synthetic": bool(args.synthetic),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "seed": SEED,
        "features": RAW_FEATURES,
        "winner": best_name,
        "threshold": threshold,
        "threshold_beta": args.beta,
        "candidates": results,
        "test": test,
        "permutation_importance": importance,
    }
    joblib.dump(calibrated, out / "model.joblib", compress=3)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, default=float))
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "metrics.json").write_text(json.dumps(metadata, indent=2, default=float))
    (rep / "RESULTS.md").write_text(render_results(metadata))
    print(f"[done] model -> {out/'model.joblib'} ; report -> {rep/'RESULTS.md'}")
    return metadata


def render_results(m: dict) -> str:
    t, tt = m["test"], m["test"]["at_tuned_threshold"]
    lo, hi = t["roc_auc_ci95"]
    rows = "\n".join(
        f"| {k} | {v['cv_roc_auc_mean']:.3f} +/- {v['cv_roc_auc_std']:.3f} |"
        for k, v in m["candidates"].items()
    )
    warn = "\n> WARNING: trained on SYNTHETIC data. Do not quote these numbers.\n" if m["synthetic"] else ""
    return f"""# Results (auto-generated {m['trained_at']}, commit {m['git_sha']})
{warn}
**Winner (chosen by CV on train): `{m['winner']}`**

| Candidate | CV ROC-AUC (train) |
|---|---|
{rows}

## Held-out test set (touched once)

| Metric | Model | Prior baseline |
|---|---|---|
| ROC-AUC | {t['roc_auc']:.3f} (95% CI {lo:.3f}-{hi:.3f}) | {t['baseline_prior']['roc_auc']:.3f} |
| PR-AUC | {t['pr_auc']:.3f} | {t['baseline_prior']['pr_auc']:.3f} |
| Brier | {t['brier']:.3f} | {t['baseline_prior']['brier']:.3f} |

At the tuned threshold ({tt['threshold']}): accuracy {tt['accuracy']:.3f}, precision
{tt['precision']:.3f}, recall {tt['recall']:.3f}, F1 {tt['f1']:.3f}.
Majority-class accuracy for reference: {t['baseline_prior']['accuracy_majority']:.3f}.
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default="data/raw/water_potability.csv")
    ap.add_argument("--synthetic", action="store_true", help="use generated data (smoke test)")
    ap.add_argument("--quick", action="store_true", help="tiny search, for CI")
    ap.add_argument("--n-iter", type=int, default=30)
    ap.add_argument("--beta", type=float, default=1.0, help="F-beta used to pick the threshold")
    ap.add_argument("--out", default="models")
    ap.add_argument("--reports", default="reports")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
