# Water Potability Classifier (v2)

![CI](https://github.com/<YOUR_USER>/<YOUR_REPO>/actions/workflows/ci.yml/badge.svg)

A reproducible, leak-free, calibrated classifier for the Kaggle Water Potability dataset, served
through a validated FastAPI endpoint. This is a rebuild of my second-year project with the practices
I would use on a production ML team.

> Educational model. Not a substitute for laboratory testing.

## What changed from v1

| v1 (2nd year) | v2 |
|---|---|
| Notebook outputs, separate `scaler.pkl` / `feature_names.pkl` | One `Pipeline` (features, imputer, scaler, model) saved as a single artifact |
| Preprocessing could see test data | Everything learned is fit inside CV folds on train only |
| Best model picked by test metrics | Picked by CV ROC-AUC on train; test set touched once |
| Accuracy / F1 at 0.5 | ROC-AUC, PR-AUC, Brier, bootstrap CIs, prior baseline, tuned threshold |
| Uncalibrated scores | Sigmoid calibration + calibration plot |
| No tests, no CI | pytest suite, ruff, GitHub Actions on Python 3.10 and 3.12 |
| Run by hand | `make train`, CLI, Docker, `/predict` API with range validation |
| 7 MB pickle committed | Models and data not versioned; metadata records git SHA and data hash |

v1 results are kept in `reports/legacy_v1/` for comparison (best: Random Forest, ROC-AUC 0.644,
recall 0.29). Those numbers point to weak signal in this dataset, so v2 focuses on honest
evaluation rather than chasing a higher score.

## Quickstart

```bash
pip install -e ".[dev]"
make train           # writes models/ and reports/RESULTS.md + reports/figures/
make serve           # http://127.0.0.1:8000/docs
```

The dataset (`data/raw/water_potability.csv`) is included. To run the web app:

```bash
streamlit run app.py
```

To check the pipeline without real data, `make smoke` trains on synthetic data to verify the pipeline (metrics meaningless).

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"ph": 7.1, "Hardness": 190, "Turbidity": 3.8}'
```

Missing measurements are allowed (imputed); out-of-range values return HTTP 422.

## Layout

```
src/potability/   config, data, features, modeling, evaluate, train, predict, api
tests/            feature, pipeline and API tests (synthetic data, no download)
reports/          generated results + figures; legacy_v1/ holds the original outputs
docs/MODEL_CARD.md
```

## Method in one paragraph

Stateless domain features (pH deviation, TDS/conductivity ratio, WHO/EPA exceedance count, etc.)
-> median imputation with missing indicators -> classifier. Logistic regression, random forest and
histogram gradient boosting are tuned with randomized search over repeated stratified CV; the
CV winner is calibrated and its F1-optimal threshold is chosen on out-of-fold training predictions.
See `docs/MODEL_CARD.md` for limitations.

## Results (real data, 656-row held-out test set)

| Metric | Model | Prior-only baseline |
|---|---|---|
| ROC-AUC | 0.681 (95% CI 0.641-0.721) | 0.500 |
| PR-AUC | 0.603 | 0.390 (prevalence) |
| Brier | 0.212 | 0.238 |

Winner by CV: random forest (CV ROC-AUC 0.673), ahead of histogram gradient boosting (0.657)
and logistic regression (0.544). Full output: `reports/RESULTS.md`, figures in `reports/figures/`.

Honest reading:
- The model ranks better than chance and its probabilities beat the prior on Brier score, but the
  signal is modest. v1 scored ROC-AUC 0.644; the v2 interval (0.641-0.721) overlaps it, so I do
  not claim a real improvement in predictive power. The improvement is in trustworthiness of the numbers.
- The threshold (0.30) was tuned for F1, which favours recall (0.82) at the cost of precision (0.46).
  Its accuracy (0.558) is below the 0.61 majority-class rate; at threshold 0.5 accuracy is 0.665
  but recall drops to 0.30. Choose the threshold according to the cost of each error.
- Logistic regression is near chance, so the relationship is non-linear or mostly noise.
