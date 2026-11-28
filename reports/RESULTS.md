# Results (auto-generated 2026-11-28T23:14:31+00:00, commit None)

**Winner (chosen by CV on train): `random_forest`**

| Candidate | CV ROC-AUC (train) |
|---|---|
| logreg | 0.544 +/- 0.018 |
| random_forest | 0.673 +/- 0.021 |
| hist_gradient_boosting | 0.657 +/- 0.020 |

## Held-out test set (touched once)

| Metric | Model | Prior baseline |
|---|---|---|
| ROC-AUC | 0.681 (95% CI 0.641-0.721) | 0.500 |
| PR-AUC | 0.603 | 0.390 |
| Brier | 0.212 | 0.238 |

At the tuned threshold (0.3014): accuracy 0.558, precision
0.463, recall 0.820, F1 0.592.
Majority-class accuracy for reference: 0.610.
