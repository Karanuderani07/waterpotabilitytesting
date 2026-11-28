# Data

Dataset: Kaggle "Water Potability" (3,276 samples, 9 water-quality measurements, binary `Potability`).

The CSV (about 0.5 MB) is committed in `data/raw/`. To re-download it: `make data` (needs Kaggle credentials).

Training records its SHA-256 in `models/metadata.json`, so every
model can be traced to the exact file it was trained on.

Known caveats: ~15% of `ph`, ~24% of `Sulfate`, ~5% of `Trihalomethanes` are missing;
several features sit on scales that do not match real-world drinking water (e.g. `Solids`
averages ~22,000 ppm), so the labels should not be treated as real lab verdicts.
