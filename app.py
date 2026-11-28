"""Streamlit front-end for the potability model.   streamlit run app.py"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))  # lets Streamlit Cloud run without installing the package

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from potability import predict  # noqa: E402
from potability.config import PLAUSIBLE_RANGES, RAW_FEATURES  # noqa: E402

st.set_page_config(page_title="Water Potability", page_icon="💧", layout="wide")

MODEL_DIR = str(ROOT / "models")
FIG = ROOT / "reports" / "figures"

UNITS = {
    "ph": "", "Hardness": "mg/L", "Solids": "ppm", "Chloramines": "ppm", "Sulfate": "mg/L",
    "Conductivity": "uS/cm", "Organic_carbon": "ppm", "Trihalomethanes": "ug/L", "Turbidity": "NTU",
}
DEFAULTS = {
    "ph": 7.0, "Hardness": 196.0, "Solids": 21000.0, "Chloramines": 7.1, "Sulfate": 333.0,
    "Conductivity": 420.0, "Organic_carbon": 14.0, "Trihalomethanes": 66.0, "Turbidity": 4.0,
}


@st.cache_resource
def get_model():
    return predict.load(MODEL_DIR)


try:
    _, meta = get_model()
except FileNotFoundError:
    st.error("Model not found. Run `python -m potability.train` first.")
    st.stop()

st.title("💧 Water Potability Classifier")
st.caption("Educational model trained on a public Kaggle dataset. Not a substitute for lab testing.")

tab_pred, tab_perf, tab_about = st.tabs(["Predict", "Model performance", "About"])

with tab_pred:
    st.write("Tick **Provide** for each measurement you have; missing ones are imputed by the pipeline.")
    cols = st.columns(3)
    sample: dict[str, float | None] = {}
    for i, feat in enumerate(RAW_FEATURES):
        lo, hi = PLAUSIBLE_RANGES[feat]
        with cols[i % 3]:
            use = st.checkbox(f"Provide {feat}", value=True, key=f"use_{feat}")
            val = st.number_input(
                f"{feat} {('(' + UNITS[feat] + ')') if UNITS[feat] else ''}",
                min_value=lo, max_value=hi, value=DEFAULTS[feat], key=f"val_{feat}", disabled=not use,
            )
            sample[feat] = float(val) if use else None

    if st.button("Predict", type="primary"):
        res = predict.predict_one(sample, MODEL_DIR)
        c1, c2, c3 = st.columns(3)
        c1.metric("P(potable)", f"{res['potable_probability']:.1%}")
        c2.metric("Decision threshold", f"{res['threshold']:.2f}")
        c3.metric("Verdict", "Potable" if res["potable"] else "Not potable")
        if res["guideline_flags"]:
            flags = "\n".join(f"- {m}" for m in res["guideline_flags"])
            st.warning("WHO/EPA reference exceedances:\n\n" + flags)
        else:
            st.info("No WHO/EPA reference exceedances among the provided values.")
        st.caption(
            "The model score and the guideline flags are independent. The model learned from noisy "
            "labels (see Model performance), so treat the score as a rough signal only."
        )

with tab_perf:
    t = meta["test"]
    lo, hi = t["roc_auc_ci95"]
    a, b, c, d = st.columns(4)
    a.metric("ROC-AUC (test)", f"{t['roc_auc']:.3f}", help=f"95% CI {lo:.3f}-{hi:.3f}")
    b.metric("PR-AUC", f"{t['pr_auc']:.3f}", help="Baseline = class prevalence")
    c.metric("Brier", f"{t['brier']:.3f}")
    d.metric("F1 @ tuned threshold", f"{t['at_tuned_threshold']['f1']:.3f}")
    st.write(f"Winner (selected by CV on the training split): **{meta['winner']}**.  "
             f"ROC-AUC 95% CI: {lo:.3f}-{hi:.3f}.")
    cv = pd.DataFrame(meta["candidates"]).T[["cv_roc_auc_mean", "cv_roc_auc_std"]]
    st.dataframe(cv.rename(columns={"cv_roc_auc_mean": "CV ROC-AUC", "cv_roc_auc_std": "std"}))
    for row in (("roc.png", "pr.png"), ("calibration.png", "confusion.png")):
        cs = st.columns(2)
        for col, name in zip(cs, row, strict=True):
            if (FIG / name).exists():
                col.image(str(FIG / name))
    if (FIG / "permutation_importance.png").exists():
        st.image(str(FIG / "permutation_importance.png"))

with tab_about:
    st.markdown((ROOT / "docs" / "MODEL_CARD.md").read_text())
    st.json({k: meta[k] for k in ("trained_at", "git_sha", "sklearn", "data_sha256", "seed")})
