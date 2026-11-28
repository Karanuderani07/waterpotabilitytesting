import numpy as np
import pandas as pd

from potability.config import RAW_FEATURES
from potability.features import ENGINEERED, FeatureEngineer, guideline_report


def test_adds_all_engineered_columns(df):
    out = FeatureEngineer().fit_transform(df[RAW_FEATURES])
    assert list(out.columns) == [*RAW_FEATURES, *ENGINEERED]
    assert len(out) == len(df)


def test_is_row_wise_and_stateless(df):
    X = df[RAW_FEATURES]
    fe = FeatureEngineer().fit(X)
    full = fe.transform(X)
    part = fe.transform(X.iloc[:10])
    pd.testing.assert_frame_equal(full.iloc[:10].reset_index(drop=True), part.reset_index(drop=True))


def test_nan_propagates_and_no_infinities():
    X = pd.DataFrame([[np.nan, 100, 0, 7, 300, 0, 10, 60, 0]], columns=RAW_FEATURES)
    out = FeatureEngineer().transform(X)
    assert np.isnan(out.loc[0, "ph_deviation"])
    assert not np.isinf(out.select_dtypes("number").to_numpy()).any()


def test_guideline_report():
    flags = guideline_report({"ph": 5.0, "Turbidity": 1.0, "Chloramines": 9.0})
    assert any("pH" in f for f in flags)
    assert any("Chloramines" in f for f in flags)
    assert not any("Turbidity" in f for f in flags)
