"""Tests for route-aware feature engineering."""

from __future__ import annotations

import numpy as np

from src.data_loader import load_december_inputs, load_train_data, load_validation_data
from src.feature_engineering import engineer_features, get_feature_columns
from src.preprocessing import FreightPreprocessor


def test_feature_generation_consistent_across_all_datasets():
    train = load_train_data().head(1500)
    val = load_validation_data().head(300)
    dec = load_december_inputs()

    prep = FreightPreprocessor(negative_weight_strategy="abs")
    tr_proc = prep.fit_transform(train)
    va_proc = prep.transform(val)
    dec_proc = prep.transform(dec)

    X_tr = engineer_features(tr_proc)
    X_va = engineer_features(va_proc)
    X_dec = engineer_features(dec_proc)

    expected_cols = get_feature_columns()
    assert list(X_tr.columns) == expected_cols
    assert list(X_va.columns) == expected_cols
    assert list(X_dec.columns) == expected_cols

    for frame in (X_tr, X_va, X_dec):
        assert np.isfinite(frame.to_numpy()).all()

    assert (X_tr["road_to_geo_ratio"] > 0).all()
    assert X_dec["day_of_week"].isin(range(7)).all()

    # Extended feature groups also remain finite and consistent
    all_groups = ("geographical", "transportation", "market", "temporal", "calendar_extended")
    X_dec_all = engineer_features(dec_proc, groups=all_groups)
    assert (X_dec_all["month"] == 12).all()
    assert X_dec_all["day_of_month"].nunique() == 31
