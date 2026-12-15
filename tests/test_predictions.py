"""Tests for trained FreightIQ model predictions and submission file contracts."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_loader import load_december_inputs, load_validation_data, load_validation_template
from src.predict import predict_rates
from src.utils import DATA_DIR, MODELS_DIR, PROJECT_ROOT


def test_model_bundle_exists_and_predicts_positive_finite():
    model_path = MODELS_DIR / "freightiq_model.joblib"
    assert model_path.is_file(), "Expected trained model bundle at models/freightiq_model.joblib"
    bundle = joblib.load(model_path)

    val_sample = load_validation_data().head(50)
    preds = predict_rates(val_sample, bundle)
    assert len(preds) == 50
    assert np.isfinite(preds).all()
    assert (preds > 0).all()


def test_validation_predictions_file_contract():
    pred_path = PROJECT_ROOT / "validation_predictions.csv"
    assert pred_path.is_file(), "Expected validation_predictions.csv in project root"

    preds = pd.read_csv(pred_path)
    tmpl = load_validation_template()

    assert list(preds.columns) == ["load_id", "predicted_rate"]
    assert len(preds) == 12_000
    assert not preds["load_id"].isna().any()
    assert not preds["load_id"].duplicated().any()
    assert (preds["load_id"] == tmpl["load_id"]).all()

    rates = pd.to_numeric(preds["predicted_rate"], errors="coerce")
    assert not rates.isna().any()
    assert np.isfinite(rates).all()
    assert (rates > 0).all()


def test_december_predictions_file_contract():
    dec_path = DATA_DIR / "december-chart-inputs.csv"
    assert dec_path.is_file()

    dec = load_december_inputs(dec_path)
    expected_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    assert list(dec.columns) == expected_cols
    assert len(dec) == 31

    dates = pd.to_datetime(dec["date"], errors="coerce")
    assert not dates.isna().any()
    assert not dates.duplicated().any()
    expected_dates = set(pd.date_range("2025-12-01", "2025-12-31", freq="D"))
    assert set(dates) == expected_dates

    rates = pd.to_numeric(dec["predicted_rate"], errors="coerce")
    assert not rates.isna().any()
    assert np.isfinite(rates).all()
    assert (rates > 0).all()
