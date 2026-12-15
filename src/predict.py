"""Generate final predictions for validation.csv and december-chart-inputs.csv."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_loader import load_december_inputs, load_validation_data, load_validation_template
from src.feature_engineering import engineer_features
from src.utils import DATA_DIR, MODELS_DIR, PROJECT_ROOT


def predict_rates(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    """Predict strictly positive, finite freight rates using a fitted FreightIQ bundle."""
    prep = bundle["preprocessor"]
    model = bundle["model"]
    groups = tuple(bundle["feature_groups"])
    target_mode = bundle["target_mode"]

    processed = prep.transform(df)
    X = engineer_features(processed, groups=groups)
    raw_pred = np.asarray(model.predict(X), dtype=float)
    if target_mode == "rpm":
        distances = pd.to_numeric(processed["distance"], errors="raise").to_numpy(dtype=float)
        preds = raw_pred * distances
    else:
        preds = raw_pred

    preds = np.clip(preds, 1.0, None)
    if not np.isfinite(preds).all() or (preds <= 0).any():
        raise ValueError("Generated predictions contain invalid, NaN, or non-positive values.")
    return np.round(preds, 2)


def generate_all_predictions(
    model_path: Path | None = None,
    val_output_path: Path | None = None,
    dec_output_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load trained FreightIQ model and generate both required prediction files."""
    bundle = joblib.load(model_path or (MODELS_DIR / "freightiq_model.joblib"))

    # 1. Validation predictions (preserve template order & schema)
    val_df = load_validation_data()
    tmpl_df = load_validation_template()
    val_preds = predict_rates(val_df, bundle)

    pred_map = dict(zip(val_df["load_id"].astype(str), val_preds))
    val_out = tmpl_df[["load_id"]].copy()
    val_out["predicted_rate"] = val_out["load_id"].astype(str).map(pred_map).astype(float)

    if val_out["predicted_rate"].isna().any() or (val_out["predicted_rate"] <= 0).any():
        raise ValueError("Validation predictions failed alignment or positivity checks.")

    val_target_path = val_output_path or (PROJECT_ROOT / "validation_predictions.csv")
    val_out.to_csv(val_target_path, index=False)

    # 2. December 2025 chart inputs (populate predicted_rate, keep exact 7 columns)
    dec_df = load_december_inputs()
    dec_preds = predict_rates(dec_df, bundle)
    dec_out = dec_df[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    dec_out["predicted_rate"] = dec_preds

    dec_target_path = dec_output_path or (DATA_DIR / "december-chart-inputs.csv")
    dec_out.to_csv(dec_target_path, index=False)
    return val_out, dec_out


if __name__ == "__main__":
    val_res, dec_res = generate_all_predictions()
    print(f"Saved validation_predictions.csv: {val_res.shape}, min={val_res['predicted_rate'].min():.2f}, max={val_res['predicted_rate'].max():.2f}")
    print(f"Updated data/december-chart-inputs.csv: {dec_res.shape}, min={dec_res['predicted_rate'].min():.2f}, max={dec_res['predicted_rate'].max():.2f}")
