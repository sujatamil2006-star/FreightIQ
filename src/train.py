"""Chronological validation, model comparison, selection, and final training for FreightIQ."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.data_loader import load_train_data
from src.evaluate import compute_slice_metrics, generate_evaluation_figures
from src.feature_engineering import VALIDATED_FEATURE_GROUPS, engineer_features, get_feature_columns
from src.preprocessing import FreightPreprocessor
from src.utils import MODELS_DIR, RANDOM_SEED, REPORTS_DIR, compute_regression_metrics, ensure_directories, save_json


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a candidate regression model."""

    name: str
    target_mode: str  # "rate" or "rpm"
    builder: Callable[[], object]


def get_candidate_models() -> list[ModelSpec]:
    """Return ordered list of candidate models evaluated during chronological CV."""
    return [
        ModelSpec(
            name="Ridge_Baseline",
            target_mode="rate",
            builder=lambda: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=10.0, random_state=RANDOM_SEED)),
                ]
            ),
        ),
        ModelSpec(
            name="RandomForest_RPM",
            target_mode="rpm",
            builder=lambda: RandomForestRegressor(
                n_estimators=150,
                max_depth=18,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
        ),
        ModelSpec(
            name="ExtraTrees_RPM",
            target_mode="rpm",
            builder=lambda: ExtraTreesRegressor(
                n_estimators=150,
                max_depth=20,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
        ),
        ModelSpec(
            name="HistGBM_L1_RPM",
            target_mode="rpm",
            builder=lambda: HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=500,
                max_leaf_nodes=63,
                learning_rate=0.05,
                min_samples_leaf=20,
                random_state=RANDOM_SEED,
            ),
        ),
        ModelSpec(
            name="XGBoost_L1_Rate",
            target_mode="rate",
            builder=lambda: XGBRegressor(
                objective="reg:absoluteerror",
                n_estimators=500,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
        ),
        ModelSpec(
            name="XGBoost_L1_RPM",
            target_mode="rpm",
            builder=lambda: XGBRegressor(
                objective="reg:absoluteerror",
                n_estimators=600,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
        ),
        ModelSpec(
            name="XGBoost_L1_RPM_Tuned",
            target_mode="rpm",
            builder=lambda: XGBRegressor(
                objective="reg:absoluteerror",
                n_estimators=800,
                max_depth=7,
                learning_rate=0.04,
                subsample=0.85,
                colsample_bytree=0.8,
                min_child_weight=8,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
        ),
    ]


def _predict_rate(model: object, X: pd.DataFrame, distances: np.ndarray, target_mode: str) -> np.ndarray:
    raw = np.asarray(model.predict(X), dtype=float)
    rate_pred = raw * distances if target_mode == "rpm" else raw
    return np.clip(rate_pred, 1.0, None)


def run_feature_ablation(train_df: pd.DataFrame) -> list[dict]:
    """Document feature-group usefulness on the 3 expanding-window chronological folds."""
    months = pd.to_datetime(train_df["date"]).dt.month
    folds = [
        ("Fold_1_Aug", months <= 7, months == 8),
        ("Fold_2_Sep", months <= 8, months == 9),
        ("Fold_3_Oct", months <= 9, months == 10),
    ]
    configs = [
        ("Transportation_Only", ("transportation",)),
        ("Trans+Geographical", ("transportation", "geographical")),
        ("Trans+Geo+Temporal_DoW", ("transportation", "geographical", "temporal")),
        ("Trans+Geo+Temporal+Market", ("transportation", "geographical", "temporal", "market")),
        ("All_Features_With_Calendar", ("transportation", "geographical", "temporal", "market", "calendar_extended")),
    ]

    results = []
    for label, groups in configs:
        fold_maes = []
        for _, m_tr, m_va in folds:
            prep = FreightPreprocessor(negative_weight_strategy="abs")
            X_tr = engineer_features(prep.fit_transform(train_df[m_tr]), groups=groups)
            X_va = engineer_features(prep.transform(train_df[m_va]), groups=groups)
            y_tr = train_df.loc[m_tr, "posted_rate"].to_numpy()
            d_tr = train_df.loc[m_tr, "distance"].to_numpy()
            d_va = train_df.loc[m_va, "distance"].to_numpy()

            model = XGBRegressor(
                objective="reg:absoluteerror",
                n_estimators=500,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )
            model.fit(X_tr, y_tr / d_tr)
            preds = _predict_rate(model, X_va, d_va, "rpm")
            fold_maes.append(compute_regression_metrics(train_df.loc[m_va, "posted_rate"], preds)["mae"])

        results.append(
            {
                "feature_set": label,
                "groups": "+".join(groups),
                "n_features": len(get_feature_columns(groups)),
                "fold1_aug_mae": float(fold_maes[0]),
                "fold2_sep_mae": float(fold_maes[1]),
                "fold3_oct_mae": float(fold_maes[2]),
                "mean_mae": float(np.mean(fold_maes)),
            }
        )
    return results


def train_and_evaluate(run_ablation: bool = True) -> dict:
    """Execute expanding-window chronological CV, random-split diagnostic, and full retraining."""
    ensure_directories()
    train_df = load_train_data()
    months = pd.to_datetime(train_df["date"]).dt.month

    folds = [
        ("Fold_1_Aug", months <= 7, months == 8),
        ("Fold_2_Sep", months <= 8, months == 9),
        ("Fold_3_Oct", months <= 9, months == 10),
    ]

    # Precompute leakage-free fold feature matrices once so every candidate model sees identical splits
    fold_data = []
    for fold_name, m_tr, m_va in folds:
        tr_slice = train_df[m_tr].reset_index(drop=True)
        va_slice = train_df[m_va].reset_index(drop=True)
        prep = FreightPreprocessor(negative_weight_strategy="abs")
        X_tr = engineer_features(prep.fit_transform(tr_slice), groups=VALIDATED_FEATURE_GROUPS)
        X_va = engineer_features(prep.transform(va_slice), groups=VALIDATED_FEATURE_GROUPS)
        fold_data.append(
            {
                "name": fold_name,
                "tr_df": tr_slice,
                "va_df": va_slice,
                "X_tr": X_tr,
                "X_va": X_va,
                "y_tr": tr_slice["posted_rate"].to_numpy(dtype=float),
                "y_va": va_slice["posted_rate"].to_numpy(dtype=float),
                "d_tr": tr_slice["distance"].to_numpy(dtype=float),
                "d_va": va_slice["distance"].to_numpy(dtype=float),
            }
        )

    candidates = get_candidate_models()
    comparison_rows = []
    detailed_folds: dict[str, list[dict]] = {}
    oof_predictions_by_model: dict[str, np.ndarray] = {}

    holdout_df_concat = pd.concat([fd["va_df"] for fd in fold_data], ignore_index=True)
    y_holdout_concat = np.concatenate([fd["y_va"] for fd in fold_data])

    for spec in candidates:
        fold_metrics_list = []
        fold_preds = []
        for fd in fold_data:
            model = spec.builder()
            y_fit = fd["y_tr"] / fd["d_tr"] if spec.target_mode == "rpm" else fd["y_tr"]
            model.fit(fd["X_tr"], y_fit)
            preds = _predict_rate(model, fd["X_va"], fd["d_va"], spec.target_mode)
            metrics = compute_regression_metrics(fd["y_va"], preds)
            metrics["fold"] = fd["name"]
            metrics["n_train"] = int(len(fd["tr_df"]))
            metrics["n_val"] = int(len(fd["va_df"]))
            fold_metrics_list.append(metrics)
            fold_preds.append(preds)

        detailed_folds[spec.name] = fold_metrics_list
        concat_preds = np.concatenate(fold_preds)
        oof_predictions_by_model[spec.name] = concat_preds
        pooled_metrics = compute_regression_metrics(y_holdout_concat, concat_preds)

        maes = [m["mae"] for m in fold_metrics_list]
        rmses = [m["rmse"] for m in fold_metrics_list]
        r2s = [m["r2"] for m in fold_metrics_list]
        comparison_rows.append(
            {
                "model": spec.name,
                "target_mode": spec.target_mode,
                "fold1_aug_mae": fold_metrics_list[0]["mae"],
                "fold2_sep_mae": fold_metrics_list[1]["mae"],
                "fold3_oct_mae": fold_metrics_list[2]["mae"],
                "mean_mae": float(np.mean(maes)),
                "std_mae": float(np.std(maes)),
                "pooled_mae": pooled_metrics["mae"],
                "mean_rmse": float(np.mean(rmses)),
                "mean_r2": float(np.mean(r2s)),
                "pooled_median_ae": pooled_metrics["median_ae"],
                "pooled_p90_ae": pooled_metrics["p90_ae"],
            }
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values("mean_mae", ascending=True).reset_index(drop=True)
    comparison_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    best_row = comparison_df.iloc[0]
    best_model_name = str(best_row["model"])
    best_spec = next(s for s in candidates if s.name == best_model_name)

    # Secondary diagnostic: 80/20 random split on the selected model (documented as secondary only)
    tr_rand, va_rand = train_test_split(train_df, test_size=0.2, random_state=RANDOM_SEED)
    prep_rand = FreightPreprocessor(negative_weight_strategy="abs")
    X_tr_rand = engineer_features(prep_rand.fit_transform(tr_rand.reset_index(drop=True)), groups=VALIDATED_FEATURE_GROUPS)
    X_va_rand = engineer_features(prep_rand.transform(va_rand.reset_index(drop=True)), groups=VALIDATED_FEATURE_GROUPS)
    rand_model = best_spec.builder()
    y_tr_rand = tr_rand["posted_rate"].to_numpy(dtype=float)
    d_tr_rand = tr_rand["distance"].to_numpy(dtype=float)
    rand_model.fit(X_tr_rand, y_tr_rand / d_tr_rand if best_spec.target_mode == "rpm" else y_tr_rand)
    rand_preds = _predict_rate(rand_model, X_va_rand, va_rand["distance"].to_numpy(dtype=float), best_spec.target_mode)
    random_split_metrics = compute_regression_metrics(va_rand["posted_rate"].to_numpy(dtype=float), rand_preds)

    # Slice diagnostics on pooled chronological holdout predictions of best model
    best_holdout_preds = oof_predictions_by_model[best_model_name]
    slice_metrics = compute_slice_metrics(holdout_df_concat, y_holdout_concat, best_holdout_preds)

    # Optional feature ablation summary
    ablation_results = run_feature_ablation(train_df) if run_ablation else []
    if ablation_results:
        pd.DataFrame(ablation_results).to_csv(REPORTS_DIR / "feature_ablation.csv", index=False)

    # Final retraining on all 48,000 labeled records
    final_prep = FreightPreprocessor(negative_weight_strategy="abs")
    X_full = engineer_features(final_prep.fit_transform(train_df), groups=VALIDATED_FEATURE_GROUPS)
    y_full = train_df["posted_rate"].to_numpy(dtype=float)
    d_full = train_df["distance"].to_numpy(dtype=float)
    final_model = best_spec.builder()
    final_model.fit(X_full, y_full / d_full if best_spec.target_mode == "rpm" else y_full)

    # Generate evaluation and explainability figures
    top_features = generate_evaluation_figures(
        comparison_df=comparison_df,
        holdout_df=holdout_df_concat,
        y_true=y_holdout_concat,
        y_pred=best_holdout_preds,
        best_model=final_model,
        X_explain=X_full,
        slice_metrics=slice_metrics,
    )

    artifact_bundle = {
        "model_name": best_model_name,
        "target_mode": best_spec.target_mode,
        "feature_groups": list(VALIDATED_FEATURE_GROUPS),
        "feature_columns": list(X_full.columns),
        "preprocessor": final_prep,
        "model": final_model,
    }
    joblib.dump(artifact_bundle, MODELS_DIR / "freightiq_model.joblib")

    metrics_payload = {
        "selected_model": best_model_name,
        "target_mode": best_spec.target_mode,
        "selection_metric": "mean_chronological_mae",
        "feature_groups": list(VALIDATED_FEATURE_GROUPS),
        "n_features": int(X_full.shape[1]),
        "catboost_status": "unavailable_offline_fallback_to_xgboost_and_hgbr",
        "model_comparison": comparison_rows,
        "fold_details": detailed_folds,
        "secondary_random_split_diagnostic": random_split_metrics,
        "slice_metrics": slice_metrics,
        "feature_ablation": ablation_results,
        "top_features": top_features,
    }
    save_json(metrics_payload, REPORTS_DIR / "validation_metrics.json")
    return metrics_payload


if __name__ == "__main__":
    summary = train_and_evaluate(run_ablation=True)
    print("Selected model:", summary["selected_model"])
    comp = pd.DataFrame(summary["model_comparison"]).sort_values("mean_mae")
    print(comp[["model", "fold1_aug_mae", "fold2_sep_mae", "fold3_oct_mae", "mean_mae", "mean_rmse", "mean_r2"]].to_string(index=False))
