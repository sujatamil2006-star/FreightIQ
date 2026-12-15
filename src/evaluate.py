"""Evaluation, slice diagnostics, explainability, and plotting for FreightIQ."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils import FIGURES_DIR, compute_regression_metrics, ensure_directories

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def compute_slice_metrics(holdout_df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Evaluate predictions across months, equipment categories, and distance buckets."""
    frame = holdout_df[["equipment", "distance", "date"]].copy()
    frame["y_true"] = y_true
    frame["y_pred"] = y_pred
    frame["month"] = pd.to_datetime(frame["date"]).dt.to_period("M").astype(str)
    frame["distance_bucket"] = pd.cut(
        frame["distance"],
        bins=[0, 300, 600, 1200, 2000, 5000],
        labels=["0-300", "300-600", "600-1200", "1200-2000", "2000+"],
    ).astype(str)

    slices: dict[str, list[dict]] = {}
    for slice_col in ("month", "equipment", "distance_bucket"):
        rows = []
        for group_val, grp in frame.groupby(slice_col, observed=False):
            m = compute_regression_metrics(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy())
            m[slice_col] = str(group_val)
            m["count"] = int(len(grp))
            rows.append(m)
        slices[slice_col] = rows
    return slices


def generate_evaluation_figures(
    comparison_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    best_model: object,
    X_explain: pd.DataFrame,
    slice_metrics: dict,
) -> list[dict]:
    """Generate model comparison, actual-vs-predicted, residual, slice, and feature-importance plots."""
    ensure_directories()

    # 1. Model comparison MAE chart
    comp_sorted = comparison_df.sort_values("mean_mae", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    colors = ["#064A56" if i == 0 else "#5A8F96" for i in range(len(comp_sorted))]
    bars = ax.barh(comp_sorted["model"], comp_sorted["mean_mae"], xerr=comp_sorted["std_mae"], color=colors, capsize=4)
    ax.invert_yaxis()
    ax.set_xlabel("Chronological Holdout MAE ($)")
    ax.set_title("Model Comparison: 3-Fold Expanding-Window MAE (Lower is Better)")
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, comp_sorted["mean_mae"]):
        ax.text(val + 3.0, bar.get_y() + bar.get_height() / 2.0, f"${val:.2f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison_mae.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Actual vs Predicted (Chronological Holdouts Aug-Oct)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].scatter(y_true, y_pred, alpha=0.18, s=10, color="#064A56")
    lim_max = float(max(np.percentile(y_true, 99.5), np.percentile(y_pred, 99.5)))
    axes[0].plot([0, lim_max], [0, lim_max], color="#C0392B", linestyle="--", linewidth=1.5, label="Ideal y = x")
    axes[0].set_xlim(0, lim_max)
    axes[0].set_ylim(0, lim_max)
    axes[0].set_xlabel("Actual Posted Rate ($)")
    axes[0].set_ylabel("Predicted Rate ($)")
    axes[0].set_title("Actual vs Predicted (Chronological Holdouts Aug-Oct)")
    axes[0].legend()

    core_mask = (y_true <= 6000) & (y_pred <= 6000)
    axes[1].hexbin(y_true[core_mask], y_pred[core_mask], gridsize=45, cmap="YlGnBu", mincnt=1)
    axes[1].plot([0, 6000], [0, 6000], color="#C0392B", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Actual Posted Rate ($)")
    axes[1].set_ylabel("Predicted Rate ($)")
    axes[1].set_title("Density View (Rates <= $6,000)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "actual_vs_predicted.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Residual analysis
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    clipped_res = np.clip(residuals, -600, 600)
    sns.histplot(clipped_res, bins=60, ax=axes[0], color="#1D7874")
    axes[0].axvline(0.0, color="#C0392B", linestyle="--", linewidth=1.3)
    axes[0].set_title("Residual Distribution (Actual - Predicted, clipped +/-$600)")
    axes[0].set_xlabel("Residual ($)")
    axes[0].set_ylabel("Loads")

    axes[1].scatter(holdout_df["distance"], clipped_res, alpha=0.15, s=9, color="#064A56")
    axes[1].axhline(0.0, color="#C0392B", linestyle="--", linewidth=1.3)
    axes[1].set_title("Residuals vs Road Distance (clipped +/-$600)")
    axes[1].set_xlabel("Distance (miles)")
    axes[1].set_ylabel("Residual ($)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "residual_analysis.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Slice performance across Month, Equipment, Distance Bucket
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    for ax, key, title in zip(
        axes,
        ("month", "equipment", "distance_bucket"),
        ("MAE by Holdout Month", "MAE by Equipment", "MAE by Distance Bucket"),
    ):
        sdf = pd.DataFrame(slice_metrics[key])
        ax.bar(sdf[key], sdf["mae"], color="#064A56")
        ax.set_title(title)
        ax.set_ylabel("MAE ($)")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "slice_performance.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Native Feature Importance + optional SHAP summary
    top_features: list[dict] = []
    if hasattr(best_model, "feature_importances_"):
        importances = np.asarray(best_model.feature_importances_, dtype=float)
        imp_df = (
            pd.DataFrame({"feature": list(X_explain.columns), "importance": importances})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        top_features = imp_df.head(20).to_dict(orient="records")
        top15 = imp_df.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        ax.barh(top15["feature"], top15["importance"], color="#064A56")
        ax.set_title("Top 15 Most Influential Pricing Features (Gain / Split Importance)")
        ax.set_xlabel("Relative Importance")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "feature_importance.png", bbox_inches="tight")
        plt.close(fig)

    # Optional SHAP extension (safe try/except)
    try:
        import shap

        shap_sample = X_explain.sample(n=min(1500, len(X_explain)), random_state=42)
        explainer = shap.TreeExplainer(best_model)
        shap_vals = explainer.shap_values(shap_sample)
        plt.figure(figsize=(9.2, 5.2))
        shap.summary_plot(shap_vals, shap_sample, max_display=15, show=False)
        plt.title("SHAP Summary (Impact on Predicted Rate per Mile)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "shap_summary.png", bbox_inches="tight", dpi=150)
        plt.close()
    except Exception as exc:
        print(f"SHAP extension skipped ({exc}).")

    return top_features
