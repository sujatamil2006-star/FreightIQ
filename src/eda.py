"""Exploratory Data Analysis and Dataset Audit for FreightIQ."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import (
    load_december_inputs,
    load_train_data,
    load_validation_data,
    load_validation_template,
)
from src.utils import FIGURES_DIR, REPORTS_DIR, ensure_directories, haversine_miles, save_json

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def audit_dataframe(df: pd.DataFrame, name: str) -> dict:
    """Compute structural, missingness, duplicate, and range checks for a dataset."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    neg_counts = {c: int((df[c] < 0).sum()) for c in numeric_cols}
    zero_counts = {c: int((df[c] == 0).sum()) for c in numeric_cols}
    missing_counts = {c: int(df[c].isna().sum()) for c in df.columns}
    dtypes = {c: str(df[c].dtype) for c in df.columns}

    info: dict = {
        "name": name,
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": list(df.columns),
        "dtypes": dtypes,
        "missing_counts": missing_counts,
        "negative_counts": neg_counts,
        "zero_counts": zero_counts,
        "duplicate_rows": int(df.duplicated().sum()),
    }
    if "load_id" in df.columns:
        info["duplicate_load_ids"] = int(df["load_id"].duplicated().sum())
    if "date" in df.columns:
        dt = pd.to_datetime(df["date"], errors="coerce")
        info["date_min"] = str(dt.min().date())
        info["date_max"] = str(dt.max().date())
        info["invalid_dates"] = int(dt.isna().sum())
        info["monthly_counts"] = {str(k): int(v) for k, v in dt.dt.to_period("M").value_counts().sort_index().items()}
    return info


def run_eda() -> dict:
    """Execute full dataset audit, save quantitative summary JSON, and produce EDA plots."""
    ensure_directories()

    train_df = load_train_data()
    val_df = load_validation_data()
    tmpl_df = load_validation_template()
    dec_df = load_december_inputs()

    train_work = train_df.copy()
    train_work["dt"] = pd.to_datetime(train_work["date"])
    train_work["month"] = train_work["dt"].dt.to_period("M").astype(str)
    train_work["dow"] = train_work["dt"].dt.dayofweek
    train_work["dom"] = train_work["dt"].dt.day
    train_work["rpm"] = train_work["posted_rate"] / train_work["distance"]
    train_work["haversine_miles"] = haversine_miles(
        train_work["pickup_lat"],
        train_work["pickup_lon"],
        train_work["delivery_lat"],
        train_work["delivery_lon"],
    )
    train_work["circuity"] = train_work["distance"] / np.maximum(train_work["haversine_miles"], 1e-6)

    # Weight anomaly investigation
    neg_w = train_work[train_work["weight"] < 0]
    pos_w = train_work[train_work["weight"] > 0]
    na_w = train_work[train_work["weight"].isna()]
    weight_audit = {
        "negative_count": int(len(neg_w)),
        "positive_count": int(len(pos_w)),
        "missing_count": int(len(na_w)),
        "negative_weight_min": float(neg_w["weight"].min()),
        "negative_weight_max": float(neg_w["weight"].max()),
        "negative_weight_median": float(neg_w["weight"].median()),
        "positive_weight_min": float(pos_w["weight"].min()),
        "positive_weight_max": float(pos_w["weight"].max()),
        "positive_weight_median": float(pos_w["weight"].median()),
        "neg_rpm_median": float(neg_w["rpm"].median()),
        "pos_rpm_median": float(pos_w["rpm"].median()),
        "na_rpm_median": float(na_w["rpm"].median()),
        "corr_pos_weight_rpm": float(pos_w["weight"].corr(pos_w["rpm"])),
        "corr_neg_abs_weight_rpm": float(neg_w["weight"].abs().corr(neg_w["rpm"])),
    }

    # Extreme RPM / outlier investigation
    normal_band = train_work[(train_work["rpm"] >= 1.2) & (train_work["rpm"] <= 4.5)]
    low_outliers = train_work[train_work["rpm"] < 1.2]
    high_outliers = train_work[train_work["rpm"] > 4.5]

    # Categorical & unseen checks
    cat_audit = {}
    for col in ("pickup", "delivery", "equipment"):
        tr_set = set(train_df[col].dropna().unique())
        va_set = set(val_df[col].dropna().unique())
        dec_set = set(dec_df[col].dropna().unique())
        cat_audit[col] = {
            "train_cardinality": len(tr_set),
            "val_cardinality": len(va_set),
            "unseen_in_val": sorted(va_set - tr_set),
            "unseen_in_dec": sorted(dec_set - tr_set),
        }

    # Coordinate uniqueness
    coord_audit = {
        "max_unique_pickup_lat_per_city": int(train_df.groupby("pickup")["pickup_lat"].nunique().max()),
        "max_unique_pickup_lon_per_city": int(train_df.groupby("pickup")["pickup_lon"].nunique().max()),
        "max_unique_delivery_lat_per_city": int(train_df.groupby("delivery")["delivery_lat"].nunique().max()),
        "max_unique_delivery_lon_per_city": int(train_df.groupby("delivery")["delivery_lon"].nunique().max()),
    }

    # Correlations on full train and normal band
    corr_cols = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "haversine_miles",
        "circuity",
        "weight",
        "market_index",
        "quote_signal",
        "posted_rate",
        "rpm",
    ]
    corrs_full = train_work[corr_cols].corr()["posted_rate"].round(4).to_dict()
    corrs_rpm_mid = normal_band[corr_cols].corr()["rpm"].round(4).to_dict()

    # Monthly summary
    monthly = (
        train_work.groupby("month")
        .agg(
            loads=("load_id", "count"),
            mean_rate=("posted_rate", "mean"),
            median_rate=("posted_rate", "median"),
            mean_rpm=("rpm", "mean"),
            mean_market_index=("market_index", "mean"),
            mean_quote_signal=("quote_signal", "mean"),
            mean_distance=("distance", "mean"),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    # Equipment summary
    equip_summary = (
        train_work.groupby("equipment")
        .agg(
            loads=("load_id", "count"),
            mean_rate=("posted_rate", "mean"),
            median_rate=("posted_rate", "median"),
            mean_rpm=("rpm", "mean"),
            median_rpm=("rpm", "median"),
            mean_distance=("distance", "mean"),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    # Validation template order alignment check
    template_matches_val = bool((tmpl_df["load_id"] == val_df["load_id"]).all())

    summary = {
        "datasets": {
            "train": audit_dataframe(train_df, "train-test.csv"),
            "validation": audit_dataframe(val_df, "validation.csv"),
            "template": audit_dataframe(tmpl_df, "validation-predictions-template.csv"),
            "december": audit_dataframe(dec_df, "december-chart-inputs.csv"),
        },
        "template_id_order_matches_validation": template_matches_val,
        "target_summary": {
            "min": float(train_work["posted_rate"].min()),
            "p01": float(train_work["posted_rate"].quantile(0.01)),
            "p25": float(train_work["posted_rate"].quantile(0.25)),
            "median": float(train_work["posted_rate"].median()),
            "mean": float(train_work["posted_rate"].mean()),
            "p75": float(train_work["posted_rate"].quantile(0.75)),
            "p99": float(train_work["posted_rate"].quantile(0.99)),
            "max": float(train_work["posted_rate"].max()),
            "std": float(train_work["posted_rate"].std()),
        },
        "rpm_outliers": {
            "low_rpm_lt_1_2_count": int(len(low_outliers)),
            "high_rpm_gt_4_5_count": int(len(high_outliers)),
            "normal_band_count": int(len(normal_band)),
            "low_rpm_pct": float(len(low_outliers) / len(train_work) * 100.0),
            "high_rpm_pct": float(len(high_outliers) / len(train_work) * 100.0),
        },
        "weight_audit": weight_audit,
        "categorical_audit": cat_audit,
        "coordinate_audit": coord_audit,
        "correlations_posted_rate_full": corrs_full,
        "correlations_rpm_normal_band": corrs_rpm_mid,
        "monthly_summary": monthly,
        "equipment_summary": equip_summary,
    }

    save_json(summary, REPORTS_DIR / "eda_summary.json")
    _generate_eda_figures(train_work, val_df)
    return summary


def _generate_eda_figures(train_work: pd.DataFrame, val_df: pd.DataFrame) -> None:
    """Create publication-quality EDA diagnostic plots."""
    # 1. Target and RPM distributions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.histplot(train_work["posted_rate"].clip(upper=8000), bins=60, ax=axes[0], color="#064A56")
    axes[0].set_title("Posted Rate Distribution (clipped at $8,000)")
    axes[0].set_xlabel("Posted Rate ($)")
    axes[0].set_ylabel("Loads")

    sns.histplot(train_work["rpm"].clip(upper=5.0), bins=60, ax=axes[1], color="#1D7874")
    axes[1].set_title("Rate per Mile ($/mi, clipped at $5.0/mi)")
    axes[1].set_xlabel("Posted Rate / Distance ($/mi)")
    axes[1].set_ylabel("Loads")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_target_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Distance vs Posted Rate by Equipment
    sample = train_work.sample(n=min(6000, len(train_work)), random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    sns.scatterplot(
        data=sample[sample["rpm"].between(1.0, 4.0)],
        x="distance",
        y="posted_rate",
        hue="equipment",
        alpha=0.35,
        s=14,
        ax=axes[0],
    )
    axes[0].set_title("Distance vs Posted Rate (Core Rate Band)")
    axes[0].set_xlabel("Road Distance (miles)")
    axes[0].set_ylabel("Posted Rate ($)")

    sns.scatterplot(
        data=sample[sample["rpm"].between(1.0, 4.0)],
        x="distance",
        y="rpm",
        hue="equipment",
        alpha=0.35,
        s=14,
        ax=axes[1],
    )
    axes[1].set_title("Distance vs Rate per Mile (Fixed-Cost Taper)")
    axes[1].set_xlabel("Road Distance (miles)")
    axes[1].set_ylabel("Rate per Mile ($/mi)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_distance_vs_rate.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Monthly trends (Train Jan-Oct vs Val Market Index Nov-Dec)
    tr_m = (
        train_work.groupby("month")
        .agg(mean_rpm=("rpm", "mean"), mean_mi=("market_index", "mean"), mean_qs=("quote_signal", "mean"))
        .reset_index()
    )
    val_work = val_df.copy()
    val_work["month"] = pd.to_datetime(val_work["date"]).dt.to_period("M").astype(str)
    va_m = (
        val_work.groupby("month")
        .agg(mean_mi=("market_index", "mean"), mean_qs=("quote_signal", "mean"))
        .reset_index()
    )
    mi_all = pd.concat([tr_m[["month", "mean_mi"]], va_m[["month", "mean_mi"]]], ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].plot(tr_m["month"], tr_m["mean_rpm"], marker="o", color="#064A56", linewidth=2)
    axes[0].set_title("Monthly Mean Rate per Mile (Jan-Oct 2025)")
    axes[0].set_ylabel("Mean Rate per Mile ($/mi)")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].plot(mi_all["month"], mi_all["mean_mi"], marker="s", color="#B85D19", linewidth=2)
    axes[1].axvline(x=9.5, color="#666666", linestyle="--", linewidth=1, label="Train/Val Split")
    axes[1].set_title("Monthly Mean Market Index (Jan-Dec 2025)")
    axes[1].set_ylabel("Mean market_index")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_monthly_trends.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Equipment & Day-of-week patterns (normal band)
    normal = train_work[train_work["rpm"].between(1.2, 4.5)]
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_stats = normal.groupby("dow")[["rpm", "market_index"]].mean().reindex(range(7))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    sns.boxplot(data=normal, x="equipment", y="rpm", hue="equipment", legend=False, ax=axes[0], palette="crest")
    axes[0].set_title("Rate per Mile by Equipment Category")
    axes[0].set_xlabel("Equipment")
    axes[0].set_ylabel("Rate per Mile ($/mi)")

    ax2 = axes[1].twinx()
    axes[1].plot(dow_labels, dow_stats["rpm"], marker="o", color="#064A56", linewidth=2, label="Mean RPM")
    ax2.plot(dow_labels, dow_stats["market_index"], marker="^", linestyle="--", color="#B85D19", linewidth=1.8, label="Market Index")
    axes[1].set_title("Day-of-Week Seasonality: RPM & Market Index")
    axes[1].set_ylabel("Mean RPM ($/mi)", color="#064A56")
    ax2.set_ylabel("Mean market_index", color="#B85D19")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_equipment_and_dow.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Weight sign-flip audit
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    pos_w = train_work[train_work["weight"] > 0]["weight"]
    neg_w = train_work[train_work["weight"] < 0]["weight"].abs()
    sns.kdeplot(pos_w, label="Positive weight (n=47,408)", ax=axes[0], color="#064A56", linewidth=2)
    sns.kdeplot(neg_w, label="abs(Negative weight) (n=292)", ax=axes[0], color="#C0392B", linestyle="--", linewidth=2)
    axes[0].set_title("Weight Distribution: Positive vs |Negative|")
    axes[0].set_xlabel("Weight (lb)")
    axes[0].legend()

    w_groups = pd.DataFrame(
        {
            "group": np.where(
                train_work["weight"].isna(),
                "Missing",
                np.where(train_work["weight"] < 0, "Negative", "Positive"),
            ),
            "rpm": train_work["rpm"],
        }
    )
    sns.boxplot(data=w_groups[w_groups["rpm"].between(1.2, 4.0)], x="group", y="rpm", hue="group", legend=False, ax=axes[1])
    axes[1].set_title("Rate per Mile Across Weight Quality Groups")
    axes[1].set_xlabel("Weight Group")
    axes[1].set_ylabel("Rate per Mile ($/mi)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_weight_audit.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    audit = run_eda()
    print("EDA complete.")
    print("Train shape:", audit["datasets"]["train"]["shape"])
    print("Validation shape:", audit["datasets"]["validation"]["shape"])
    print("December shape:", audit["datasets"]["december"]["shape"])
    print("Template ID alignment:", audit["template_id_order_matches_validation"])
    print("Weight audit:", audit["weight_audit"])
    print("RPM outliers:", audit["rpm_outliers"])
    print("Unseen pickup in val:", audit["categorical_audit"]["pickup"]["unseen_in_val"])
