"""Route-aware feature engineering for FreightIQ."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import bearing_degrees, haversine_miles

FEATURE_GROUPS: dict[str, list[str]] = {
    "geographical": [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "lat_diff",
        "lon_diff",
        "abs_lat_diff",
        "abs_lon_diff",
        "midpoint_lat",
        "midpoint_lon",
        "haversine_miles",
        "road_to_geo_ratio",
        "excess_road_miles",
        "route_bearing_deg",
        "bearing_sin",
        "bearing_cos",
        "is_eastbound",
        "is_northbound",
        "pickup_freq_rate",
        "delivery_freq_rate",
        "lane_freq_rate",
        "is_unseen_pickup",
        "is_unseen_delivery",
        "pickup_rpm_te",
        "delivery_rpm_te",
        "lane_rpm_te",
    ],
    "transportation": [
        "distance",
        "log_distance",
        "sqrt_distance",
        "inv_distance",
        "weight_clean",
        "weight_tons",
        "weight_is_missing",
        "weight_was_negative",
        "weight_per_mile",
        "weight_x_distance",
        "equipment_code",
        "eq_Dry_Van",
        "eq_Flatbed",
        "eq_Reefer",
        "is_reefer_x_distance",
        "is_flatbed_x_distance",
        "is_reefer_x_log_distance",
        "is_flatbed_x_log_distance",
        "is_reefer_x_weight",
        "is_flatbed_x_weight",
    ],
    "market": [
        "market_index_clean",
        "market_index_is_missing",
        "quote_signal_clean",
        "quote_signal_is_missing",
        "market_x_distance",
        "quote_x_distance",
        "market_x_quote",
        "market_x_weight",
        "market_x_reefer",
        "market_x_flatbed",
    ],
    "temporal": [
        "day_of_week",
        "is_weekend",
        "dow_sin",
        "dow_cos",
    ],
    "calendar_extended": [
        "day_of_month",
        "month",
        "week_of_year",
        "day_of_year",
        "is_month_start",
        "is_month_end",
        "dom_sin",
        "dom_cos",
        "doy_sin",
        "doy_cos",
    ],
}

VALIDATED_FEATURE_GROUPS: tuple[str, ...] = ("geographical", "transportation", "temporal")


def get_feature_columns(groups: tuple[str, ...] | list[str] | None = None) -> list[str]:
    """Return ordered list of model feature columns for the requested feature groups.

    Defaults to `VALIDATED_FEATURE_GROUPS` (`geographical`, `transportation`, `temporal`),
    which demonstrated superior chronological generalization over non-stationary market
    and raw calendar-trend features during expanding-window ablation.
    """
    selected = list(VALIDATED_FEATURE_GROUPS) if groups is None else list(groups)
    cols: list[str] = []
    for group in selected:
        if group not in FEATURE_GROUPS:
            raise ValueError(f"Unknown feature group: {group}")
        cols.extend(FEATURE_GROUPS[group])
    return cols


def engineer_features(
    preprocessed_df: pd.DataFrame,
    groups: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    """Create geographical, transportation, market, and temporal features from preprocessed data."""
    df = preprocessed_df.copy()
    dt = pd.to_datetime(df["date_parsed"])

    for eq_col in ("eq_Dry_Van", "eq_Flatbed", "eq_Reefer"):
        if eq_col not in df.columns:
            df[eq_col] = 0

    # --- A. Geographical intelligence ---
    df["lat_diff"] = df["delivery_lat"] - df["pickup_lat"]
    df["lon_diff"] = df["delivery_lon"] - df["pickup_lon"]
    df["abs_lat_diff"] = df["lat_diff"].abs()
    df["abs_lon_diff"] = df["lon_diff"].abs()
    df["midpoint_lat"] = 0.5 * (df["pickup_lat"] + df["delivery_lat"])
    df["midpoint_lon"] = 0.5 * (df["pickup_lon"] + df["delivery_lon"])

    hav = haversine_miles(
        df["pickup_lat"],
        df["pickup_lon"],
        df["delivery_lat"],
        df["delivery_lon"],
    )
    df["haversine_miles"] = hav
    df["road_to_geo_ratio"] = df["distance"] / np.maximum(hav, 1.0)
    df["excess_road_miles"] = df["distance"] - hav

    bearing = bearing_degrees(
        df["pickup_lat"],
        df["pickup_lon"],
        df["delivery_lat"],
        df["delivery_lon"],
    )
    df["route_bearing_deg"] = bearing
    bearing_rad = np.radians(bearing)
    df["bearing_sin"] = np.sin(bearing_rad)
    df["bearing_cos"] = np.cos(bearing_rad)
    df["is_eastbound"] = (df["lon_diff"] > 0).astype(int)
    df["is_northbound"] = (df["lat_diff"] > 0).astype(int)

    # --- B. Transportation intelligence ---
    dist = df["distance"].astype(float)
    safe_dist = np.maximum(dist, 1.0)
    df["log_distance"] = np.log1p(dist)
    df["sqrt_distance"] = np.sqrt(np.maximum(dist, 0.0))
    df["inv_distance"] = 1.0 / safe_dist
    df["weight_tons"] = df["weight_clean"] / 2000.0
    df["weight_per_mile"] = df["weight_clean"] / safe_dist
    df["weight_x_distance"] = df["weight_tons"] * dist

    df["is_reefer_x_distance"] = df["eq_Reefer"] * dist
    df["is_flatbed_x_distance"] = df["eq_Flatbed"] * dist
    df["is_reefer_x_log_distance"] = df["eq_Reefer"] * df["log_distance"]
    df["is_flatbed_x_log_distance"] = df["eq_Flatbed"] * df["log_distance"]
    df["is_reefer_x_weight"] = df["eq_Reefer"] * df["weight_tons"]
    df["is_flatbed_x_weight"] = df["eq_Flatbed"] * df["weight_tons"]

    # --- C. Market intelligence (available for diagnostics/ablation) ---
    mi = df["market_index_clean"]
    qs = df["quote_signal_clean"]
    df["market_x_distance"] = mi * dist
    df["quote_x_distance"] = qs * dist
    df["market_x_quote"] = mi * qs
    df["market_x_weight"] = mi * df["weight_tons"]
    df["market_x_reefer"] = mi * df["eq_Reefer"]
    df["market_x_flatbed"] = mi * df["eq_Flatbed"]

    # --- D. Temporal intelligence ---
    df["day_of_week"] = dt.dt.dayofweek.astype(int)
    df["day_of_month"] = dt.dt.day.astype(int)
    df["month"] = dt.dt.month.astype(int)
    df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    df["day_of_year"] = dt.dt.dayofyear.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_month_start"] = (df["day_of_month"] <= 5).astype(int)
    df["is_month_end"] = (df["day_of_month"] >= 25).astype(int)

    df["dow_sin"] = np.sin(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["dom_sin"] = np.sin(2.0 * np.pi * (df["day_of_month"] - 1) / 31.0)
    df["dom_cos"] = np.cos(2.0 * np.pi * (df["day_of_month"] - 1) / 31.0)
    df["doy_sin"] = np.sin(2.0 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * df["day_of_year"] / 365.25)

    feature_cols = get_feature_columns(groups)
    return df[feature_cols].astype(float)
