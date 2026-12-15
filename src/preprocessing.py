"""Leakage-free preprocessing pipeline compatible with train, validation, and December inputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.utils import RANDOM_SEED

NegativeWeightStrategy = Literal["abs", "nan", "raw"]


@dataclass
class FreightPreprocessor:
    """Fit-on-train preprocessor for freight rate prediction.

    Learns coordinate lookups, missing-value imputers, category vocabularies,
    frequency maps, and leakage-free smoothed RPM target encodings strictly from
    training records, then applies the exact same transformations to validation
    and December chart inputs.
    """

    negative_weight_strategy: NegativeWeightStrategy = "abs"
    city_te_smoothing: float = 50.0
    lane_te_smoothing: float = 30.0
    n_oof_splits: int = 5
    random_state: int = RANDOM_SEED

    # Learned attributes (populated during fit)
    pickup_coords_: dict[str, tuple[float, float]] = field(default_factory=dict, init=False)
    delivery_coords_: dict[str, tuple[float, float]] = field(default_factory=dict, init=False)
    city_coords_: dict[str, tuple[float, float]] = field(default_factory=dict, init=False)
    global_pickup_lat_: float = field(default=37.0, init=False)
    global_pickup_lon_: float = field(default=-90.0, init=False)
    global_delivery_lat_: float = field(default=37.0, init=False)
    global_delivery_lon_: float = field(default=-90.0, init=False)

    weight_median_by_eq_: dict[str, float] = field(default_factory=dict, init=False)
    global_weight_median_: float = field(default=31400.0, init=False)

    market_median_by_dow_: dict[int, float] = field(default_factory=dict, init=False)
    global_market_median_: float = field(default=1.05, init=False)

    quote_median_by_eq_dow_: dict[tuple[str, int], float] = field(default_factory=dict, init=False)
    quote_median_by_eq_: dict[str, float] = field(default_factory=dict, init=False)
    global_quote_median_: float = field(default=2.05, init=False)

    equipment_categories_: list[str] = field(default_factory=list, init=False)
    pickup_freq_: dict[str, int] = field(default_factory=dict, init=False)
    delivery_freq_: dict[str, int] = field(default_factory=dict, init=False)
    lane_freq_: dict[str, int] = field(default_factory=dict, init=False)
    n_train_rows_: int = field(default=1, init=False)

    global_mean_rpm_: float = field(default=2.2, init=False)
    pickup_rpm_te_: dict[str, float] = field(default_factory=dict, init=False)
    delivery_rpm_te_: dict[str, float] = field(default_factory=dict, init=False)
    lane_rpm_te_: dict[str, float] = field(default_factory=dict, init=False)
    is_fitted_: bool = field(default=False, init=False)

    def fit(self, df: pd.DataFrame, target_col: str = "posted_rate") -> "FreightPreprocessor":
        """Learn preprocessing statistics strictly from training data."""
        work = df.copy()
        dt = pd.to_datetime(work["date"], errors="raise")
        work["_dow"] = dt.dt.dayofweek

        # 1. City coordinate lookups
        p_coords = work.groupby("pickup")[["pickup_lat", "pickup_lon"]].median()
        d_coords = work.groupby("delivery")[["delivery_lat", "delivery_lon"]].median()
        self.pickup_coords_ = {
            str(k): (float(v["pickup_lat"]), float(v["pickup_lon"]))
            for k, v in p_coords.iterrows()
        }
        self.delivery_coords_ = {
            str(k): (float(v["delivery_lat"]), float(v["delivery_lon"]))
            for k, v in d_coords.iterrows()
        }
        self.city_coords_ = {**self.delivery_coords_, **self.pickup_coords_}
        self.global_pickup_lat_ = float(work["pickup_lat"].median())
        self.global_pickup_lon_ = float(work["pickup_lon"].median())
        self.global_delivery_lat_ = float(work["delivery_lat"].median())
        self.global_delivery_lon_ = float(work["delivery_lon"].median())

        # 2. Weight statistics using the configured negative-weight handling
        cleaned_w = self._apply_negative_weight_policy(work["weight"])
        work["_cleaned_w"] = cleaned_w
        self.global_weight_median_ = float(cleaned_w.median())
        self.weight_median_by_eq_ = {
            str(eq): float(val) if pd.notna(val) else self.global_weight_median_
            for eq, val in work.groupby("equipment")["_cleaned_w"].median().items()
        }

        # 3. Market index statistics by day-of-week
        self.global_market_median_ = float(work["market_index"].median())
        self.market_median_by_dow_ = {
            int(dow): float(val) if pd.notna(val) else self.global_market_median_
            for dow, val in work.groupby("_dow")["market_index"].median().items()
        }

        # 4. Quote signal statistics by (equipment, day_of_week)
        self.global_quote_median_ = float(work["quote_signal"].median())
        self.quote_median_by_eq_ = {
            str(eq): float(val) if pd.notna(val) else self.global_quote_median_
            for eq, val in work.groupby("equipment")["quote_signal"].median().items()
        }
        self.quote_median_by_eq_dow_ = {
            (str(eq), int(dow)): float(val) if pd.notna(val) else self.quote_median_by_eq_.get(str(eq), self.global_quote_median_)
            for (eq, dow), val in work.groupby(["equipment", "_dow"])["quote_signal"].median().items()
        }

        # 5. Categorical vocabularies and frequency maps
        self.equipment_categories_ = sorted(work["equipment"].dropna().astype(str).unique().tolist())
        self.n_train_rows_ = max(len(work), 1)
        self.pickup_freq_ = {str(k): int(v) for k, v in work["pickup"].astype(str).value_counts().items()}
        self.delivery_freq_ = {str(k): int(v) for k, v in work["delivery"].astype(str).value_counts().items()}
        lanes = work["pickup"].astype(str) + " -> " + work["delivery"].astype(str)
        self.lane_freq_ = {str(k): int(v) for k, v in lanes.value_counts().items()}

        # 6. Full-train smoothed RPM target encoding (used when transforming validation/test/December)
        if target_col in work.columns:
            rpm = work[target_col].astype(float) / np.maximum(work["distance"].astype(float), 1.0)
            self.global_mean_rpm_ = float(rpm.mean())
            self.pickup_rpm_te_ = self._fit_smoothed_group_mean(
                work["pickup"].astype(str), rpm, self.global_mean_rpm_, self.city_te_smoothing
            )
            self.delivery_rpm_te_ = self._fit_smoothed_group_mean(
                work["delivery"].astype(str), rpm, self.global_mean_rpm_, self.city_te_smoothing
            )
            self.lane_rpm_te_ = self._fit_smoothed_group_mean(
                lanes, rpm, self.global_mean_rpm_, self.lane_te_smoothing
            )

        self.is_fitted_ = True
        return self

    def fit_transform(self, df: pd.DataFrame, target_col: str = "posted_rate") -> pd.DataFrame:
        """Fit on training data and transform using out-of-fold target encodings to prevent leakage."""
        self.fit(df, target_col=target_col)
        transformed = self.transform(df)

        if target_col in df.columns:
            rpm = df[target_col].astype(float) / np.maximum(df["distance"].astype(float), 1.0)
            lanes = df["pickup"].astype(str) + " -> " + df["delivery"].astype(str)
            kf = KFold(n_splits=self.n_oof_splits, shuffle=True, random_state=self.random_state)

            pickup_oof = np.full(len(df), self.global_mean_rpm_, dtype=float)
            delivery_oof = np.full(len(df), self.global_mean_rpm_, dtype=float)
            lane_oof = np.full(len(df), self.global_mean_rpm_, dtype=float)

            pickup_s = df["pickup"].astype(str).reset_index(drop=True)
            delivery_s = df["delivery"].astype(str).reset_index(drop=True)
            lane_s = lanes.reset_index(drop=True)
            rpm_s = rpm.reset_index(drop=True)

            for tr_idx, val_idx in kf.split(df):
                fold_prior = float(rpm_s.iloc[tr_idx].mean())
                p_map = self._fit_smoothed_group_mean(
                    pickup_s.iloc[tr_idx], rpm_s.iloc[tr_idx], fold_prior, self.city_te_smoothing
                )
                d_map = self._fit_smoothed_group_mean(
                    delivery_s.iloc[tr_idx], rpm_s.iloc[tr_idx], fold_prior, self.city_te_smoothing
                )
                l_map = self._fit_smoothed_group_mean(
                    lane_s.iloc[tr_idx], rpm_s.iloc[tr_idx], fold_prior, self.lane_te_smoothing
                )
                pickup_oof[val_idx] = pickup_s.iloc[val_idx].map(p_map).fillna(fold_prior).to_numpy()
                delivery_oof[val_idx] = delivery_s.iloc[val_idx].map(d_map).fillna(fold_prior).to_numpy()
                lane_oof[val_idx] = lane_s.iloc[val_idx].map(l_map).fillna(fold_prior).to_numpy()

            transformed["pickup_rpm_te"] = pickup_oof
            transformed["delivery_rpm_te"] = delivery_oof
            transformed["lane_rpm_te"] = lane_oof

        return transformed

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform train, validation, or December input frame without modifying the input."""
        if not self.is_fitted_:
            raise RuntimeError("FreightPreprocessor must be fitted before calling transform().")

        out = df.copy()
        dt = pd.to_datetime(out["date"], errors="raise")
        out["date_parsed"] = dt
        dow = dt.dt.dayofweek

        pickup_str = out["pickup"].astype(str)
        delivery_str = out["delivery"].astype(str)
        equip_str = out["equipment"].astype(str)
        lane_str = pickup_str + " -> " + delivery_str

        # Coordinates: preserve supplied coordinates if available; fill missing via training lookup
        out["pickup_lat"] = self._fill_coords(out, "pickup_lat", pickup_str, self.pickup_coords_, 0, self.global_pickup_lat_)
        out["pickup_lon"] = self._fill_coords(out, "pickup_lon", pickup_str, self.pickup_coords_, 1, self.global_pickup_lon_)
        out["delivery_lat"] = self._fill_coords(out, "delivery_lat", delivery_str, self.delivery_coords_, 0, self.global_delivery_lat_)
        out["delivery_lon"] = self._fill_coords(out, "delivery_lon", delivery_str, self.delivery_coords_, 1, self.global_delivery_lon_)

        # Weight handling + quality flags
        raw_weight = pd.to_numeric(out["weight"], errors="coerce") if "weight" in out.columns else pd.Series(np.nan, index=out.index)
        out["weight_is_missing"] = raw_weight.isna().astype(int)
        out["weight_was_negative"] = (raw_weight < 0).fillna(False).astype(int)
        cleaned_w = self._apply_negative_weight_policy(raw_weight)
        eq_weight_fill = equip_str.map(self.weight_median_by_eq_).fillna(self.global_weight_median_)
        out["weight_clean"] = cleaned_w.fillna(eq_weight_fill).astype(float)

        # Market index imputation (handles both missing values and absent column in December)
        if "market_index" in out.columns:
            raw_mi = pd.to_numeric(out["market_index"], errors="coerce")
        else:
            raw_mi = pd.Series(np.nan, index=out.index, dtype=float)
        out["market_index_is_missing"] = raw_mi.isna().astype(int)
        mi_fill = dow.map(self.market_median_by_dow_).fillna(self.global_market_median_)
        out["market_index_clean"] = raw_mi.fillna(mi_fill).astype(float)

        # Quote signal imputation (handles absent column in December)
        if "quote_signal" in out.columns:
            raw_qs = pd.to_numeric(out["quote_signal"], errors="coerce")
        else:
            raw_qs = pd.Series(np.nan, index=out.index, dtype=float)
        out["quote_signal_is_missing"] = raw_qs.isna().astype(int)
        qs_fill = pd.Series(
            [
                self.quote_median_by_eq_dow_.get(
                    (eq, int(d)),
                    self.quote_median_by_eq_.get(eq, self.global_quote_median_),
                )
                for eq, d in zip(equip_str, dow)
            ],
            index=out.index,
            dtype=float,
        )
        out["quote_signal_clean"] = raw_qs.fillna(qs_fill).astype(float)

        # Unseen / frequency indicators
        out["pickup_freq_rate"] = pickup_str.map(self.pickup_freq_).fillna(0).astype(float) / self.n_train_rows_
        out["delivery_freq_rate"] = delivery_str.map(self.delivery_freq_).fillna(0).astype(float) / self.n_train_rows_
        out["lane_freq_rate"] = lane_str.map(self.lane_freq_).fillna(0).astype(float) / self.n_train_rows_
        out["is_unseen_pickup"] = (~pickup_str.isin(self.pickup_freq_)).astype(int)
        out["is_unseen_delivery"] = (~delivery_str.isin(self.delivery_freq_)).astype(int)

        # Smoothed target encodings (for validation/test/December; overridden by OOF in fit_transform)
        out["pickup_rpm_te"] = pickup_str.map(self.pickup_rpm_te_).fillna(self.global_mean_rpm_).astype(float)
        out["delivery_rpm_te"] = delivery_str.map(self.delivery_rpm_te_).fillna(self.global_mean_rpm_).astype(float)
        out["lane_rpm_te"] = lane_str.map(self.lane_rpm_te_).fillna(self.global_mean_rpm_).astype(float)

        # Equipment one-hot + ordinal index (-1 for unseen)
        eq_to_idx = {cat: idx for idx, cat in enumerate(self.equipment_categories_)}
        out["equipment_code"] = equip_str.map(eq_to_idx).fillna(-1).astype(int)
        for cat in self.equipment_categories_:
            col_name = f"eq_{cat.replace(' ', '_')}"
            out[col_name] = (equip_str == cat).astype(int)

        out["distance"] = pd.to_numeric(out["distance"], errors="raise").astype(float)
        return out

    def _apply_negative_weight_policy(self, series: pd.Series) -> pd.Series:
        s = pd.to_numeric(series, errors="coerce").astype(float)
        if self.negative_weight_strategy == "abs":
            return s.abs()
        if self.negative_weight_strategy == "nan":
            return s.where(s >= 0, np.nan)
        if self.negative_weight_strategy == "raw":
            return s
        raise ValueError(f"Unsupported negative_weight_strategy: {self.negative_weight_strategy}")

    def _fill_coords(
        self,
        df: pd.DataFrame,
        col: str,
        city_series: pd.Series,
        primary_map: dict[str, tuple[float, float]],
        coord_idx: int,
        global_fallback: float,
    ) -> pd.Series:
        lookup_vals = city_series.map(
            lambda c: primary_map.get(c, self.city_coords_.get(c, (global_fallback, global_fallback)))[coord_idx]
        )
        if col in df.columns:
            existing = pd.to_numeric(df[col], errors="coerce")
            return existing.fillna(lookup_vals).astype(float)
        return lookup_vals.astype(float)

    @staticmethod
    def _fit_smoothed_group_mean(
        keys: pd.Series,
        values: pd.Series,
        prior: float,
        smoothing: float,
    ) -> dict[str, float]:
        stats = pd.DataFrame({"key": keys.values, "val": values.values}).groupby("key")["val"].agg(["count", "mean"])
        smoothed = (stats["count"] * stats["mean"] + smoothing * prior) / (stats["count"] + smoothing)
        return {str(k): float(v) for k, v in smoothed.items()}
