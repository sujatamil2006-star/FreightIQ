"""Dataset loading and schema validation utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils import DATA_DIR

TRAIN_REQUIRED_COLS = [
    "load_id",
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
    "posted_rate",
]

VALIDATION_REQUIRED_COLS = [c for c in TRAIN_REQUIRED_COLS if c != "posted_rate"]

TEMPLATE_REQUIRED_COLS = ["load_id", "predicted_rate"]

DECEMBER_REQUIRED_COLS = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate",
]


def _validate_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def load_train_data(path: Path | None = None) -> pd.DataFrame:
    """Load training dataset (`data/train-test.csv`)."""
    csv_path = path or (DATA_DIR / "train-test.csv")
    df = pd.read_csv(csv_path)
    _validate_columns(df, TRAIN_REQUIRED_COLS, "train-test.csv")
    return df


def load_validation_data(path: Path | None = None) -> pd.DataFrame:
    """Load holdout validation feature dataset (`data/validation.csv`)."""
    csv_path = path or (DATA_DIR / "validation.csv")
    df = pd.read_csv(csv_path)
    _validate_columns(df, VALIDATION_REQUIRED_COLS, "validation.csv")
    return df


def load_validation_template(path: Path | None = None) -> pd.DataFrame:
    """Load validation submission template (`data/validation-predictions-template.csv`)."""
    csv_path = path or (DATA_DIR / "validation-predictions-template.csv")
    df = pd.read_csv(csv_path)
    _validate_columns(df, TEMPLATE_REQUIRED_COLS, "validation-predictions-template.csv")
    return df


def load_december_inputs(path: Path | None = None) -> pd.DataFrame:
    """Load December chart input dataset (`data/december-chart-inputs.csv`)."""
    csv_path = path or (DATA_DIR / "december-chart-inputs.csv")
    df = pd.read_csv(csv_path)
    _validate_columns(df, DECEMBER_REQUIRED_COLS, "december-chart-inputs.csv")
    return df
