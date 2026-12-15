"""Tests for data loading and FreightPreprocessor."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loader import (
    load_december_inputs,
    load_train_data,
    load_validation_data,
    load_validation_template,
)
from src.preprocessing import FreightPreprocessor


def test_data_loaders_shapes_and_schemas():
    train = load_train_data()
    val = load_validation_data()
    tmpl = load_validation_template()
    dec = load_december_inputs()

    assert train.shape == (48_000, 14)
    assert val.shape == (12_000, 13)
    assert tmpl.shape == (12_000, 2)
    assert dec.shape == (31, 7)
    assert (tmpl["load_id"] == val["load_id"]).all()


def test_preprocessor_handles_missing_negative_unseen_and_december():
    train = load_train_data().head(1000).copy()
    prep = FreightPreprocessor(negative_weight_strategy="abs")
    tr_proc = prep.fit_transform(train)

    assert not tr_proc["weight_clean"].isna().any()
    assert not tr_proc["market_index_clean"].isna().any()
    assert not tr_proc["quote_signal_clean"].isna().any()

    # Synthetic unseen city + negative weight + missing market_index
    unseen_sample = pd.DataFrame(
        {
            "load_id": ["TE-999999"],
            "pickup": ["UnseenCityA"],
            "delivery": ["UnseenCityB"],
            "pickup_lat": [35.0],
            "pickup_lon": [-85.0],
            "delivery_lat": [40.0],
            "delivery_lon": [-83.0],
            "distance": [420.0],
            "equipment": ["UnseenEquip"],
            "weight": [-25000.0],
            "date": ["2025-11-15"],
            "market_index": [np.nan],
            "quote_signal": [2.1],
        }
    )
    val_proc = prep.transform(unseen_sample)
    assert val_proc["is_unseen_pickup"].iloc[0] == 1
    assert val_proc["is_unseen_delivery"].iloc[0] == 1
    assert val_proc["weight_was_negative"].iloc[0] == 1
    assert val_proc["weight_clean"].iloc[0] == 25000.0
    assert val_proc["market_index_is_missing"].iloc[0] == 1
    assert np.isfinite(val_proc["market_index_clean"].iloc[0])
    assert val_proc["equipment_code"].iloc[0] == -1

    # December 7-column compatibility
    dec = load_december_inputs()
    dec_proc = prep.transform(dec)
    assert len(dec_proc) == 31
    assert not dec_proc[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].isna().any().any()
    assert not dec_proc[["market_index_clean", "quote_signal_clean", "weight_clean"]].isna().any().any()
