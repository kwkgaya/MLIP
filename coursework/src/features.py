# AI-GENERATED: written by Claude (Anthropic) for the student, not by the student.
"""Feature engineering as scikit-learn transformers, fitted on training data only."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import MONTHS

NUMERIC = ["dwell_time", "dwell_missing", "on_train_forecast",
           "off_train_forecast", "passengers_per_dwell_min", "feels_like",
           "pressure", "humidity", "wind_speed", "rain_1h", "snow_1h",
           "clouds_all", "hour_sin", "hour_cos", "month_sin", "month_cos",
           "train_service"]
CATEGORICAL = ["origin", "dest", "location", "weather_main", "day",
               "train_route_id"]

# Why each raw column is not fed to the models.
DROPPED = {
    "train_class": "constant (every row is 'Azuma')",
    "temp, temp_min, temp_max": "correlate 0.99 with each other / feels_like",
    "on/off_train_bookings": "correlate 0.97-0.98 with the forecasts",
    "location/origin/dest_part_of_day": "coarser copies of time of day",
    "year": "the test period is in the latest year; it would not generalise",
    "train_amplitude_record": "no association with target; meaning unknown",
}


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Impute dwell time and create derived features.

    dwell_time is imputed with the median of the same station, learned in fit.
    """

    def fit(self, X, y=None):
        self.station_median_ = X.groupby("location")["dwell_time"].median().to_dict()
        self.global_median_ = float(X["dwell_time"].median())
        return self

    def transform(self, X):
        out = X.copy()
        out["dwell_missing"] = out["dwell_time"].isna().astype(int)
        fill = out["location"].map(self.station_median_).fillna(self.global_median_)
        out["dwell_time"] = out["dwell_time"].fillna(fill).astype(float)
        # Feature cross: passenger movement squeezed into the scheduled stop.
        out["passengers_per_dwell_min"] = (
            (out["on_train_forecast"] + out["off_train_forecast"])
            / out["dwell_time"].clip(lower=1))
        # Cyclical encoding so that 23:00 is next to 00:00, December to January.
        month = out["month"].map({m: i for i, m in enumerate(MONTHS)})
        for name, values, size in [("hour", out["location_hour"], 24),
                                   ("month", month, 12)]:
            out[f"{name}_sin"] = np.sin(2 * np.pi * values / size)
            out[f"{name}_cos"] = np.cos(2 * np.pi * values / size)
        return out[NUMERIC + CATEGORICAL]


def build_pipeline(model) -> Pipeline:
    """Feature engineering -> scaling/encoding -> model, as one object."""
    prepare = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        # Rare stations are pooled; unseen ones are handled at prediction time.
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=50, sparse_output=False),
         CATEGORICAL),
    ])
    return Pipeline([("features", FeatureBuilder()), ("prepare", prepare),
                     ("model", model)])
