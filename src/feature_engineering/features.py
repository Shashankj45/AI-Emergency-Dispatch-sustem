"""Reusable feature engineering for traffic congestion and emergency demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

WEATHER_SEVERITY = {
    "Clear": 0.0,
    "Cloudy": 0.15,
    "Mist/Fog": 0.40,
    "Light Rain": 0.65,
    "Heavy Rain": 1.00,
}

TRAFFIC_NUMERIC_FEATURES = [
    "length_km",
    "lanes",
    "speed_limit_kmph",
    "base_congestion",
    "hour",
    "day_of_week",
    "is_weekend",
    "precipitation_mm",
    "visibility_km",
    "nearby_incident",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_morning_peak",
    "is_evening_peak",
    "road_capacity_index",
    "weather_severity_score",
]

TRAFFIC_CATEGORICAL_FEATURES = ["road_type", "zone", "weather_condition"]


def engineer_traffic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create cyclical time, peak, capacity, and weather severity features for traffic data."""
    feat = df.copy()
    hour = pd.to_numeric(feat["hour"], errors="coerce").fillna(12).astype(float)
    dow = pd.to_numeric(feat["day_of_week"], errors="coerce").fillna(0).astype(float)

    feat["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feat["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    feat["is_morning_peak"] = ((hour >= 8) & (hour <= 11)).astype(int)
    feat["is_evening_peak"] = ((hour >= 17) & (hour <= 21)).astype(int)
    feat["road_capacity_index"] = feat["lanes"].astype(float) * feat["speed_limit_kmph"].astype(float)
    feat["weather_severity_score"] = (
        feat["weather_condition"].astype(str).map(WEATHER_SEVERITY).fillna(0.15)
    )
    return feat


DEMAND_NUMERIC_FEATURES = [
    "hour",
    "day_of_week",
    "is_weekend",
    "precipitation_mm",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_evening_peak",
    "weather_severity_score",
    "lag_1h",
    "lag_2h",
    "lag_3h",
    "lag_24h",
    "rolling_mean_3h",
    "rolling_mean_24h",
]

DEMAND_CATEGORICAL_FEATURES = ["zone", "weather_condition"]


def engineer_demand_features(df: pd.DataFrame, drop_na_lags: bool = True) -> pd.DataFrame:
    """Create leak-free lagged and cyclical time-series features per Bengaluru zone."""
    feat = df.copy()
    feat["timestamp_dt"] = pd.to_datetime(feat["timestamp"])
    feat = feat.sort_values(["zone", "timestamp_dt"]).reset_index(drop=True)

    hour = feat["hour"].astype(float)
    dow = feat["day_of_week"].astype(float)
    feat["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feat["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    feat["is_evening_peak"] = ((hour >= 17) & (hour <= 22)).astype(int)
    feat["weather_severity_score"] = (
        feat["weather_condition"].astype(str).map(WEATHER_SEVERITY).fillna(0.15)
    )

    grouped = feat.groupby("zone")["incident_count"]
    feat["lag_1h"] = grouped.shift(1)
    feat["lag_2h"] = grouped.shift(2)
    feat["lag_3h"] = grouped.shift(3)
    feat["lag_24h"] = grouped.shift(24)
    feat["rolling_mean_3h"] = grouped.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    feat["rolling_mean_24h"] = grouped.transform(lambda s: s.shift(1).rolling(24, min_periods=1).mean())

    if drop_na_lags:
        feat = feat.dropna(subset=["lag_1h", "lag_2h", "lag_3h", "lag_24h"]).reset_index(drop=True)
    return feat
