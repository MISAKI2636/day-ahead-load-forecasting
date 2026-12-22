from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

from load_forecasting.config import Config, ensure_parent


FIXED_PORTUGAL_HOLIDAYS = {
    (1, 1),
    (4, 25),
    (5, 1),
    (6, 10),
    (8, 15),
    (10, 5),
    (11, 1),
    (12, 1),
    (12, 8),
    (12, 25),
}

GOOD_FRIDAY = {
    date(2011, 4, 22),
    date(2012, 4, 6),
    date(2013, 3, 29),
    date(2014, 4, 18),
}


def build_direct_model_dataset(hourly: pd.DataFrame, config: Config) -> pd.DataFrame:
    hourly = hourly.copy()
    hourly["timestamp"] = pd.to_datetime(hourly["timestamp"])
    series = hourly.set_index("timestamp")["load"].sort_index().asfreq("h")

    feature_frame = _build_origin_feature_frame(series, config)
    origins = feature_frame.index[
        (feature_frame.index.hour == config.features.forecast_hour)
        & (feature_frame.index >= pd.Timestamp(config.data.study_start))
        & (feature_frame.index <= pd.Timestamp(config.data.test_end))
    ]

    rows: list[dict[str, object]] = []
    horizon = config.features.horizon_hours
    for origin in origins:
        origin_features = feature_frame.loc[origin]
        if origin_features.isna().any():
            continue
        target_index = pd.date_range(origin, periods=horizon, freq="h")
        target_values = series.reindex(target_index)
        if target_values.isna().any():
            continue

        base = origin_features.to_dict()
        base.update(_calendar_features(origin, "origin"))
        split = _assign_split(origin, config)
        if split is None:
            continue

        for step, target_ts in enumerate(target_index, start=1):
            row = dict(base)
            row.update(_calendar_features(target_ts, "target"))
            row["forecast_origin"] = origin
            row["target_timestamp"] = target_ts
            row["horizon"] = step
            row["split"] = split
            row["y"] = float(target_values.loc[target_ts])
            rows.append(row)

    dataset = pd.DataFrame(rows)
    if not dataset.empty:
        leading = ["forecast_origin", "target_timestamp", "horizon", "split", "y"]
        dataset = dataset[leading + [col for col in dataset.columns if col not in leading]]
    return dataset


def save_model_dataset(dataset: pd.DataFrame, config: Config) -> None:
    output_path = ensure_parent(config.data.model_dataset_path)
    dataset.to_csv(output_path, index=False, encoding="utf-8")


def feature_columns(dataset: pd.DataFrame) -> list[str]:
    excluded = {"forecast_origin", "target_timestamp", "split", "y"}
    return [col for col in dataset.columns if col not in excluded]


def _build_origin_feature_frame(series: pd.Series, config: Config) -> pd.DataFrame:
    features = pd.DataFrame(index=series.index)
    for lag in sorted(set(config.features.lags)):
        features[f"lag_{lag}"] = series.shift(lag)

    shifted = series.shift(1)
    for window in sorted(set(config.features.rolling_windows)):
        rolling = shifted.rolling(window=window, min_periods=window)
        features[f"roll_mean_{window}"] = rolling.mean()
        features[f"roll_std_{window}"] = rolling.std(ddof=0)
        if window == 24:
            features[f"roll_min_{window}"] = rolling.min()
            features[f"roll_max_{window}"] = rolling.max()

    features["diff_1"] = series.shift(1) - series.shift(2)
    features["diff_24"] = series.shift(1) - series.shift(25)
    features["load_minus_roll_mean_24"] = series.shift(1) - features["roll_mean_24"]
    return features


def _calendar_features(ts: pd.Timestamp, prefix: str) -> dict[str, object]:
    hour = ts.hour
    dow = ts.dayofweek
    month = ts.month
    day_of_year = ts.dayofyear
    return {
        f"{prefix}_hour": hour,
        f"{prefix}_dow": dow,
        f"{prefix}_month": month,
        f"{prefix}_dayofyear": day_of_year,
        f"{prefix}_is_weekend": int(dow >= 5),
        f"{prefix}_is_holiday_pt": int(_is_portugal_holiday(ts.date())),
        f"{prefix}_is_dst_transition": int(_is_dst_transition_day(ts.date())),
        f"{prefix}_hour_sin": math.sin(2 * math.pi * hour / 24),
        f"{prefix}_hour_cos": math.cos(2 * math.pi * hour / 24),
        f"{prefix}_dow_sin": math.sin(2 * math.pi * dow / 7),
        f"{prefix}_dow_cos": math.cos(2 * math.pi * dow / 7),
        f"{prefix}_doy_sin": math.sin(2 * math.pi * day_of_year / 366),
        f"{prefix}_doy_cos": math.cos(2 * math.pi * day_of_year / 366),
    }


def _assign_split(origin: pd.Timestamp, config: Config) -> str | None:
    if origin <= pd.Timestamp(config.data.train_end):
        return "train"
    if origin <= pd.Timestamp(config.data.val_end):
        return "val"
    if origin <= pd.Timestamp(config.data.test_end):
        return "test"
    return None


def _is_portugal_holiday(day: date) -> bool:
    return (day.month, day.day) in FIXED_PORTUGAL_HOLIDAYS or day in GOOD_FRIDAY


def _is_dst_transition_day(day: date) -> bool:
    return day in {_last_sunday(day.year, 3), _last_sunday(day.year, 10)}


def _last_sunday(year: int, month: int) -> date:
    day = date(year, month + 1, 1) - timedelta(days=1)
    while day.weekday() != 6:
        day -= timedelta(days=1)
    return day

