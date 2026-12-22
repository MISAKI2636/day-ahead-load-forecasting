from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from load_forecasting.config import Config
from load_forecasting.features.build_features import _assign_split, _is_portugal_holiday


@dataclass
class SequenceData:
    x: np.ndarray
    y_scaled: np.ndarray
    y_raw: np.ndarray
    metadata: pd.DataFrame
    load_mean: float
    load_std: float
    feature_names: list[str]

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.load_std + self.load_mean


def build_sequence_data(
    hourly: pd.DataFrame,
    config: Config,
    input_window_hours: int | None = None,
) -> SequenceData:
    window = input_window_hours or config.features.input_window_hours
    horizon = config.features.horizon_hours
    hourly = hourly.copy()
    hourly["timestamp"] = pd.to_datetime(hourly["timestamp"])
    series = hourly.set_index("timestamp")["load"].sort_index().asfreq("h")

    train_series = series[series.index <= pd.Timestamp(config.data.train_end)].dropna()
    load_mean = float(train_series.mean())
    load_std = float(train_series.std(ddof=0))
    if not np.isfinite(load_std) or load_std == 0:
        load_std = 1.0
    scaled = (series - load_mean) / load_std

    feature_frame = _history_feature_frame(scaled)
    origins = series.index[
        (series.index.hour == config.features.forecast_hour)
        & (series.index >= pd.Timestamp(config.data.study_start))
        & (series.index <= pd.Timestamp(config.data.test_end))
    ]

    x_values: list[np.ndarray] = []
    y_scaled_values: list[np.ndarray] = []
    y_raw_values: list[np.ndarray] = []
    metadata_rows: list[dict[str, object]] = []
    for origin in origins:
        x_index = pd.date_range(origin - pd.Timedelta(hours=window), periods=window, freq="h")
        y_index = pd.date_range(origin, periods=horizon, freq="h")
        x_frame = feature_frame.reindex(x_index)
        y_scaled = scaled.reindex(y_index)
        y_raw = series.reindex(y_index)
        if x_frame.isna().any().any() or y_scaled.isna().any() or y_raw.isna().any():
            continue
        split = _assign_split(origin, config)
        if split is None:
            continue
        x_values.append(x_frame.to_numpy(dtype=np.float32))
        y_scaled_values.append(y_scaled.to_numpy(dtype=np.float32))
        y_raw_values.append(y_raw.to_numpy(dtype=np.float32))
        metadata_rows.append({"forecast_origin": origin, "split": split})

    return SequenceData(
        x=np.stack(x_values).astype(np.float32),
        y_scaled=np.stack(y_scaled_values).astype(np.float32),
        y_raw=np.stack(y_raw_values).astype(np.float32),
        metadata=pd.DataFrame(metadata_rows),
        load_mean=load_mean,
        load_std=load_std,
        feature_names=list(feature_frame.columns),
    )


def _history_feature_frame(load_scaled: pd.Series) -> pd.DataFrame:
    index = load_scaled.index
    hour = index.hour.to_numpy()
    dow = index.dayofweek.to_numpy()
    day_of_year = index.dayofyear.to_numpy()
    month = index.month.to_numpy()
    dates = [ts.date() for ts in index]
    return pd.DataFrame(
        {
            "load_scaled": load_scaled.to_numpy(dtype=float),
            "hour_sin": np.sin(2 * math.pi * hour / 24),
            "hour_cos": np.cos(2 * math.pi * hour / 24),
            "dow_sin": np.sin(2 * math.pi * dow / 7),
            "dow_cos": np.cos(2 * math.pi * dow / 7),
            "doy_sin": np.sin(2 * math.pi * day_of_year / 366),
            "doy_cos": np.cos(2 * math.pi * day_of_year / 366),
            "month_sin": np.sin(2 * math.pi * month / 12),
            "month_cos": np.cos(2 * math.pi * month / 12),
            "is_weekend": (dow >= 5).astype(float),
            "is_holiday_pt": np.array([float(_is_portugal_holiday(day)) for day in dates]),
        },
        index=index,
    )

