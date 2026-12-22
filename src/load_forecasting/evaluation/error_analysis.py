from __future__ import annotations

import pandas as pd

from load_forecasting.evaluation.metrics import evaluate_point_forecasts


def add_error_segments(predictions: pd.DataFrame, peak_quantile: float = 0.9) -> pd.DataFrame:
    frame = predictions.copy()
    frame["target_timestamp"] = pd.to_datetime(frame["target_timestamp"])
    frame["abs_error"] = (frame["y"] - frame["y_pred"]).abs()
    frame["is_weekend"] = frame["target_timestamp"].dt.dayofweek.ge(5)
    threshold = frame["y"].quantile(peak_quantile)
    frame["is_peak_load"] = frame["y"].ge(threshold)
    frame["hour"] = frame["target_timestamp"].dt.hour
    frame["month"] = frame["target_timestamp"].dt.month
    return frame


def evaluate_common_segments(predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    segmented = add_error_segments(predictions)
    return {
        "by_horizon": evaluate_point_forecasts(segmented, group_cols=("model", "split", "horizon")),
        "by_weekend": evaluate_point_forecasts(segmented, group_cols=("model", "split", "is_weekend")),
        "by_peak": evaluate_point_forecasts(segmented, group_cols=("model", "split", "is_peak_load")),
        "by_hour": evaluate_point_forecasts(segmented, group_cols=("model", "split", "hour")),
        "by_month": evaluate_point_forecasts(segmented, group_cols=("model", "split", "month")),
    }

