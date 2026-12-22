from __future__ import annotations

from pathlib import Path

import pandas as pd

from load_forecasting.config import Config, ensure_parent
from load_forecasting.evaluation.metrics import evaluate_point_forecasts


def make_seasonal_naive_predictions(
    model_dataset: pd.DataFrame,
    hourly: pd.DataFrame,
    season_lag_hours: int,
    model_name: str,
) -> pd.DataFrame:
    dataset = model_dataset.copy()
    dataset["target_timestamp"] = pd.to_datetime(dataset["target_timestamp"])
    hourly = hourly.copy()
    hourly["timestamp"] = pd.to_datetime(hourly["timestamp"])
    series = hourly.set_index("timestamp")["load"].sort_index().asfreq("h")

    lookup_times = dataset["target_timestamp"] - pd.to_timedelta(season_lag_hours, unit="h")
    predictions = dataset[["forecast_origin", "target_timestamp", "horizon", "split", "y"]].copy()
    predictions["y_pred"] = series.reindex(lookup_times.to_numpy()).to_numpy()
    predictions["model"] = model_name
    return predictions


def run_seasonal_naive_baselines(
    model_dataset: pd.DataFrame,
    hourly: pd.DataFrame,
    config: Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily = make_seasonal_naive_predictions(model_dataset, hourly, 24, "daily_naive")
    weekly = make_seasonal_naive_predictions(model_dataset, hourly, 168, "weekly_naive")
    predictions = pd.concat([daily, weekly], ignore_index=True)
    metrics = evaluate_point_forecasts(predictions, group_cols=("model", "split"))
    return predictions, metrics


def save_baseline_outputs(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    prediction_path: str | Path = "outputs/predictions/seasonal_naive_predictions.csv",
    metrics_path: str | Path = "outputs/tables/seasonal_naive_metrics.csv",
) -> None:
    pred_output = ensure_parent(prediction_path)
    metrics_output = ensure_parent(metrics_path)
    predictions.to_csv(pred_output, index=False, encoding="utf-8")
    metrics.to_csv(metrics_output, index=False, encoding="utf-8")

