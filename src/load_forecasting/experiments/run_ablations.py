from __future__ import annotations

import argparse

import pandas as pd

from load_forecasting.config import ensure_parent, load_config, resolve_project_path
from load_forecasting.evaluation.metrics import evaluate_intervals, evaluate_point_forecasts
from load_forecasting.features.build_features import feature_columns
from load_forecasting.models.lightgbm_model import train_direct_gbm


def run(config_path: str | None = None) -> None:
    config = load_config(config_path)
    dataset = pd.read_csv(
        resolve_project_path(config.data.model_dataset_path),
        parse_dates=["forecast_origin", "target_timestamp"],
    )
    window_metrics = _window_ablation(dataset, config)
    feature_metrics = _feature_ablation(dataset, config)
    interval_metrics = _interval_calibration_ablation()

    window_metrics.to_csv(ensure_parent("outputs/tables/ablation_window_metrics.csv"), index=False, encoding="utf-8")
    feature_metrics.to_csv(ensure_parent("outputs/tables/ablation_feature_metrics.csv"), index=False, encoding="utf-8")
    if not interval_metrics.empty:
        interval_metrics.to_csv(
            ensure_parent("outputs/tables/ablation_interval_calibration_metrics.csv"),
            index=False,
            encoding="utf-8",
        )

    print("Window ablation")
    print(window_metrics.to_string(index=False))
    print("\nFeature ablation")
    print(feature_metrics.to_string(index=False))
    if not interval_metrics.empty:
        print("\nInterval calibration ablation")
        print(interval_metrics.to_string(index=False))


def _window_ablation(dataset: pd.DataFrame, config) -> pd.DataFrame:
    rows = []
    feature_sets = {
        24: _window_features(dataset, max_window=24),
        168: _window_features(dataset, max_window=168),
        336: _window_features(dataset, max_window=336),
    }
    for window, features in feature_sets.items():
        result = train_direct_gbm(
            dataset,
            config,
            selected_features=features,
            model_name=f"gbm_window_{window}h",
        )
        metrics = evaluate_point_forecasts(result.predictions, group_cols=("model", "split"))
        metrics["ablation"] = "input_window"
        rows.append(metrics)
    return pd.concat(rows, ignore_index=True)


def _feature_ablation(dataset: pd.DataFrame, config) -> pd.DataFrame:
    groups = {
        "lags_only": _features_by_kind(dataset, include_calendar=False, include_rolling=False),
        "lags_calendar": _features_by_kind(dataset, include_calendar=True, include_rolling=False),
        "lags_calendar_rolling": _features_by_kind(dataset, include_calendar=True, include_rolling=True),
    }
    rows = []
    for name, features in groups.items():
        result = train_direct_gbm(
            dataset,
            config,
            selected_features=features,
            model_name=f"gbm_features_{name}",
        )
        metrics = evaluate_point_forecasts(result.predictions, group_cols=("model", "split"))
        metrics["ablation"] = "feature_group"
        rows.append(metrics)
    return pd.concat(rows, ignore_index=True)


def _interval_calibration_ablation() -> pd.DataFrame:
    path = resolve_project_path("outputs/predictions/quantile_intervals.csv")
    if not path.exists():
        return pd.DataFrame()
    intervals = pd.read_csv(path, parse_dates=["forecast_origin", "target_timestamp"])
    metrics = evaluate_intervals(intervals, alpha=0.1, group_cols=("method", "split"))
    metrics["ablation"] = "interval_calibration"
    return metrics


def _window_features(dataset: pd.DataFrame, max_window: int) -> list[str]:
    selected = []
    for col in feature_columns(dataset):
        if col.startswith("lag_"):
            lag = int(col.split("_")[1])
            if lag <= max_window:
                selected.append(col)
        elif col.startswith("roll_"):
            window = int(col.split("_")[-1])
            if window <= max_window:
                selected.append(col)
        elif col.startswith("diff_24") and max_window >= 24:
            selected.append(col)
        elif col.startswith("diff_1"):
            selected.append(col)
        elif col == "load_minus_roll_mean_24" and max_window >= 24:
            selected.append(col)
        elif "sin" in col or "cos" in col or col.endswith("is_weekend") or col.endswith("is_holiday_pt"):
            selected.append(col)
    return selected


def _features_by_kind(dataset: pd.DataFrame, include_calendar: bool, include_rolling: bool) -> list[str]:
    selected = []
    for col in feature_columns(dataset):
        is_lag = col.startswith("lag_") or col.startswith("diff_")
        is_rolling = col.startswith("roll_") or col == "load_minus_roll_mean_24"
        is_calendar = (
            col.startswith("origin_")
            or col.startswith("target_")
            or "sin" in col
            or "cos" in col
            or col.endswith("is_weekend")
            or col.endswith("is_holiday_pt")
            or col.endswith("is_dst_transition")
        )
        if is_lag or (include_rolling and is_rolling) or (include_calendar and is_calendar):
            selected.append(col)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()

