from __future__ import annotations

import argparse

import pandas as pd

from load_forecasting.config import ensure_parent, load_config, resolve_project_path
from load_forecasting.evaluation.metrics import evaluate_intervals
from load_forecasting.uncertainty.conformal_calibration import rolling_conformal_calibration
from load_forecasting.uncertainty.quantile_model import train_quantile_intervals


def run(config_path: str | None = None) -> None:
    config = load_config(config_path)
    dataset_path = resolve_project_path(config.data.model_dataset_path)
    dataset = pd.read_csv(dataset_path, parse_dates=["forecast_origin", "target_timestamp"])
    raw_intervals = train_quantile_intervals(dataset, config)
    calibrated = rolling_conformal_calibration(raw_intervals, alpha=0.1, window_days=90)
    intervals = pd.concat([raw_intervals, calibrated], ignore_index=True)
    metrics = evaluate_intervals(intervals, alpha=0.1, group_cols=("method", "split"))

    intervals.to_csv(ensure_parent("outputs/predictions/quantile_intervals.csv"), index=False, encoding="utf-8")
    metrics.to_csv(ensure_parent("outputs/tables/interval_metrics.csv"), index=False, encoding="utf-8")
    print(metrics.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
