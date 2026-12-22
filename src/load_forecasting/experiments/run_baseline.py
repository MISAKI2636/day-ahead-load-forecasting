from __future__ import annotations

import argparse

import pandas as pd

from load_forecasting.config import load_config, resolve_project_path
from load_forecasting.models.seasonal_naive import run_seasonal_naive_baselines, save_baseline_outputs


def run(config_path: str | None = None) -> None:
    config = load_config(config_path)
    hourly_path = resolve_project_path(config.data.hourly_aggregate_path)
    dataset_path = resolve_project_path(config.data.model_dataset_path)
    hourly = pd.read_csv(hourly_path, parse_dates=["timestamp"])
    dataset = pd.read_csv(dataset_path, parse_dates=["forecast_origin", "target_timestamp"])
    predictions, metrics = run_seasonal_naive_baselines(dataset, hourly, config)
    save_baseline_outputs(predictions, metrics)
    print(metrics.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()

