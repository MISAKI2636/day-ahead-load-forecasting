from __future__ import annotations

import argparse

import pandas as pd

from load_forecasting.config import ensure_parent, load_config, resolve_project_path
from load_forecasting.evaluation.metrics import evaluate_point_forecasts
from load_forecasting.models.statistical_model import train_direct_harmonic_regression


def run(config_path: str | None = None) -> None:
    config = load_config(config_path)
    dataset = pd.read_csv(
        resolve_project_path(config.data.model_dataset_path),
        parse_dates=["forecast_origin", "target_timestamp"],
    )
    predictions = train_direct_harmonic_regression(dataset, config)
    metrics = evaluate_point_forecasts(predictions, group_cols=("model", "split"))
    predictions.to_csv(ensure_parent("outputs/predictions/statistical_predictions.csv"), index=False, encoding="utf-8")
    metrics.to_csv(ensure_parent("outputs/tables/statistical_metrics.csv"), index=False, encoding="utf-8")
    print(metrics.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
