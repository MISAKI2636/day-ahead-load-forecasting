from __future__ import annotations

import argparse

import pandas as pd

from load_forecasting.config import ensure_parent, load_config, resolve_project_path
from load_forecasting.evaluation.metrics import evaluate_point_forecasts
from load_forecasting.models.deep_learning import train_deep_forecaster


def run(config_path: str | None = None, model_type: str = "lstm", input_window_hours: int | None = None) -> None:
    config = load_config(config_path)
    hourly = pd.read_csv(resolve_project_path(config.data.hourly_aggregate_path), parse_dates=["timestamp"])
    result = train_deep_forecaster(hourly, config, model_type=model_type, input_window_hours=input_window_hours)
    metrics = evaluate_point_forecasts(result.predictions, group_cols=("model", "split"))

    stem = result.model_name
    result.predictions.to_csv(ensure_parent(f"outputs/predictions/{stem}_predictions.csv"), index=False, encoding="utf-8")
    result.history.to_csv(ensure_parent(f"outputs/tables/{stem}_training_history.csv"), index=False, encoding="utf-8")
    metrics.to_csv(ensure_parent(f"outputs/tables/{stem}_metrics.csv"), index=False, encoding="utf-8")
    print(metrics.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_type", choices=["lstm", "transformer"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--window", type=int, default=None)
    args = parser.parse_args()
    run(args.config, model_type=args.model_type, input_window_hours=args.window)


if __name__ == "__main__":
    main()

