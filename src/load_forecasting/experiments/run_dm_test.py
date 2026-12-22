from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from load_forecasting.config import ensure_parent, load_config, resolve_project_path
from load_forecasting.evaluation.dm_test import diebold_mariano


PREDICTION_FILES = [
    "outputs/predictions/seasonal_naive_predictions.csv",
    "outputs/predictions/statistical_predictions.csv",
    "outputs/predictions/gbm_predictions.csv",
    "outputs/predictions/lstm_168h_predictions.csv",
    "outputs/predictions/transformer_168h_predictions.csv",
]


def run(config_path: str | None = None) -> None:
    load_config(config_path)
    predictions = _load_available_predictions()
    if predictions.empty:
        raise FileNotFoundError("No prediction files were found. Run baseline/statistical/gbm/deep steps first.")
    test_predictions = predictions[predictions["split"].eq("test")].copy()
    daily_losses = _daily_absolute_losses(test_predictions)
    rows = []
    models = list(daily_losses.columns)
    benchmark = "weekly_naive" if "weekly_naive" in models else models[0]
    pairs = [(benchmark, model) for model in models if model != benchmark]
    if "sklearn_direct_gbm" in models:
        pairs.extend((model, "sklearn_direct_gbm") for model in models if model != "sklearn_direct_gbm")

    seen = set()
    for model_a, model_b in pairs:
        key = (model_a, model_b)
        if key in seen or model_a not in daily_losses or model_b not in daily_losses:
            continue
        seen.add(key)
        aligned = daily_losses[[model_a, model_b]].dropna()
        result = diebold_mariano(aligned[model_a].to_numpy(), aligned[model_b].to_numpy(), horizon=1)
        rows.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "mean_loss_a_minus_b": result["mean_loss_diff"],
                "dm_stat": result["dm_stat"],
                "p_value": result["p_value"],
                "n_days": int(result["n"]),
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(ensure_parent("outputs/tables/dm_test_results.csv"), index=False, encoding="utf-8")
    print(table.to_string(index=False))


def _load_available_predictions() -> pd.DataFrame:
    frames = []
    for path_text in PREDICTION_FILES:
        path = resolve_project_path(path_text)
        if path.exists():
            frames.append(pd.read_csv(path, parse_dates=["forecast_origin", "target_timestamp"]))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _daily_absolute_losses(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.dropna(subset=["y", "y_pred"]).copy()
    frame["abs_error"] = (frame["y"] - frame["y_pred"]).abs()
    daily = frame.groupby(["forecast_origin", "model"], as_index=False)["abs_error"].mean()
    return daily.pivot(index="forecast_origin", columns="model", values="abs_error").sort_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()

