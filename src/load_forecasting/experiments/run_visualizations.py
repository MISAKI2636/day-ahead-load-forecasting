from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from load_forecasting.config import ensure_parent, load_config, resolve_project_path
from load_forecasting.evaluation.error_analysis import add_error_segments
from load_forecasting.evaluation.metrics import evaluate_point_forecasts


PREDICTION_FILES = [
    "outputs/predictions/seasonal_naive_predictions.csv",
    "outputs/predictions/statistical_predictions.csv",
    "outputs/predictions/gbm_predictions.csv",
    "outputs/predictions/lstm_168h_predictions.csv",
    "outputs/predictions/transformer_168h_predictions.csv",
]


def run(config_path: str | None = None) -> None:
    load_config(config_path)
    sns.set_theme(style="whitegrid")
    figure_dir = resolve_project_path("outputs/figures")
    figure_dir.mkdir(parents=True, exist_ok=True)
    predictions = _load_predictions()
    if not predictions.empty:
        test_predictions = predictions[predictions["split"].eq("test")].copy()
        _save_analysis_tables(test_predictions)
        _plot_metric_bars(test_predictions, figure_dir / "model_test_metrics_bar.png")
        _plot_horizon_mae(test_predictions, figure_dir / "horizon_mae_by_model.png")
        _plot_prediction_window(test_predictions, figure_dir / "test_prediction_14_days.png", days=14)
        _plot_prediction_window(test_predictions, figure_dir / "typical_week_predictions.png", days=7)
        _plot_segment_errors(test_predictions, figure_dir / "weekend_peak_error.png")

    intervals_path = resolve_project_path("outputs/predictions/quantile_intervals.csv")
    if intervals_path.exists():
        intervals = pd.read_csv(intervals_path, parse_dates=["forecast_origin", "target_timestamp"])
        _plot_interval_window(intervals, figure_dir / "prediction_interval_week.png")
        _plot_interval_metrics(figure_dir / "interval_metrics_comparison.png")

    _plot_ablation_figures(figure_dir / "ablation_summary.png")
    print(f"Visualization figures saved to {figure_dir}")


def _save_analysis_tables(predictions: pd.DataFrame) -> None:
    metrics = evaluate_point_forecasts(predictions, group_cols=("model", "split"))
    metrics.to_csv(ensure_parent("outputs/tables/model_comparison_metrics.csv"), index=False, encoding="utf-8")

    horizon = evaluate_point_forecasts(predictions, group_cols=("model", "split", "horizon"))
    horizon.to_csv(ensure_parent("outputs/tables/horizon_error_metrics.csv"), index=False, encoding="utf-8")

    segmented = add_error_segments(predictions)
    segment_rows = []
    for model, group in segmented.groupby("model"):
        segment_rows.extend(
            [
                {"model": model, "segment": "weekday", "MAE": group.loc[~group["is_weekend"], "abs_error"].mean()},
                {"model": model, "segment": "weekend", "MAE": group.loc[group["is_weekend"], "abs_error"].mean()},
                {"model": model, "segment": "non_peak", "MAE": group.loc[~group["is_peak_load"], "abs_error"].mean()},
                {"model": model, "segment": "peak", "MAE": group.loc[group["is_peak_load"], "abs_error"].mean()},
            ]
        )
    pd.DataFrame(segment_rows).to_csv(
        ensure_parent("outputs/tables/segmented_error_metrics.csv"),
        index=False,
        encoding="utf-8",
    )


def _load_predictions() -> pd.DataFrame:
    frames = []
    for file_name in PREDICTION_FILES:
        path = resolve_project_path(file_name)
        if path.exists():
            frames.append(pd.read_csv(path, parse_dates=["forecast_origin", "target_timestamp"]))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _plot_metric_bars(predictions: pd.DataFrame, path: Path) -> None:
    metrics = evaluate_point_forecasts(predictions, group_cols=("model", "split"))
    metrics = metrics[metrics["split"].eq("test")]
    melted = metrics.melt(id_vars=["model"], value_vars=["MAE", "RMSE", "WAPE", "sMAPE"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, metric in zip(axes.ravel(), ["MAE", "RMSE", "WAPE", "sMAPE"], strict=True):
        data = melted[melted["variable"].eq(metric)]
        sns.barplot(data=data, x="value", y="model", ax=ax)
        ax.set_title(metric)
        ax.set_xlabel(metric)
        ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(ensure_parent(path), dpi=160)
    plt.close(fig)


def _plot_horizon_mae(predictions: pd.DataFrame, path: Path) -> None:
    frame = predictions.copy()
    frame["abs_error"] = (frame["y"] - frame["y_pred"]).abs()
    horizon = frame.groupby(["model", "horizon"], as_index=False)["abs_error"].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=horizon, x="horizon", y="abs_error", hue="model", marker="o", ax=ax)
    ax.set_title("MAE by Forecast Horizon")
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("MAE")
    fig.tight_layout()
    fig.savefig(ensure_parent(path), dpi=160)
    plt.close(fig)


def _plot_prediction_window(predictions: pd.DataFrame, path: Path, days: int) -> None:
    start = predictions["target_timestamp"].min()
    end = start + pd.Timedelta(days=days)
    frame = predictions[predictions["target_timestamp"].between(start, end, inclusive="left")].copy()
    actual = frame.drop_duplicates("target_timestamp").sort_values("target_timestamp")
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(actual["target_timestamp"], actual["y"], color="black", linewidth=1.8, label="actual")
    for model, group in frame.groupby("model"):
        grouped = group.groupby("target_timestamp", as_index=False)["y_pred"].mean().sort_values("target_timestamp")
        ax.plot(grouped["target_timestamp"], grouped["y_pred"], linewidth=1.0, label=model)
    ax.set_title(f"Test Predictions: First {days} Days")
    ax.set_xlabel("Time")
    ax.set_ylabel("Load")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(ensure_parent(path), dpi=160)
    plt.close(fig)


def _plot_segment_errors(predictions: pd.DataFrame, path: Path) -> None:
    segmented = add_error_segments(predictions)
    rows = []
    for model, group in segmented.groupby("model"):
        rows.extend(
            [
                {"model": model, "segment": "weekday", "MAE": group.loc[~group["is_weekend"], "abs_error"].mean()},
                {"model": model, "segment": "weekend", "MAE": group.loc[group["is_weekend"], "abs_error"].mean()},
                {"model": model, "segment": "non_peak", "MAE": group.loc[~group["is_peak_load"], "abs_error"].mean()},
                {"model": model, "segment": "peak", "MAE": group.loc[group["is_peak_load"], "abs_error"].mean()},
            ]
        )
    plot_data = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(data=plot_data, x="MAE", y="model", hue="segment", ax=ax)
    ax.set_title("Segmented Test MAE")
    ax.set_xlabel("MAE")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(ensure_parent(path), dpi=160)
    plt.close(fig)


def _plot_interval_window(intervals: pd.DataFrame, path: Path) -> None:
    method = "direct_quantile_gbm_rolling_calibrated"
    frame = intervals[(intervals["split"].eq("test")) & (intervals["method"].eq(method))].copy()
    if frame.empty:
        frame = intervals[intervals["split"].eq("test")].copy()
    start = frame["target_timestamp"].min()
    end = start + pd.Timedelta(days=7)
    frame = frame[frame["target_timestamp"].between(start, end, inclusive="left")].sort_values("target_timestamp")
    frame = frame.groupby("target_timestamp", as_index=False).agg({"y": "mean", "lower": "mean", "upper": "mean"})
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(frame["target_timestamp"], frame["y"], color="black", linewidth=1.8, label="actual")
    ax.fill_between(frame["target_timestamp"], frame["lower"], frame["upper"], alpha=0.25, label="90% interval")
    ax.set_title("Rolling-Calibrated 90% Prediction Interval")
    ax.set_xlabel("Time")
    ax.set_ylabel("Load")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ensure_parent(path), dpi=160)
    plt.close(fig)


def _plot_interval_metrics(path: Path) -> None:
    metrics_path = resolve_project_path("outputs/tables/interval_metrics.csv")
    if not metrics_path.exists():
        return
    metrics = pd.read_csv(metrics_path)
    metrics = metrics[metrics["split"].eq("test")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, ["PICP", "MPIW", "IntervalScore"], strict=True):
        sns.barplot(data=metrics, x=metric, y="method", ax=ax)
        ax.set_title(metric)
        ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(ensure_parent(path), dpi=160)
    plt.close(fig)


def _plot_ablation_figures(path: Path) -> None:
    paths = [
        resolve_project_path("outputs/tables/ablation_window_metrics.csv"),
        resolve_project_path("outputs/tables/ablation_feature_metrics.csv"),
    ]
    frames = [pd.read_csv(p) for p in paths if p.exists()]
    if not frames:
        return
    data = pd.concat(frames, ignore_index=True)
    data = data[data["split"].eq("test")]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=data, x="WAPE", y="model", hue="ablation", ax=ax)
    ax.set_title("Ablation Summary on Test Set")
    ax.set_xlabel("WAPE")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(ensure_parent(path), dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
